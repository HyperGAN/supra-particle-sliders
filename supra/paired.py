"""Native Supra Q/K/V/O and the paired-form game for fresh runs."""
from contextlib import ExitStack
from dataclasses import replace

import torch
from torch import nn

from particle_sliders import anima_v2
from particle_sliders.anima_v2_attachment import (
    Cycle28AttentionAdapter, NativeConstruction, PairedFieldRows, ProjectionSlice,
    open_native_training, paired_native_game,
)
from particle_sliders.backends import FrozenResponseAdapter, bind_native_gradient_checkpointing
from particle_sliders.field_critic import seed_initialization_rng
from particle_sliders.inference import InferenceBackend, InferenceBinding, native_identity
from particle_sliders.lifecycle import Backend, Binding

from . import cache, native_io
from .campaign import SupraCampaignRun, teacher_parity
from .lifecycle import CAPABILITIES, preflight
from .native_inference import CAPABILITIES as RENDER_CAPABILITIES
from .response_binding import SupraRuntimeResponseAdapter, _SupraRuntimeBackend
from .runtime import MODEL_REV, T5_REV, VAE_REV, SupraRuntime

PROTOCOL = "supra-anima-2b-v2-native-cfg-euler"


def projections(model):
    """Supra packs contiguous heads of each Q/K/V in self QKV and cross KV."""
    for index, block in enumerate(model.blocks):
        for kind, roles in (("self_attn", (("qkv", "qkv"), ("proj", "o"))),
                            ("cross_attn", (("q", "q"), ("kv", "kv"), ("proj", "o")))):
            attention = getattr(block, kind)
            for attr, members in roles:
                layer = getattr(attention, attr)
                # Runtime inserts its original LoRA wrappers on construction.
                base = layer if isinstance(layer, nn.Linear) else layer.base
                width, rem = divmod(base.out_features, len(members))
                if rem:
                    raise ValueError("Unexpected Supra attention packing")
                for part, role in enumerate(members):
                    yield ProjectionSlice(f"blocks.{index}.{kind}.{role}", base,
                                          output_start=part*width, output_stop=(part+1)*width)


class PairedSupraResponse(SupraRuntimeResponseAdapter):
    def __init__(self, runtime, adapter, model_identity):
        self.runtime = runtime
        self.backend = _SupraRuntimeBackend(runtime)
        FrozenResponseAdapter.__init__(self, adapter, decoder=self._decode, model_identity=model_identity,
                                       trajectory_direction="increasing")
        bind_native_gradient_checkpointing(runtime.model, adapter)

    def metadata(self):
        return dict(super().metadata(), formulation=anima_v2.geometry(),
                    target_names=list(self.network.names), fresh_initialization=getattr(self, "fresh_initialization", None),
                    conditioning="frozen target and neutral velocity")


def bind(runtime, stack, expected):
    if not runtime.stored_unconditional:
        raise ValueError("Supra requires the pinned unconditional context")
    if native_io.frozen_digest(runtime) != expected:
        raise ValueError("Frozen Supra base differs from the admitted identity")
    identity = dict(model_revision=MODEL_REV, text_revision=T5_REV, vae_revision=VAE_REV,
                    frozen_parameter_sha256=expected, formulation=anima_v2.PROFILE)
    stack.callback(native_io.snapshot_native(runtime))
    # Reuse the product's frozen-base identity and borrow its runtime. Hold the
    # archived additive LoRAs at exactly zero throughout this session.
    if any(torch.count_nonzero(lora.up.weight) for lora in runtime.loras):
        raise ValueError("Supra cycle28 expects pristine frozen native LoRA shells")
    runtime.model.requires_grad_(False)
    for lora in runtime.loras:
        lora.multiplier = 0.
    adapter = Cycle28AttentionAdapter(runtime.model, projections(runtime.model)).to(runtime.device)
    stack.callback(adapter.close)
    runtime.cfg_adapter_branch = "conditional_only"
    return PairedSupraResponse(runtime, adapter, identity), identity


def data(options, *, device="cpu"):
    config = options["native_config"]
    cache.validate_live_supra_context_preparation(config, dict(model_revision=MODEL_REV, text_revision=T5_REV))
    contexts = cache.load_supra_contexts(options["contexts"], options["contexts_sha256"], config)
    rows = cache.SupraCampaignRows(options["cache"], cache_sha256=options["cache_sha256"],
                                  contexts=contexts, config=config, device=device)
    if ({r["row"] for r in rows.records} != {r["name"] for r in config["rows"]} or
            {r["prompt"] for r in rows.holds} != set(config["preservation"])):
        raise ValueError("Supra cache misses a training or preservation context")
    return rows, contexts


def validate(options):
    allowed = {"native_config", "cache", "cache_sha256", "contexts", "contexts_sha256", "frozen_base_sha256",
               "steps", "batch", "seed", "ema_decay", "device", "base_precision", "lr", "d_lr_mult", "prior_lr_mult",
               "response_scale", "sigma", "rank", "critic_width"}
    if set(options) - allowed or options.get("ema_decay") is not None:
        raise ValueError("Unsupported paired Supra options")
    if (options.get("rank", 16), options.get("critic_width", 128), options.get("sigma", .15),
            options.get("response_scale", 1.), options.get("base_precision", "float32")) != (16, 128, .15, 1., "float32"):
        raise ValueError("Paired Supra requires rank 16, critic width 128, sigma .15, scale 1 and FP32 base")
    data(options)


def native(options):
    return SupraRuntime(options["device"], rank=16, allow_hub=False)


def prepare(options, *, runtime=None, construction):
    runtime = native(options) if runtime is None else runtime
    seed = options.get("seed", 7)
    rows, contexts = data(options, device=runtime.device)
    devices = [runtime.device.index or 0] if runtime.device.type == "cuda" else []
    with ExitStack() as stack, torch.random.fork_rng(devices=devices):
        seed_initialization_rng(seed, devices)
        backend, model_identity = bind(runtime, stack, options["frozen_base_sha256"])
        original_encode = runtime.encode
        runtime.cache = {p: tuple(item.to(runtime.device) for item in entry) for p, entry in contexts.items()}
        runtime.encode = runtime.cache.__getitem__
        adapter = backend.network
        critic = anima_v2.PairedFormCritic(rows.response_shape[1]).to(runtime.device)
        game = paired_native_game(backend, adapter, PairedFieldRows(rows), critic, construction,
                                  response_domain="continuous_field")
        run = SupraCampaignRun(runtime, rows, backend, game)
        # Some rows are deliberately repeated by the original sampling policy.
        distinct = dict.fromkeys(rows.routes)
        lookup = {route: i for i, route in enumerate(rows.routes)}
        teacher_parity(run, [lookup[route] for route in distinct])
        specification = INFERENCE_BACKEND.specification(backend, model_identity=model_identity, protocol=PROTOCOL,
                                                       configuration=anima_v2.geometry())
        return Binding(game, stack.pop_all().close,
                       lambda **args: native_io.render(backend, runtime, **args), inference=specification,
                       observation=lambda: native_io.observation(runtime, original_encode))


def validate_inference(options, spec):
    if (spec.configuration != anima_v2.geometry() or spec.identity["protocol"] != PROTOCOL or
            options.get("frozen_base_sha256") != spec.identity["model"]["frozen_parameter_sha256"]):
        raise ValueError("Incompatible Supra paired RAW identity")
    if set(options) - {"device", "base_precision", "frozen_base_sha256"} or options.get("base_precision", "float32") != "float32":
        raise ValueError("Unsupported Supra paired inference options")


def prepare_inference(options, spec):
    runtime = native(options)
    with ExitStack() as stack:
        backend, identity = bind(runtime, stack, options["frozen_base_sha256"])
        return InferenceBinding(backend.network, native_identity(backend, model_identity=identity, protocol=PROTOCOL),
                                stack.pop_all().close, render=lambda **args: native_io.render(backend, runtime, **args),
                                observation=lambda: native_io.observation(runtime, runtime.encode))


class PairedBackend(Backend):
    def open(self, config, *, operation="train", construction=None, **kwargs):
        if construction is None:
            if operation == "resume":
                raise ValueError("Use open_training with the original FULL for a paired resume")
            construction = NativeConstruction(config.as_dict(), None)
        return super().open(config, operation=operation, construction=construction, **kwargs)

    def open_training(self, config, *, resume=None, **staged):
        return open_native_training(self, config, resume=resume, **staged)


BACKEND = PairedBackend("supra", replace(CAPABILITIES, generator_arm="routed_particle_gan"),
                        prepare, validate, preflight=preflight)
INFERENCE_BACKEND = InferenceBackend("supra", replace(RENDER_CAPABILITIES, generator_arm="routed_particle_gan"),
                                     prepare_inference, validate_inference, response=False)
