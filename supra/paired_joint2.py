"""Native Supra Q/K/V/O and the shared-core joint2 game for fresh runs.

Fresh training uses the shared-core joint2 winner (particle-joint2-r16-v1) under the
``supra_joint2`` backend. The ``supra`` backend in paired.py stays byte-identical:
archived anima-2b-v2 (cycle28) RAWs and FULLs bind the source of that file and its
backend name, so they keep loading and resuming through it unchanged.
"""
from contextlib import ExitStack
from dataclasses import replace

import torch

from particle_sliders import joint2
from particle_sliders.joint2_attachment import (
    NativeConstruction, PairedFieldRows, SharedNetAttentionAdapter, open_native_training, paired_native_game,
)
from particle_sliders.field_critic import seed_initialization_rng
from particle_sliders.inference import InferenceBackend, InferenceBinding, native_identity
from particle_sliders.lifecycle import Backend, Binding

from . import native_io
from .campaign import SupraCampaignRun, teacher_parity
from .lifecycle import CAPABILITIES, preflight
from .native_inference import CAPABILITIES as RENDER_CAPABILITIES
from .paired import PairedSupraResponse as _Cycle28Response, data, projections, validate
from .runtime import MODEL_REV, T5_REV, VAE_REV, SupraRuntime

NAME = "supra_joint2"
PROTOCOL = "supra-particle-joint2-r16-v1-native-cfg-euler"


class PairedSupraResponse(_Cycle28Response):
    def metadata(self):
        return dict(super().metadata(), formulation=joint2.geometry())


def bind(runtime, stack, expected):
    if not runtime.stored_unconditional:
        raise ValueError("Supra requires the pinned unconditional context")
    if native_io.frozen_digest(runtime) != expected:
        raise ValueError("Frozen Supra base differs from the admitted identity")
    identity = dict(model_revision=MODEL_REV, text_revision=T5_REV, vae_revision=VAE_REV,
                    frozen_parameter_sha256=expected, formulation=joint2.PROFILE)
    stack.callback(native_io.snapshot_native(runtime))
    # Reuse the product's frozen-base identity and borrow its runtime. Hold the
    # archived additive LoRAs at exactly zero throughout this session.
    if any(torch.count_nonzero(lora.up.weight) for lora in runtime.loras):
        raise ValueError("Supra joint2 expects pristine frozen native LoRA shells")
    runtime.model.requires_grad_(False)
    for lora in runtime.loras:
        lora.multiplier = 0.
    adapter = SharedNetAttentionAdapter(runtime.model, projections(runtime.model)).to(runtime.device)
    stack.callback(adapter.close)
    runtime.cfg_adapter_branch = "conditional_only"
    return PairedSupraResponse(runtime, adapter, identity), identity


def native(options):
    return SupraRuntime(options["device"], rank=16, allow_hub=False)


def critic_for(channels):
    """The Supra velocity carries no memory channel, so joint2 uses its plain comparator."""
    return joint2.JointComparatorCritic(channels, channel_axis=1)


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
        critic = critic_for(rows.response_shape[1]).to(runtime.device)
        game = paired_native_game(backend, adapter, PairedFieldRows(rows), critic, construction,
                                  response_domain="continuous_field")
        run = SupraCampaignRun(runtime, rows, backend, game)
        # Some rows are deliberately repeated by the original sampling policy.
        distinct = dict.fromkeys(rows.routes)
        lookup = {route: i for i, route in enumerate(rows.routes)}
        teacher_parity(run, [lookup[route] for route in distinct])
        specification = INFERENCE_BACKEND.specification(backend, model_identity=model_identity, protocol=PROTOCOL,
                                                       configuration=joint2.geometry())
        return Binding(game, stack.pop_all().close,
                       lambda **args: native_io.render(backend, runtime, **args), inference=specification,
                       observation=lambda: native_io.observation(runtime, original_encode))


def validate_inference(options, spec):
    if (spec.configuration != joint2.geometry() or spec.identity["protocol"] != PROTOCOL or
            options.get("frozen_base_sha256") != spec.identity["model"]["frozen_parameter_sha256"]):
        raise ValueError("Incompatible Supra joint2 RAW identity")
    if set(options) - {"device", "base_precision", "frozen_base_sha256"} or options.get("base_precision", "float32") != "float32":
        raise ValueError("Unsupported Supra joint2 inference options")


def prepare_inference(options, spec):
    runtime = native(options)
    with ExitStack() as stack:
        backend, identity = bind(runtime, stack, options["frozen_base_sha256"])
        return InferenceBinding(backend.network, native_identity(backend, model_identity=identity, protocol=PROTOCOL),
                                stack.pop_all().close, render=lambda **args: native_io.render(backend, runtime, **args),
                                observation=lambda: native_io.observation(runtime, runtime.encode))


class Joint2Backend(Backend):
    def open(self, config, *, operation="train", construction=None, **kwargs):
        if construction is None:
            if operation == "resume":
                raise ValueError("Use open_training with the original FULL for a joint2 resume")
            construction = NativeConstruction(config.as_dict(), None)
        return super().open(config, operation=operation, construction=construction, **kwargs)

    def open_training(self, config, *, resume=None, **staged):
        return open_native_training(self, config, resume=resume, **staged)


BACKEND = Joint2Backend(NAME, replace(CAPABILITIES, generator_arm="routed_particle_gan",
                                      qualification="Joint2 (particle-joint2-r16-v1) PG0.17.0 CPU software cohort; "
                                                    "pretrained/native CUDA qualification pending"),
                        prepare, validate, preflight=preflight)
INFERENCE_BACKEND = InferenceBackend(NAME, replace(RENDER_CAPABILITIES, generator_arm="routed_particle_gan"),
                                     prepare_inference, validate_inference, response=False)
