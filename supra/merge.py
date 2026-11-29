"""Compose native Supra linear adapters with the runtime's unit alpha/rank scaling."""
import json
from contextlib import ExitStack
from inspect import getclosurevars
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .runtime import MODEL_ID, MODEL_REV, TARGETS, T5_REV, VAE_REV


def _read_source(path):
    with safe_open(str(path), framework="pt") as handle:
        meta = {key: json.loads(value) for key, value in (handle.metadata() or {}).items()}
    identity = dict(format="supra-native-lora-v1", model_id=MODEL_ID, model_revision=MODEL_REV,
                    text_encoder_revision=T5_REV, vae_revision=VAE_REV, targets=list(TARGETS))
    if any(meta.get(k) != v for k, v in identity.items()):
        raise ValueError("Expected a native Supra LoRA for the installed base model and target set")
    rank = meta.get("rank")
    if type(rank) is not int or rank < 1 or meta.get("alpha") != rank:
        raise ValueError("Invalid native Supra rank/alpha")
    branch = meta.get("cfg_adapter_branch", "both")
    if branch == "conditional_only":
        from .native_io import LOCK
        from .shared import file_sha
        identity.update(training_objective="engine_gan_only", shared_lock_sha256=file_sha(LOCK))
        if any(meta.get(k) != v for k, v in identity.items()):
            raise ValueError("Supra adapter objective or source lock differs")
    elif branch != "both":
        raise ValueError("Unknown Supra CFG branch policy")
    identity["cfg_adapter_branch"] = branch
    state = load_file(str(path))
    names = {key.removesuffix(".down.weight") for key in state if key.endswith(".down.weight")}
    if not names or set(state) != {f"{name}.{side}.weight" for name in names for side in ("up", "down")}:
        raise ValueError("Incomplete native Supra factor pairs")
    for name in names:
        down, up = state[name + ".down.weight"], state[name + ".up.weight"]
        if (not any(name == end or name.endswith("." + end) for end in TARGETS)
                or down.dtype != torch.float32 or up.dtype != torch.float32
                or down.ndim != 2 or up.ndim != 2 or down.shape[0] != rank or up.shape[1] != rank):
            raise ValueError(f"Invalid native Supra projection {name}")
    return identity, rank, names, state


def _merge(request, backend_names):
    from particle_slider_merging.lora import concat_factors
    from particle_slider_merging.union import is_union, write_union
    first = Path(request["sources"][0]["path"])
    with first.open("rb") as stream:
        native_raw = stream.read(2) == b"PK"
    if native_raw or is_union(first):
        from particle_slider_merging.native import raw_identity
        return write_union(dict(request, model="supra"), validate=lambda path, _: raw_identity(path, backend_names))
    sources = [_read_source(source["path"]) for source in request["sources"]]
    identity, _, names, _ = sources[0]
    if any(meta != identity or keys != names for meta, _, keys, _ in sources):
        raise ValueError("Supra sources require the same CFG policy and projection targets")
    rank = sum(rank for _, rank, _, _ in sources)
    state = {}
    for name in sorted(names):
        down, up = name + ".down.weight", name + ".up.weight"
        factors = [(tensors[down], tensors[up], source["weight"])
                   for source, (_, _, _, tensors) in zip(request["sources"], sources, strict=True)]
        state[down], state[up] = concat_factors(factors, name=name)
    metadata = dict(identity, rank=rank, alpha=rank)
    save_file(state, str(Path(request["output"])), metadata={k: json.dumps(v) for k, v in metadata.items()})
    return {"method": "exact_lora_concatenation", "scores": {"projections": len(names), "rank": rank}}

def merge(request):
    return _merge(request, {"supra"})


def merge_hndl(request):
    return _merge(request, {"supra_hndl"})


def _install(session, packets, weights):
    """Swap only the FP32 residual factors; the native CFG branch controls their strength."""
    from particle_slider_merging.lora import concat_factors
    from torch import nn

    network = session.binding.network
    runtime = getclosurevars(session.binding.render).nonlocals["runtime"]
    positions = {id(value): "weights." + str(i) for i, value in enumerate(network.weights)}
    used = set()
    replacements = []
    graphs = []
    for layer in runtime.loras:
        down, up = positions[id(layer.down.weight)], positions[id(layer.up.weight)]
        used.update((down, up))
        merged = concat_factors(((p["network"][down], p["network"][up], w) for p, w in zip(packets, weights, strict=True)))
        if hasattr(layer, "_graph"):
            # The HNDL graph owns the very same two factor Modules through its
            # execution plan. Its output is the residual before CFG/strength.
            d, u = (v.to(layer.down.weight) for v in merged)
            def graph_residual(module, args, kwargs, result, *, d=d, u=u):
                return nn.functional.linear(nn.functional.linear(kwargs["value"], d), u)
            graphs.append((layer._graph, graph_residual))
            continue
        for attr, value in zip(("down", "up"), merged, strict=True):
            old = getattr(layer, attr)
            new = nn.Linear(value.shape[1], value.shape[0], bias=False, device="meta")
            new.weight = nn.Parameter(value.to(old.weight), requires_grad=False)
            replacements.append((layer, attr, new, old))
    if not used or used != set(positions.values()):
        raise ValueError("Supra RAW contains parameters outside its linear residuals")
    with ExitStack() as stack:
        for graph, residual in graphs:
            stack.callback(graph.register_forward_hook(residual, with_kwargs=True).remove)
        for layer, name, new, old in replacements:
            setattr(layer, name, new)
            stack.callback(setattr, layer, name, old)
        return stack.pop_all().close


def _open_inference(artifact, *, operation="render", **kwargs):
    from particle_slider_merging.native import open_raw_union
    return open_raw_union(artifact, model="supra", backend_names={"supra"}, install=_install, operation=operation, **kwargs)


def _open_hndl_inference(artifact, *, operation="render", **kwargs):
    from particle_slider_merging.native import open_raw_union
    return open_raw_union(artifact, model="supra", backend_names={"supra_hndl"},
                          install=_install, operation=operation, **kwargs)


merge.open_inference = _open_inference
merge_hndl.open_inference = _open_hndl_inference
