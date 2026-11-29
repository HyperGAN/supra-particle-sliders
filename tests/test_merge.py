from types import SimpleNamespace
import pytest
import torch
from supra.merge import merge
from supra.runtime import SupraRuntime, TARGETS, model_module


def make_runtime(rank):
    module = model_module()
    host = SimpleNamespace(rank=rank, cfg_adapter_branch="both")
    host.model = module.SupraDiT(d_model=32, depth=2, n_heads=4, ctx_dim=16, num_tokens=4)
    host.loras = module.attach_supra_lora(host.model, rank, rank, TARGETS)
    return host


def test_native_merged_signed_projection_reloads(tmp_path):
    torch.manual_seed(4)
    sources, models = [], []
    for i, (rank, strength) in enumerate(((2, -.75), (4, 1.25))):
        host = make_runtime(rank)
        for layer in host.loras:
            torch.nn.init.normal_(layer.up.weight)
        path = tmp_path / f"adapter-{i}.safetensors"
        SupraRuntime.save(host, path)
        sources.append(dict(path=str(path), weight=strength))
        models.append(host)
    out = tmp_path / "merged.safetensors"
    result = merge(dict(sources=sources, output=out))
    loaded = make_runtime(result["scores"]["rank"])
    SupraRuntime.load(loaded, out)
    for index, layer in enumerate(loaded.loras):
        x = torch.randn(3, layer.down.in_features)
        actual = layer(x) - layer.base(x)
        expected = sum(source["weight"] * host.loras[index].up(host.loras[index].down(x))
                       for host, source in zip(models, sources))
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=3e-6)


@pytest.mark.parametrize("hndl", [False, True])
def test_v2_union_uses_native_cfg_strength_and_restores_factors(hndl):
    from supra.merge import _install
    from supra.response_binding import SupraRuntimeResponseAdapter

    torch.manual_seed(13)
    runtime = make_runtime(2)
    if hndl:
        from importlib.metadata import distribution
        if not distribution("supra-particle-sliders").version.startswith("0.4."):
            pytest.skip("requires the HNDL wheel and its locked builder")
        from supra.hndl import bind_native_loras
        bind_native_loras(runtime)
    runtime.device = torch.device("cpu")
    runtime.model.requires_grad_(False)
    for layer in runtime.loras:
        layer.down.requires_grad_(True)
        layer.up.requires_grad_(True)
    runtime.parameters = lambda: SupraRuntime.parameters(runtime)
    backend = SupraRuntimeResponseAdapter(runtime)
    binding = SimpleNamespace(network=backend.network, render=lambda: runtime)
    tensors = list(backend.network.weights)
    packets = [dict(network={f"weights.{i}": torch.randn_like(p) for i, p in enumerate(tensors)})
               for _ in range(2)]
    strengths = (-0.8, 0.45)
    originals = [(layer.down, layer.up) for layer in runtime.loras]
    close = _install(SimpleNamespace(binding=binding), packets, strengths)
    try:
        for layer, (old_down, old_up) in zip(runtime.loras, originals, strict=True):
            positions = {id(p): f"weights.{i}" for i, p in enumerate(tensors)}
            x = torch.randn(3, old_down.in_features)
            expected = sum(w * x @ p["network"][positions[id(old_down.weight)]].T
                           @ p["network"][positions[id(old_up.weight)]].T
                           for w, p in zip(strengths, packets, strict=True))
            for value in (0, -0.5, 1.25):
                layer.multiplier = value
                torch.testing.assert_close(layer(x) - layer.base(x), expected * value, rtol=2e-5, atol=3e-5)
    finally:
        close()
    assert originals == [(layer.down, layer.up) for layer in runtime.loras]
