"""Product profile for the shared training dispatcher; native qualification is pending."""

def profile():
    """Fresh training: the shared-core joint2 winner (particle-joint2-r16-v1)."""
    return {
        "schema": "particle-slider-profile-v1", "name": "supra", "product": "supra-particle-sliders",
        "config_kind": "session", "backend": "supra_joint2", "interface": "image", "status": "source_only",
        "reason": "CPU software conformance only; pretrained/native CUDA/cache parity and quality remain unqualified",
        "runtime": {}, "default_checkpoint_every": 80,
        "capabilities": {"resume": True, "periodic_checkpoint": True, "check": True},
    }


def cycle28_profile():
    """Resume archived anima-2b-v2 (cycle28) FULLs, whose configuration names the ``supra`` backend."""
    value = profile()
    value.update(name="supra_cycle28", backend="supra")
    return value


def hndl_profile():
    value = profile()
    value.update(name="supra_hndl", backend="supra_hndl")
    return value
