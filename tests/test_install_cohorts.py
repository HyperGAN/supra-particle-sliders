"""Keep the default installer and historical checkpoint source cohorts distinct."""
import json
from pathlib import Path
import tomllib

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]


def requirements(name):
    return [line.strip() for line in (ROOT / name).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")]


def test_default_installer_uses_the_packaged_lifecycle_receipt():
    assert requirements("requirements.txt") == [".[test]"]
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text())
    receipt = json.loads((ROOT / "supra/engine-receipt.json").read_text())
    backend = json.loads((ROOT / "backend.lock.json").read_text())
    assert backend["source_lock"] == "supra/engine-receipt.json"
    assert backend["core_commit"] == receipt["source_commit"]
    assert backend["core_version"] == receipt["version"]
    assert backend["particlegan_version"] == receipt["pg_version"]
    assert backend["entrypoint"] == "particle_sliders.engine.ConditionalParticleGAN"
    core = next(Requirement(value) for value in metadata["project"]["dependencies"]
                if Requirement(value).name == "particle-sliders-core")
    assert core.url == (
        "git+https://github.com/HyperGAN/particle-sliders.git@"
        + receipt["source_commit"] + "#subdirectory=packages/particle-sliders-core")
    assert metadata["project"]["entry-points"]["particle_sliders.image_backends"] == {
        "supra": "supra.installed:BACKEND", "supra_joint2": "supra.paired_joint2:BACKEND"}
    assert metadata["project"]["entry-points"]["particle_sliders.inference_backends"] == {
        "supra": "supra.installed:INFERENCE_BACKEND", "supra_joint2": "supra.paired_joint2:INFERENCE_BACKEND"}


def test_current_installed_release_guard_and_old_profile_refusal(monkeypatch):
    from importlib.metadata import version
    import pytest
    from supra.native_io import verify_sources
    import particle_sliders.engine as engine
    from particle_sliders.engine import ConditionalParticleGAN, PG_VERSION, PG_SOURCE_PROFILE
    from particle_sliders.engine import validate_engine_domain
    verify_sources()
    assert version('particle-sliders-core') == '0.17.0'
    assert (PG_VERSION, PG_SOURCE_PROFILE) == ('0.17.0', 'release-0.17.0')
    # Core 0.17.0 records a declared source profile as provenance instead of
    # refusing it; Supra's own source gate still refuses an old profile.
    recorded = validate_engine_domain((1, 4, 1, 2, 2), response_domain='continuous_field',
                                      pg_source_profile='release-0.11.0')
    assert recorded['pg_source_profile'] == 'release-0.11.0'
    monkeypatch.setattr(engine, 'PG_SOURCE_PROFILE', 'release-0.11.0')
    with pytest.raises(ValueError, match='source profile'):
        verify_sources()
