"""Check actual built wheel membership, including previously stale build output."""
from email.parser import BytesParser
import os
import json
from pathlib import Path
import subprocess
import sys
import shutil
import zipfile

from packaging.version import Version
import pytest

STABLE = set("""__init__.py cache.py campaign.py card.py convergence.py engine-receipt.json
distillation.py fresh_cache.py learning_rates.py lifecycle.py merge.py native_inference.py native_io.py
native_model.py runtime.py scheduled_inference.py shared.py step_strength.py thin-product-provenance.json
installed.py paired.py paired_joint2.py response_binding.py fibo_hndl.py fibo_hndl_010_sources.json fibo_critic.hndl fibo_projection.hndl
train.py training_profile.py licenses/LICENSE licenses/LICENSE-Supra2-IMG licenses/NOTICE""".split())
CANDIDATE = {"hndl.py", "hndl_lifecycle.py", "hndl_inference.py", "supra_lora.hndl", "engine-hndl-receipt.json"}


@pytest.fixture
def built_wheels():
    values = {profile: os.environ.get("SUPRA_" + profile + "_WHEEL") for profile in ("STABLE", "CANDIDATE")}
    if not any(values.values()):
        pytest.skip("supply both built wheel paths for packaging qualification")
    assert all(values.values()), "Both stable and candidate wheel paths are required"
    wheels = {profile: Path(value).resolve() for profile, value in values.items()}
    assert wheels["STABLE"] != wheels["CANDIDATE"]
    assert all(path.is_file() for path in wheels.values()), "Both wheel artifacts must actually exist"
    return wheels


@pytest.mark.parametrize("profile", ["STABLE", "CANDIDATE"])
def test_exact_wheel_contents_and_metadata(profile, built_wheels):
    with zipfile.ZipFile(built_wheels[profile]) as wheel:
        names = wheel.namelist()
        contents = {name.removeprefix("supra/") for name in names if name.startswith("supra/") and not name.endswith("/")}
        expected = STABLE | CANDIDATE if profile == "CANDIDATE" else STABLE | {"vibe.py"}
        assert contents == expected
        assert not any(name.startswith("supra_pg0100_vibe/") for name in names)
        metadata = BytesParser().parsebytes(wheel.read(next(name for name in names if name.endswith(".dist-info/METADATA"))))
        assert metadata["Name"] == "supra-particle-sliders"
        requirements = [req.replace(" ", "") for req in metadata.get_all("Requires-Dist")]
        assert "particlegan==0.18.0" in requirements
        assert any("9700a8efb031fb0f52380578ab9a4ec8e9c1393a" in req for req in requirements)
        version = Version(metadata["Version"])
        assert version.is_prerelease == (profile == "CANDIDATE")
        entries = wheel.read(next(name for name in names if name.endswith(".dist-info/entry_points.txt"))).decode()
        if profile == "STABLE":
            assert str(version) == "0.3.2" and "supra_hndl" not in entries
            assert "supra-vibe = supra.vibe:main" in entries
        else:
            assert str(version) == "0.4.0.dev3" and "supra_hndl" in entries


@pytest.mark.parametrize("available,expected", [("both", "0.3.2"), ("candidate_only", "0.4.0.dev3")])
def test_pip_selection_with_both_and_candidate_only_availability(tmp_path, built_wheels, available, expected):
    wheelhouse = tmp_path / "wheelhouse"
    wheelhouse.mkdir()
    profiles = ("STABLE", "CANDIDATE") if available == "both" else ("CANDIDATE",)
    for profile in profiles:
        shutil.copy2(built_wheels[profile], wheelhouse)
    assert {path.name for path in wheelhouse.iterdir()} == {built_wheels[profile].name for profile in profiles}
    report = tmp_path / "selection.json"
    result = subprocess.run([sys.executable, "-m", "pip", "--isolated", "install", "--dry-run",
        "--ignore-installed", "--no-deps", "--no-index", "--find-links", str(wheelhouse),
        "--report", str(report), "supra-particle-sliders"], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert [item["metadata"]["version"] for item in json.loads(report.read_text())["install"]] == [expected]
