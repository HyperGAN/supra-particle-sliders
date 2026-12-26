from copy import deepcopy
import hashlib
from pathlib import Path

import pytest
import torch
from particle_sliders.engine import _hash
from particle_sliders.lifecycle import SessionConfig

from supra import native_io, paired, paired_joint2
from . import test_thin_relocation

assets = test_thin_relocation.assets

# (module, backend name, critic class name): fresh joint2 first, archived cycle28 side by side.
FORMULATIONS = [(paired_joint2, "supra_joint2", "JointComparatorCritic"),
                (paired, "supra", "PairedFormCritic")]
IDS = ["joint2", "cycle28"]


def _config(name, cohort, runtime, native_config, cache, contexts):
    return SessionConfig(name, cohort,
        native_config=native_config, cache=str(cache), cache_sha256=native_io.file_sha(cache),
        contexts=str(contexts), contexts_sha256=native_io.file_sha(contexts),
        frozen_base_sha256=native_io.frozen_digest(runtime), device="cpu", steps=2, batch=2, seed=7)


@pytest.mark.parametrize("module,name,critic", FORMULATIONS, ids=IDS)
def test_native_qkvo_exact_resume_and_raw(assets, module, name, critic):
    from unittest.mock import patch
    from particle_sliders.inference import open_inference
    runtime, native_config, cache, contexts = assets
    # The fixture's disabled legacy shells have rank 2. All active branches must be rank 16.
    runtime.rank = 16
    config = _config(name, "paired-supra-cpu", runtime, native_config, cache, contexts)
    frozen = _hash(runtime.model.state_dict())
    with module.BACKEND.open(config, runtime=runtime) as session:
        game = session.game
        assert game.signature["pg_version"] == "0.18.1" and game.sigma == .15
        assert game.network.particles.shape == (256, 4)
        assert len(game.network.branches) == 8 * len(runtime.model.blocks)
        assert all(branch.down.out_features == 16 for branch in game.network.branches)
        assert type(game.critic).__name__ == critic
        assert game.critic is not None and game.provider is not None and game.conditions is None
        assert torch.allclose(game.evaluate(0), game.rows[0].neutral)
        session.step()
        midway = session.checkpoint()
        session.step()
        final, expected = deepcopy(game.state_dict()), game.evaluate(0)
        raw = session.export_inference(selection="raw")
        assert not torch.equal(expected, game.rows[0].neutral)
    with module.BACKEND.open_training(config, runtime=runtime, resume=midway) as session:
        session.step()
        assert _hash(session.game.state_dict()) == _hash(final)
    with patch(f"{module.__name__}.native", return_value=runtime), open_inference(raw, backend=module.INFERENCE_BACKEND,
            options=dict(device="cpu", frozen_base_sha256=config.options["frozen_base_sha256"])) as session:
        assert session.binding.network.particles.shape == (256, 4)
    assert _hash(runtime.model.state_dict()) == frozen


def test_joint2_shares_one_net_and_stamps_the_winner(assets):
    from particle_sliders import joint2
    runtime, native_config, cache, contexts = assets
    runtime.rank = 16
    config = _config("supra_joint2", "paired-supra-joint2", runtime, native_config, cache, contexts)
    with paired_joint2.BACKEND.open(config, runtime=runtime) as session:
        network = session.game.network
        assert all(branch.net is network.net for branch in network.branches)
        assert sum(1 for m in network.modules() if isinstance(m, joint2.SharedMixingNet)) == 1
        assert session.binding.inference.configuration == joint2.geometry()
        assert session.binding.inference.identity["protocol"] == paired_joint2.PROTOCOL
        assert session.game.backend.fresh_initialization["formulation"] == joint2.PROFILE
        assert session.game.recipe.effective_critic_formulation == joint2.PRESET


def test_joint2_cli_delivers_both_formats_from_one_live_fit(assets, tmp_path):
    from particle_sliders.execution.session_worker import deliver, export_policy, save_checkpoint
    from particle_sliders.export_v2 import EXPORT_V2, verify_receipt
    from particle_sliders.inference import read_inference
    from particle_sliders.lifecycle import read_packet

    runtime, native_config, cache, contexts = assets
    runtime.rank = 16
    config = _config("supra_joint2", "delivery", runtime, native_config, cache, contexts)
    full = tmp_path / "training.pt"
    with paired_joint2.BACKEND.open(config, runtime=runtime) as session:
        session.step()
        checkpoint = save_checkpoint(session, full, export_policy(None, None))
        assert export_policy(None, full) == EXPORT_V2
        deliver(session, tmp_path, checkpoint, selection="raw", export_format="both")
        assert session.checkpoint()["sha256"] == read_packet(full)["sha256"]
    local, portable = tmp_path / "adapter.pt", tmp_path / "adapter-v2.pt"
    first, second = verify_receipt(local), verify_receipt(portable)
    assert first["report"] == second["report"]
    assert first["training_sha256"] == second["training_sha256"] == checkpoint["sha256"]
    assert _hash(read_packet(local)["payload"]["adapter"]["network"]) == _hash(read_inference(portable)["network"])


@pytest.mark.parametrize("module,name,critic", FORMULATIONS, ids=IDS)
def test_installed_paired_backend_loads_current_full_and_raw(assets, module, name, critic):
    from unittest.mock import patch

    from particle_sliders.inference import open_inference
    from particle_sliders.lifecycle import BackendUnavailable, backend

    runtime, native_config, cache, contexts = assets
    runtime.rank = 16
    identity = native_io.frozen_digest(runtime)
    config = _config(name, "paired-supra-load", runtime, native_config, cache, contexts)
    installed = backend(name)
    with installed.open_training(config, runtime=runtime) as session:
        assert session.game.signature["pg_version"] == "0.18.1"
        assert session.game.recipe.effective_critic_formulation == "unified_v20"
        expected = session.evaluate(0)
        full = session.checkpoint()
        raw = session.export_inference(selection="raw")
    with installed.open_training(config, runtime=runtime, resume=full) as session:
        assert session.game.completed_steps == 0 and torch.equal(session.evaluate(0), expected)
    with patch(f"{module.__name__}.native", return_value=runtime), open_inference(
        raw, options=dict(device="cpu", frozen_base_sha256=identity)
    ) as session:
        assert session.binding.network.particles.shape == (256, 4)
    # Each RAW stays bound to its own backend and formulation.
    other = paired if module is paired_joint2 else paired_joint2
    with pytest.raises(BackendUnavailable, match="registration differs"):
        with patch(f"{other.__name__}.native", return_value=runtime), open_inference(
            raw, backend=other.INFERENCE_BACKEND, options=dict(device="cpu", frozen_base_sha256=identity)):
            pass


def test_fresh_profile_trains_joint2_and_archived_profile_keeps_cycle28():
    from supra.training_profile import cycle28_profile, profile
    assert profile()["name"] == "supra" and profile()["backend"] == "supra_joint2"
    assert cycle28_profile()["name"] == "supra_cycle28" and cycle28_profile()["backend"] == "supra"


def test_cycle28_source_stays_byte_identical_for_archived_artifacts():
    # Archived RAW/FULL identities bind the sha256 of supra/paired.py and its module name.
    digest = hashlib.sha256(Path(paired.__file__).read_bytes()).hexdigest()
    assert digest == "9b579bd8af4bcbc02d3030747f2f52a7edaee1af789e8d7ee838db19cb4343db"
    assert paired.BACKEND.name == paired.INFERENCE_BACKEND.name == "supra"
    assert paired_joint2.BACKEND.name == paired_joint2.INFERENCE_BACKEND.name == "supra_joint2"
