from copy import deepcopy

import torch
from particle_sliders.engine import _hash
from particle_sliders.lifecycle import SessionConfig

from supra import native_io, paired
from .test_thin_relocation import assets


def test_native_qkvo_exact_resume_and_raw(assets):
    runtime, native_config, cache, contexts = assets
    # The fixture's disabled legacy shells have rank 2. All active branches must be rank 16.
    runtime.rank = 16
    config = SessionConfig("supra", "paired-supra-cpu",
        native_config=native_config, cache=str(cache), cache_sha256=native_io.file_sha(cache),
        contexts=str(contexts), contexts_sha256=native_io.file_sha(contexts),
        frozen_base_sha256=native_io.frozen_digest(runtime), device="cpu", steps=2, batch=2, seed=7)
    frozen = _hash(runtime.model.state_dict())
    with paired.BACKEND.open(config, runtime=runtime) as session:
        game = session.game
        assert game.signature["pg_version"] == "0.17.0" and game.sigma == .15
        assert game.network.particles.shape == (256, 4)
        assert len(game.network.branches) == 8 * len(runtime.model.blocks)
        assert all(branch.down.out_features == 16 for branch in game.network.branches)
        assert game.critic is not None and game.provider is not None and game.conditions is None
        assert torch.allclose(game.evaluate(0), game.rows[0].neutral)
        session.step()
        midway = session.checkpoint()
        session.step()
        final, expected = deepcopy(game.state_dict()), game.evaluate(0)
        raw = session.export_inference(selection="raw")
        assert not torch.equal(expected, game.rows[0].neutral)
    with paired.BACKEND.open_training(config, runtime=runtime, resume=midway) as session:
        session.step()
        assert _hash(session.game.state_dict()) == _hash(final)
    from unittest.mock import patch
    from particle_sliders.inference import open_inference
    with patch("supra.paired.native", return_value=runtime), open_inference(raw, backend=paired.INFERENCE_BACKEND,
            options=dict(device="cpu", frozen_base_sha256=config.options["frozen_base_sha256"])) as session:
        assert session.binding.network.particles.shape == (256, 4)
    assert _hash(runtime.model.state_dict()) == frozen


def test_installed_paired_backend_loads_current_full_and_raw(assets):
    from unittest.mock import patch

    from particle_sliders.inference import open_inference
    from particle_sliders.lifecycle import backend

    runtime, native_config, cache, contexts = assets
    runtime.rank = 16
    identity = native_io.frozen_digest(runtime)
    config = SessionConfig(
        "supra", "paired-supra-load", native_config=native_config,
        cache=str(cache), cache_sha256=native_io.file_sha(cache),
        contexts=str(contexts), contexts_sha256=native_io.file_sha(contexts),
        frozen_base_sha256=identity, device="cpu", steps=2, batch=2, seed=7,
    )
    installed = backend("supra")
    with installed.open_training(config, runtime=runtime) as session:
        assert session.game.signature["pg_version"] == "0.17.0"
        assert session.game.recipe.effective_critic_formulation == "unified_v17"
        expected = session.evaluate(0)
        full = session.checkpoint()
        raw = session.export_inference(selection="raw")
    with installed.open_training(config, runtime=runtime, resume=full) as session:
        assert session.game.completed_steps == 0 and torch.equal(session.evaluate(0), expected)
    with patch("supra.paired.native", return_value=runtime), open_inference(
        raw, options=dict(device="cpu", frozen_base_sha256=identity)
    ) as session:
        assert session.binding.network.particles.shape == (256, 4)
