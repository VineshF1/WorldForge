"""Unit tests for models.dit.rollout_eval."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from models.dit.rollout_eval import ACTION_POLICY_AFTER_GT, evaluate_rollouts
from models.dit.train import train_dit
from models.vae.latent_io import save_latents
from models.vae.sdvae import SDVAE


def _write_episode(
    path: Path,
    num_frames: int,
    seed: int,
    *,
    actions: np.ndarray | None = None,
) -> Path:
    rng = np.random.default_rng(seed)
    act_arr = (
        actions.astype(np.int64)
        if actions is not None
        else (np.arange(num_frames, dtype=np.int64) % 8)
    )
    save_latents(
        path,
        rng.standard_normal((num_frames, 4, 16, 16), dtype=np.float32),
        act_arr,
        np.arange(num_frames, dtype=np.int64),
        0.18215,
        "stabilityai/sd-vae-ft-mse",
        path.stem,
    )
    return path


def _setup_fake_vae(monkeypatch: pytest.MonkeyPatch) -> SDVAE:
    class _FakeAE:
        def to(self, _device: torch.device) -> _FakeAE:
            return self

        def eval(self) -> _FakeAE:
            return self

        def decode(self, z: torch.Tensor) -> SimpleNamespace:
            up = torch.nn.functional.interpolate(z[:, :3], size=(128, 128), mode="nearest")
            return SimpleNamespace(sample=up.clamp(-1.0, 1.0))

    monkeypatch.setattr(
        "models.vae.sdvae.AutoencoderKL.from_pretrained",
        lambda *_args, **_kwargs: _FakeAE(),
    )
    return SDVAE(device="cpu")


def test_deterministic_rollout_horizons_30_and_100(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rollout must be deterministic for fixed seed, vary with seed, and bound GT metrics."""
    split_path = tmp_path / "hm3d_split.json"
    split_path.write_text(
        json.dumps(
            {
                "splits": {
                    "train": {"episode_ids": ["ep_1001"]},
                    "val": {"episode_ids": ["ep_1022", "ep_1023"]},
                }
            }
        ),
        encoding="utf-8",
    )
    latents_dir = tmp_path / "latents"
    ep_train = _write_episode(latents_dir / "ep_1001.npz", num_frames=10, seed=1)
    _write_episode(latents_dir / "ep_1022.npz", num_frames=10, seed=2)
    _write_episode(latents_dir / "ep_1023.npz", num_frames=10, seed=3)

    summary = train_dit(
        [ep_train],
        steps=2,
        batch_size=2,
        seed=42,
        device="cpu",
        hidden_dim=32,
        depth=1,
        num_heads=4,
        out_dir=tmp_path / "ckpt",
        checkpoint_name="rollout_test.pt",
    )
    vae = _setup_fake_vae(monkeypatch)
    ckpt = Path(str(summary["checkpoint_path"]))

    run_a = evaluate_rollouts(
        ckpt,
        horizons=(30, 100),
        split_path=split_path,
        latents_dir=latents_dir,
        raw_dir=tmp_path / "raw_missing",
        split="val",
        num_inference_steps=8,
        decode_every=3,
        device="cpu",
        seed=42,
        vae=vae,
    )
    run_b = evaluate_rollouts(
        ckpt,
        horizons=(30, 100),
        split_path=split_path,
        latents_dir=latents_dir,
        raw_dir=tmp_path / "raw_missing",
        split="val",
        num_inference_steps=8,
        decode_every=3,
        device="cpu",
        seed=42,
        vae=vae,
    )
    run_other_seed = evaluate_rollouts(
        ckpt,
        horizons=(30,),
        split_path=split_path,
        latents_dir=latents_dir,
        raw_dir=tmp_path / "raw_missing",
        split="val",
        num_inference_steps=8,
        decode_every=3,
        device="cpu",
        seed=99,
        vae=vae,
    )

    # With 10 frames and N=4 context, exactly 6 steps have ground truth.
    h30 = run_a["horizons"][30]
    h100 = run_a["horizons"][100]
    assert run_a["start_index"] == 3
    assert run_a["post_gt_action_policy"] == ACTION_POLICY_AFTER_GT
    assert h30["grounded_steps_per_ep"] == [6, 6]
    assert h30["unsupervised_steps_per_ep"] == [24, 24]
    assert h100["grounded_steps_per_ep"] == [6, 6]
    assert h100["unsupervised_steps_per_ep"] == [94, 94]
    assert h30["executed_steps"] == 8
    assert h100["executed_steps"] == 8
    assert math.isfinite(float(h30["latent_mse_mean"]))
    assert math.isfinite(float(h100["drift_mse_mean"]))
    assert math.isfinite(float(h30["full_psnr_vae_mean"]))
    assert math.isfinite(float(h30["hole_psnr_vae_mean"]))
    assert len(h30["per_episode"]) == 2

    # Same seed is bit-for-bit reproducible; different seed alters latent predictions.
    assert h30["latent_mse_mean"] == pytest.approx(
        run_b["horizons"][30]["latent_mse_mean"], abs=1e-7
    )
    assert h100["drift_mse_mean"] == pytest.approx(
        run_b["horizons"][100]["drift_mse_mean"], abs=1e-7
    )
    assert h30["latent_mse_mean"] != pytest.approx(
        run_other_seed["horizons"][30]["latent_mse_mean"], abs=1e-5
    )


def test_rollout_post_gt_action_policy_repeat_last(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After ground truth ends, rollout must use repeat_last action policy."""
    split_path = tmp_path / "hm3d_split.json"
    split_path.write_text(
        json.dumps(
            {
                "splits": {
                    "train": {"episode_ids": ["ep_1001"]},
                    "val": {"episode_ids": ["ep_1022"]},
                }
            }
        ),
        encoding="utf-8",
    )
    latents_dir = tmp_path / "latents"
    ep_train = _write_episode(latents_dir / "ep_1001.npz", num_frames=10, seed=10)
    # Last valid action is 5; grounded actions for pos 4..9 are [4, 6, 7, 1, 2, 5].
    custom_actions = np.array([0, 1, 2, 3, 4, 6, 7, 1, 2, 5], dtype=np.int64)
    _write_episode(
        latents_dir / "ep_1022.npz",
        num_frames=10,
        seed=11,
        actions=custom_actions,
    )

    summary = train_dit(
        [ep_train],
        steps=2,
        batch_size=2,
        seed=42,
        device="cpu",
        hidden_dim=32,
        depth=1,
        num_heads=4,
        out_dir=tmp_path / "ckpt",
        checkpoint_name="rollout_policy_test.pt",
    )
    vae = _setup_fake_vae(monkeypatch)

    seen_actions: list[int] = []
    from models.dit import rollout_eval as rollout_mod

    orig_refine = rollout_mod.refine_latents

    def _recording_refine(model, ctx, action, hole_mask, **kwargs):
        seen_actions.append(int(action))
        return orig_refine(model, ctx, action, hole_mask, **kwargs)

    monkeypatch.setattr("models.dit.rollout_eval.refine_latents", _recording_refine)

    out = evaluate_rollouts(
        Path(str(summary["checkpoint_path"])),
        horizons=(12,),
        split_path=split_path,
        latents_dir=latents_dir,
        raw_dir=tmp_path / "raw_missing",
        split="val",
        num_inference_steps=4,
        decode_every=6,
        device="cpu",
        seed=42,
        vae=vae,
    )

    assert out["post_gt_action_policy"] == "repeat_last"
    assert out["horizons"][12]["grounded_steps_per_ep"] == [6]
    assert out["horizons"][12]["unsupervised_steps_per_ep"] == [6]
    # Steps 0..5 use GT actions [4, 6, 7, 1, 2, 5]; steps 6..11 repeat final action 5.
    assert seen_actions == [4, 6, 7, 1, 2, 5, 5, 5, 5, 5, 5, 5]
