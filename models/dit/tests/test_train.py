"""Unit tests for models.dit.train."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from models.dit.train import train_dit
from models.vae.latent_io import save_latents


def _write_synthetic_latent(path: Path, num_frames: int = 10, seed: int = 7) -> Path:
    rng = np.random.default_rng(seed)
    save_latents(
        path,
        rng.standard_normal((num_frames, 4, 16, 16), dtype=np.float32),
        np.arange(num_frames, dtype=np.int64) % 8,
        np.arange(num_frames, dtype=np.int64),
        0.18215,
        "stabilityai/sd-vae-ft-mse",
        path.stem,
    )
    return path


def test_train_step_loss_and_checkpoint_save(tmp_path: Path) -> None:
    npz_path = _write_synthetic_latent(tmp_path / "ep_1001.npz")
    ckpt_dir = tmp_path / "checkpoints"

    summary = train_dit(
        [npz_path],
        steps=3,
        batch_size=2,
        context=4,
        lr=1e-3,
        seed=42,
        device="cpu",
        hidden_dim=32,
        depth=1,
        num_heads=4,
        out_dir=ckpt_dir,
        checkpoint_name="smoke.pt",
    )

    ckpt_path = ckpt_dir / "smoke.pt"
    assert ckpt_path.is_file()
    assert not ckpt_path.with_suffix(".tmp.pt").exists()
    assert summary["steps"] == 3
    losses = summary["losses"]
    assert isinstance(losses, list)
    assert len(losses) == 3
    assert all(isinstance(val, float) and math.isfinite(val) and val > 0.0 for val in losses)

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert payload["step"] == 3
    assert payload["final_loss"] == losses[-1]
    assert payload["episodes"] == ["ep_1001"]
    assert "model_state_dict" in payload
    assert payload["sampler"] == "ddim"
    assert payload["config"]["hidden_dim"] == 32


def test_train_is_deterministic_with_seed(tmp_path: Path) -> None:
    npz_path = _write_synthetic_latent(tmp_path / "ep_1002.npz", seed=13)

    run_a = train_dit(
        [npz_path],
        steps=2,
        batch_size=2,
        seed=123,
        device="cpu",
        hidden_dim=32,
        depth=1,
        num_heads=4,
        out_dir=tmp_path / "ckpt_a",
        checkpoint_name="a.pt",
    )
    run_b = train_dit(
        [npz_path],
        steps=2,
        batch_size=2,
        seed=123,
        device="cpu",
        hidden_dim=32,
        depth=1,
        num_heads=4,
        out_dir=tmp_path / "ckpt_b",
        checkpoint_name="b.pt",
    )

    assert run_a["losses"] == run_b["losses"]
