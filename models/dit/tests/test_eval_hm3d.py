"""Unit tests for models.dit.eval_hm3d."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from models.dit.eval_hm3d import evaluate_heldout_hm3d, load_split_episode_ids
from models.dit.train import train_dit
from models.vae.latent_io import save_latents
from models.vae.sdvae import SDVAE


def _write_synthetic_episode(path: Path, num_frames: int = 8, seed: int = 1) -> Path:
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


def test_load_split_episode_ids_and_heldout_eval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
    assert load_split_episode_ids(split_path, split="val") == ["ep_1022", "ep_1023"]

    latents_dir = tmp_path / "latents"
    ep_train = _write_synthetic_episode(latents_dir / "ep_1001.npz", seed=1)
    _write_synthetic_episode(latents_dir / "ep_1022.npz", seed=2)
    _write_synthetic_episode(latents_dir / "ep_1023.npz", seed=3)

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
        checkpoint_name="train_only.pt",
    )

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
    vae = SDVAE(device="cpu")

    result = evaluate_heldout_hm3d(
        Path(str(summary["checkpoint_path"])),
        split_path=split_path,
        latents_dir=latents_dir,
        raw_dir=tmp_path / "raw_missing",
        split="val",
        batch_size=4,
        eval_refine_samples=2,
        num_inference_steps=2,
        device="cpu",
        seed=42,
        vae=vae,
    )

    assert result["episode_count"] == 2
    assert result["windows"] == 8
    assert math.isfinite(float(result["val_mse_mean"]))
    assert math.isfinite(float(result["psnr_vs_vae_mean"]))
    assert 0.0 <= float(result["ssim_vs_vae_mean"]) <= 1.0
    assert result["psnr_vs_raw_mean"] is None
