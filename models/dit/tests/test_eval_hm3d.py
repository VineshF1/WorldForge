"""Unit tests for models.dit.eval_hm3d."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from models.dit.eval_hm3d import (
    compute_hole_metrics,
    evaluate_heldout_hm3d,
    load_split_episode_ids,
)
from models.dit.train import train_dit
from models.vae.latent_io import save_latents
from models.vae.sdvae import SDVAE
from training.dataset import EpisodeLatents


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
    assert float(result["refine_median_ms"]) >= 0.0
    assert float(result["elapsed_ms"]) > 0.0

def test_consistency_checkpoint_runs_consistency_sampler_in_eval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from models.dit import eval_hm3d as eval_hm3d_mod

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
    ep_train = _write_synthetic_episode(latents_dir / "ep_1001.npz", seed=30)
    _write_synthetic_episode(latents_dir / "ep_1022.npz", seed=31)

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
        checkpoint_name="ddim_base.pt",
    )
    payload = torch.load(
        Path(str(summary["checkpoint_path"])), map_location="cpu", weights_only=False
    )
    payload["sampler"] = "consistency"
    payload["sigma_data"] = 0.7
    cd_path = tmp_path / "cd_eval.pt"
    torch.save(payload, cd_path)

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

    forward_calls = 0
    orig_load = eval_hm3d_mod.load_checkpoint

    def _counting_load(path: Path, device: str = "auto") -> tuple[torch.nn.Module, dict]:
        model, meta = orig_load(path, device=device)
        orig_forward = model.forward

        def _wrapped_forward(*args, **kwargs):
            nonlocal forward_calls
            forward_calls += 1
            return orig_forward(*args, **kwargs)

        model.forward = _wrapped_forward  # type: ignore[method-assign]
        return model, meta

    monkeypatch.setattr("models.dit.eval_hm3d.load_checkpoint", _counting_load)

    result = evaluate_heldout_hm3d(
        cd_path,
        split_path=split_path,
        latents_dir=latents_dir,
        raw_dir=tmp_path / "raw_missing",
        split="val",
        batch_size=4,
        eval_refine_samples=1,
        num_inference_steps=4,
        device="cpu",
        seed=42,
        vae=vae,
    )

    assert result["sampler"] == "consistency"
    assert result["num_inference_steps"] == 4
    # 1 batched MSE pass (4 windows) + 1 refine sample * 4 consistency steps.
    assert forward_calls == 5
    assert math.isfinite(float(result["psnr_vs_vae_hole_mean"]))


def test_uneven_last_batch_matches_batch_size_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Weighted sample MSE must give identical results for batch_size=3 vs batch_size=1."""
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
    ep_train = _write_synthetic_episode(latents_dir / "ep_1001.npz", seed=10)
    _write_synthetic_episode(latents_dir / "ep_1022.npz", seed=11)
    _write_synthetic_episode(latents_dir / "ep_1023.npz", seed=12)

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
        checkpoint_name="uneven_test.pt",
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

    # 8 total windows: batch_size=3 leaves an uneven last batch of size 2.
    res_bs1 = evaluate_heldout_hm3d(
        Path(str(summary["checkpoint_path"])),
        split_path=split_path,
        latents_dir=latents_dir,
        raw_dir=tmp_path / "raw_missing",
        split="val",
        batch_size=1,
        eval_refine_samples=2,
        num_inference_steps=4,
        device="cpu",
        seed=42,
        vae=vae,
    )
    res_bs3 = evaluate_heldout_hm3d(
        Path(str(summary["checkpoint_path"])),
        split_path=split_path,
        latents_dir=latents_dir,
        raw_dir=tmp_path / "raw_missing",
        split="val",
        batch_size=3,
        eval_refine_samples=2,
        num_inference_steps=4,
        device="cpu",
        seed=42,
        vae=vae,
    )
    assert res_bs3["val_mse_mean"] == pytest.approx(res_bs1["val_mse_mean"], rel=1e-6, abs=1e-7)
    assert res_bs3["val_mse_std"] == pytest.approx(res_bs1["val_mse_std"], rel=1e-6, abs=1e-7)


def test_non_contiguous_frame_indices_and_hole_only_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Raw lookup must use episode.frame_indices and hole PSNR must isolate hole errors."""
    from models.dit import eval_hm3d as eval_hm3d_mod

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
    ep_train = _write_synthetic_episode(latents_dir / "ep_1001.npz", seed=20)
    _write_synthetic_episode(latents_dir / "ep_1022.npz", seed=21)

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
        checkpoint_name="frame_idx_test.pt",
    )

    class _ShiftedEpisode(EpisodeLatents):
        def __init__(self, path: Path) -> None:
            super().__init__(path)
            # Replace contiguous 0..7 with gapped frame indices [10, 20, 30, ...].
            self.frame_indices = np.arange(len(self), dtype=np.int64) * 10 + 10

    monkeypatch.setattr("models.dit.eval_hm3d.EpisodeLatents", _ShiftedEpisode)

    seen_frame_indices: list[int] = []

    def _fake_load_raw(_raw_dir: Path, _ep_id: str, frame_idx: int) -> np.ndarray:
        seen_frame_indices.append(frame_idx)
        return np.zeros((128, 128, 3), dtype=np.float32)

    monkeypatch.setattr("models.dit.eval_hm3d._load_raw_frame_float", _fake_load_raw)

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

    # Verify executed DDIM forward count matches requested --steps 8.
    forward_calls = 0
    orig_load = eval_hm3d_mod.load_checkpoint

    def _counting_load(path: Path, device: str = "auto") -> tuple[torch.nn.Module, dict]:
        model, meta = orig_load(path, device=device)
        orig_forward = model.forward

        def _wrapped_forward(*args, **kwargs):
            nonlocal forward_calls
            forward_calls += 1
            return orig_forward(*args, **kwargs)

        model.forward = _wrapped_forward  # type: ignore[method-assign]
        return model, meta

    monkeypatch.setattr("models.dit.eval_hm3d.load_checkpoint", _counting_load)

    result = evaluate_heldout_hm3d(
        Path(str(summary["checkpoint_path"])),
        split_path=split_path,
        latents_dir=latents_dir,
        raw_dir=tmp_path / "raw",
        split="val",
        batch_size=4,
        eval_refine_samples=1,
        num_inference_steps=8,
        device="cpu",
        seed=42,
        vae=vae,
    )

    # First window t=3 targets pos=4 -> frame_indices[4] == 50 (not 4).
    assert seen_frame_indices == [50]
    assert result["hole_fraction"] == pytest.approx(0.25)
    assert result["num_inference_steps"] == 8
    assert result["sampler"] == "ddim"
    # 1 batched MSE pass (batch_size=4, 4 windows) + 1 refine sample * 8 DDIM steps = 9 forward calls.
    assert forward_calls == 9
    assert float(result["psnr_vs_vae_hole_mean"]) < float(result["psnr_vs_vae_mean"])

    # Direct compute_hole_metrics check: zero error outside hole vs error inside hole.
    tgt = np.zeros((32, 32, 3), dtype=np.float32)
    pred = np.zeros((32, 32, 3), dtype=np.float32)
    mask = np.zeros((32, 32), dtype=bool)
    mask[:, 24:] = True
    pred[:, 24:] = 0.5
    h_psnr, h_ssim = compute_hole_metrics(tgt, pred, mask)
    assert h_psnr == pytest.approx(10.0 * math.log10(4.0 / 0.25))
    assert h_ssim < 1.0
