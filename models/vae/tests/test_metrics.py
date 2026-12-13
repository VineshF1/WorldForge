"""Unit tests for models.vae.metrics and models.vae.roundtrip."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from models.vae.metrics import psnr, ssim
from models.vae.roundtrip import main as roundtrip_main


def test_identical_images_return_inf_and_one() -> None:
    rng = np.random.default_rng(7)
    img = rng.uniform(-1.0, 1.0, size=(32, 32, 3)).astype(np.float32)

    assert math.isinf(psnr(img, img.copy()))
    assert ssim(img, img.copy()) == 1.0


def test_small_noise_returns_finite_psnr_and_ssim_below_one() -> None:
    rng = np.random.default_rng(11)
    clean = rng.uniform(-0.8, 0.8, size=(32, 32, 3)).astype(np.float32)
    noisy = (clean + rng.normal(0.0, 0.02, size=clean.shape)).astype(np.float32)

    psnr_val = psnr(clean, noisy)
    ssim_val = ssim(clean, noisy)

    assert math.isfinite(psnr_val)
    assert psnr_val > 25.0
    assert 0.0 < ssim_val < 1.0


def test_shape_mismatch_raises() -> None:
    a = np.zeros((32, 32, 3), dtype=np.float32)
    b = np.zeros((32, 16, 3), dtype=np.float32)

    with pytest.raises(ValueError, match="Shape mismatch"):
        psnr(a, b)
    with pytest.raises(ValueError, match="Shape mismatch"):
        ssim(a, b)


def test_non_float_or_non_3d_rejected() -> None:
    u8 = np.zeros((32, 32, 3), dtype=np.uint8)
    f32 = np.zeros((32, 32, 3), dtype=np.float32)

    with pytest.raises(ValueError, match="floating dtype"):
        psnr(u8, f32)
    with pytest.raises(ValueError, match="3D"):
        ssim(np.zeros((32, 32), dtype=np.float32), np.zeros((32, 32), dtype=np.float32))


def test_roundtrip_cli_gradient_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    class _FakeVAE:
        def to(self, _device: torch.device) -> _FakeVAE:
            return self

        def eval(self) -> _FakeVAE:
            return self

        def encode(self, frames: torch.Tensor) -> SimpleNamespace:
            mode = torch.zeros((frames.shape[0], 4, 16, 16), dtype=frames.dtype)
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: mode))

        def decode(self, latents: torch.Tensor) -> SimpleNamespace:
            sample = torch.full((latents.shape[0], 3, 128, 128), 0.1, dtype=latents.dtype)
            return SimpleNamespace(sample=sample)

    monkeypatch.setattr(
        "models.vae.sdvae.AutoencoderKL.from_pretrained",
        lambda *_args, **_kwargs: _FakeVAE(),
    )

    out_path = tmp_path / "roundtrip.png"
    missing_frame = tmp_path / "missing.png"
    exit_code = roundtrip_main(["--frame", str(missing_frame), "--out", str(out_path), "--device", "cpu"])

    assert exit_code == 0
    assert out_path.is_file()
    with Image.open(out_path) as img:
        assert img.size == (384, 128)

    stdout = capsys.readouterr().out
    assert "synthetic 128x128 RGB gradient" in stdout
    assert "PSNR:" in stdout
    assert "SSIM:" in stdout
