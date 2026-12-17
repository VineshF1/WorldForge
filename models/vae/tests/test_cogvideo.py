"""Unit and optional integration tests for models.vae.cogvideo."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from models.vae.cogvideo import (
    DEFAULT_COGVIDEO_MODEL_ID,
    DEFAULT_COGVIDEO_SUBFOLDER,
    DEFAULT_FALLBACK_SCALING_FACTOR,
    CogVideoVAE,
)


class _FakeCogVideoVAE:
    """Fake 5D causal VAE capturing `[B, C, T, H, W]` layouts and compressing time/space."""

    def __init__(self, scaling_factor: float | None = 1.15258426) -> None:
        self.config = SimpleNamespace() if scaling_factor is None else SimpleNamespace(
            scaling_factor=scaling_factor
        )
        self.to_device: torch.device | None = None
        self.eval_called = False
        self.encode_input_shape: tuple[int, ...] | None = None
        self.decode_input_shape: tuple[int, ...] | None = None
        self.decode_input: torch.Tensor | None = None

    def to(self, device: torch.device) -> _FakeCogVideoVAE:
        self.to_device = device
        return self

    def eval(self) -> _FakeCogVideoVAE:
        self.eval_called = True
        return self

    def encode(self, x: torch.Tensor) -> SimpleNamespace:
        # Expect [1, 3, T, H, W], return [1, 16, T_lat, H//8, W//8]
        self.encode_input_shape = tuple(x.shape)
        b, _c, t, h, w = x.shape
        t_lat = max(1, (t + 3) // 4)
        mode = torch.full((b, 16, t_lat, h // 8, w // 8), 2.0, dtype=x.dtype, device=x.device)
        return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: mode))

    def decode(self, z: torch.Tensor) -> SimpleNamespace:
        # Expect [1, 16, T_lat, h, w], return [1, 3, T_out, h*8, w*8]
        self.decode_input_shape = tuple(z.shape)
        self.decode_input = z
        b, _c, t_lat, h, w = z.shape
        t_out = t_lat * 4 - 3 if t_lat > 1 else 1
        sample = torch.full((b, 3, t_out, h * 8, w * 8), -0.5, dtype=z.dtype, device=z.device)
        return SimpleNamespace(sample=sample)


def test_cogvideo_shape_permutation_and_config_scale(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_vae = _FakeCogVideoVAE(scaling_factor=1.15258426)
    calls: list[tuple[str, object, object]] = []

    def _fake_from_pretrained(model_id: str, **kwargs: object) -> _FakeCogVideoVAE:
        calls.append((model_id, kwargs.get("subfolder"), kwargs.get("torch_dtype")))
        return fake_vae

    monkeypatch.setattr(
        "models.vae.cogvideo.AutoencoderKLCogVideoX.from_pretrained",
        _fake_from_pretrained,
    )

    wrapper = CogVideoVAE(device="cpu", dtype=torch.float16)
    assert calls == [(DEFAULT_COGVIDEO_MODEL_ID, DEFAULT_COGVIDEO_SUBFOLDER, torch.float32)]
    assert wrapper.dtype == torch.float32
    assert wrapper.latent_scale == pytest.approx(1.15258426)
    assert wrapper.scaling_factor_source == "vae.config.scaling_factor"
    assert fake_vae.eval_called is True

    frames = torch.linspace(-1.0, 1.0, 5 * 3 * 64 * 64, dtype=torch.float32).reshape(5, 3, 64, 64)
    latents = wrapper.encode(frames)
    assert fake_vae.encode_input_shape == (1, 3, 5, 64, 64)
    assert latents.shape == (2, 16, 8, 8)
    assert torch.allclose(latents, torch.full((2, 16, 8, 8), 2.0 * 1.15258426))

    decoded = wrapper.decode(latents)
    assert fake_vae.decode_input_shape == (1, 16, 2, 8, 8)
    assert fake_vae.decode_input is not None
    assert torch.allclose(fake_vae.decode_input, torch.full((1, 16, 2, 8, 8), 2.0))
    assert decoded.shape == (5, 3, 64, 64)


def test_cogvideo_scaling_factor_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_vae = _FakeCogVideoVAE(scaling_factor=None)
    monkeypatch.setattr(
        "models.vae.cogvideo.AutoencoderKLCogVideoX.from_pretrained",
        lambda *_args, **_kwargs: fake_vae,
    )

    wrapper = CogVideoVAE(device="cpu")
    assert wrapper.latent_scale == DEFAULT_FALLBACK_SCALING_FACTOR
    assert wrapper.scaling_factor_source == "fallback_1.0"

    frames = torch.zeros((5, 3, 64, 64), dtype=torch.float32)
    latents = wrapper.encode(frames)
    assert latents.shape == (2, 16, 8, 8)
    assert torch.allclose(latents, torch.full((2, 16, 8, 8), 2.0))


@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("WORLDFORGE_TEST_VIDEO_VAE") != "1",
    reason="Set WORLDFORGE_TEST_VIDEO_VAE=1 to download and run CogVideoX-2b VAE weights",
)
def test_cogvideo_real_weights_smoke() -> None:
    wrapper = CogVideoVAE(device="auto", dtype=torch.float32)
    frames = torch.zeros((5, 3, 64, 64), dtype=torch.float32)
    latents = wrapper.encode(frames)
    assert latents.ndim == 4
    assert torch.isfinite(latents).all()

    decoded = wrapper.decode(latents)
    assert decoded.ndim == 4
    assert decoded.shape[1:] == (3, 64, 64)
    assert torch.isfinite(decoded).all()
