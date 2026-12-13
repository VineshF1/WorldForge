"""Unit and optional integration tests for models.vae.sdvae."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from models.vae.sdvae import DEFAULT_MODEL_ID, SD_VAE_LATENT_SCALE, SDVAE


class _FakeLatentDist:
    def __init__(self, mode_tensor: torch.Tensor) -> None:
        self._mode_tensor = mode_tensor

    def mode(self) -> torch.Tensor:
        return self._mode_tensor


class _FakeAutoencoderKL:
    def __init__(self, expected_mode: torch.Tensor, expected_sample: torch.Tensor) -> None:
        self.expected_mode = expected_mode
        self.expected_sample = expected_sample
        self.to_device: torch.device | None = None
        self.eval_called = False
        self.requires_grad_arg: bool | None = None
        self.encode_input: torch.Tensor | None = None
        self.decode_input: torch.Tensor | None = None
        self.encode_grad_enabled: bool | None = None
        self.decode_grad_enabled: bool | None = None

    def to(self, device: torch.device) -> _FakeAutoencoderKL:
        self.to_device = device
        return self

    def eval(self) -> _FakeAutoencoderKL:
        self.eval_called = True
        return self

    def requires_grad_(self, requires_grad: bool) -> _FakeAutoencoderKL:
        self.requires_grad_arg = requires_grad
        return self

    def encode(self, frames: torch.Tensor) -> SimpleNamespace:
        self.encode_input = frames
        self.encode_grad_enabled = torch.is_grad_enabled()
        return SimpleNamespace(latent_dist=_FakeLatentDist(self.expected_mode))

    def decode(self, latents: torch.Tensor) -> SimpleNamespace:
        self.decode_input = latents
        self.decode_grad_enabled = torch.is_grad_enabled()
        return SimpleNamespace(sample=self.expected_sample)


def test_sdvae_scaling_and_shapes(monkeypatch: pytest.MonkeyPatch) -> None:
    batch_t, height, width = 2, 128, 128
    fixed_mode = torch.full((batch_t, 4, height // 8, width // 8), 2.5, dtype=torch.float32)
    fixed_sample = torch.full((batch_t, 3, height, width), -0.25, dtype=torch.float32)
    fake_vae = _FakeAutoencoderKL(fixed_mode, fixed_sample)
    captured_calls: list[tuple[str, object]] = []

    def _fake_from_pretrained(model_id: str, **kwargs: object) -> _FakeAutoencoderKL:
        captured_calls.append((model_id, kwargs.get("torch_dtype")))
        return fake_vae

    monkeypatch.setattr("models.vae.sdvae.AutoencoderKL.from_pretrained", _fake_from_pretrained)

    wrapper = SDVAE(device="cpu", dtype=torch.float32)
    assert wrapper.model_id == DEFAULT_MODEL_ID
    assert wrapper.latent_scale == pytest.approx(SD_VAE_LATENT_SCALE)
    assert captured_calls == [(DEFAULT_MODEL_ID, torch.float32)]
    assert fake_vae.eval_called is True
    assert fake_vae.requires_grad_arg is False
    assert fake_vae.to_device == torch.device("cpu")

    frames = torch.linspace(-1.0, 1.0, batch_t * 3 * height * width, dtype=torch.float32).reshape(
        batch_t, 3, height, width
    )
    latents = wrapper.encode(frames)
    assert fake_vae.encode_grad_enabled is False
    assert fake_vae.encode_input is not None
    assert fake_vae.encode_input.shape == (2, 3, 128, 128)
    assert latents.shape == (2, 4, 16, 16)
    assert latents.dtype == torch.float32
    assert torch.allclose(latents, fixed_mode * SD_VAE_LATENT_SCALE)

    decoded = wrapper.decode(latents)
    assert fake_vae.decode_grad_enabled is False
    assert fake_vae.decode_input is not None
    assert torch.allclose(fake_vae.decode_input, fixed_mode)
    assert decoded.shape == (2, 3, 128, 128)
    assert torch.allclose(decoded, fixed_sample)


def test_sdvae_rejects_invalid_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_vae = _FakeAutoencoderKL(
        torch.zeros((1, 4, 16, 16), dtype=torch.float32),
        torch.zeros((1, 3, 128, 128), dtype=torch.float32),
    )
    monkeypatch.setattr(
        "models.vae.sdvae.AutoencoderKL.from_pretrained",
        lambda *_args, **_kwargs: fake_vae,
    )

    wrapper = SDVAE(device="cpu")

    with pytest.raises(ValueError, match="\\[T>0, 3, H, W\\]"):
        wrapper.encode(torch.zeros((1, 4, 128, 128), dtype=torch.float32))

    with pytest.raises(ValueError, match="multiples of 8"):
        wrapper.encode(torch.zeros((1, 3, 130, 128), dtype=torch.float32))

    bad_frames = torch.zeros((1, 3, 128, 128), dtype=torch.float32)
    bad_frames[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="NaN or Inf"):
        wrapper.encode(bad_frames)

    with pytest.raises(ValueError, match="\\[T>0, 4, H, W\\]"):
        wrapper.decode(torch.zeros((1, 3, 16, 16), dtype=torch.float32))

    bad_latents = torch.zeros((1, 4, 16, 16), dtype=torch.float32)
    bad_latents[0, 0, 0, 0] = float("inf")
    with pytest.raises(ValueError, match="NaN or Inf"):
        wrapper.decode(bad_latents)


@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("WORLDFORGE_TEST_MODELS") != "1",
    reason="Set WORLDFORGE_TEST_MODELS=1 to download and run real SD VAE weights",
)
def test_sdvae_real_weights_roundtrip() -> None:
    wrapper = SDVAE(device="cpu", dtype=torch.float32)
    frames = torch.zeros((1, 3, 128, 128), dtype=torch.float32)
    latents = wrapper.encode(frames)
    assert latents.shape == (1, 4, 16, 16)
    assert torch.isfinite(latents).all()

    decoded = wrapper.decode(latents)
    assert decoded.shape == (1, 3, 128, 128)
    assert torch.isfinite(decoded).all()
