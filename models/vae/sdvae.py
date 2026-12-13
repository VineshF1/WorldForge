"""Pretrained Stable Diffusion 2D VAE wrapper for WorldForge Week 1."""

from __future__ import annotations

import torch
from diffusers import AutoencoderKL

DEFAULT_MODEL_ID = "stabilityai/sd-vae-ft-mse"
SD_VAE_LATENT_SCALE = 0.18215


def _resolve_device(device: str | torch.device) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


class SDVAE:
    """Deterministic wrapper around a pretrained Stable Diffusion AutoencoderKL."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: str | torch.device = "auto",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string")

        self.model_id: str = model_id
        self.latent_scale: float = SD_VAE_LATENT_SCALE
        self.device: torch.device = _resolve_device(device)
        self.dtype: torch.dtype = dtype

        vae = AutoencoderKL.from_pretrained(model_id, torch_dtype=dtype)
        vae = vae.to(self.device)
        vae.eval()
        if hasattr(vae, "requires_grad_"):
            vae.requires_grad_(False)
        self.vae = vae

    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        """Encode RGB frames `[T, 3, H, W]` in `[-1, 1]` into scaled latents `[T, 4, H/8, W/8]`."""
        if not isinstance(frames, torch.Tensor):
            raise TypeError(f"frames must be a torch.Tensor, got {type(frames).__name__}")
        if frames.ndim != 4:
            raise ValueError(f"frames must be 4D [T, 3, H, W], got shape {tuple(frames.shape)}")
        if frames.shape[0] <= 0 or frames.shape[1] != 3:
            raise ValueError(f"frames must have shape [T>0, 3, H, W], got {tuple(frames.shape)}")
        if (
            frames.shape[2] <= 0
            or frames.shape[3] <= 0
            or frames.shape[2] % 8 != 0
            or frames.shape[3] % 8 != 0
        ):
            raise ValueError(
                f"frames height and width must be positive multiples of 8, got {tuple(frames.shape)}"
            )
        if not torch.isfinite(frames).all():
            raise ValueError("frames must not contain NaN or Inf values")

        x = frames.to(device=self.device, dtype=self.dtype)
        with torch.no_grad():
            latents = self.vae.encode(x).latent_dist.mode() * self.latent_scale

        if not torch.isfinite(latents).all():
            raise ValueError("Encoded latents contain NaN or Inf values")
        return latents

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode scaled latents `[T, 4, H/8, W/8]` back into frames `[T, 3, H, W]` in `[-1, 1]`."""
        if not isinstance(latents, torch.Tensor):
            raise TypeError(f"latents must be a torch.Tensor, got {type(latents).__name__}")
        if latents.ndim != 4:
            raise ValueError(f"latents must be 4D [T, 4, H, W], got shape {tuple(latents.shape)}")
        if latents.shape[0] <= 0 or latents.shape[1] != 4:
            raise ValueError(f"latents must have shape [T>0, 4, H, W], got {tuple(latents.shape)}")
        if latents.shape[2] <= 0 or latents.shape[3] <= 0:
            raise ValueError(
                f"latents spatial dimensions must be positive, got {tuple(latents.shape)}"
            )
        if not torch.isfinite(latents).all():
            raise ValueError("latents must not contain NaN or Inf values")

        z = latents.to(device=self.device, dtype=self.dtype)
        with torch.no_grad():
            decoded = self.vae.decode(z / self.latent_scale).sample

        if not torch.isfinite(decoded).all():
            raise ValueError("Decoded frames contain NaN or Inf values")
        return decoded
