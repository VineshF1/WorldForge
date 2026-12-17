"""Experimental 3D causal VAE wrapper (CogVideoX-2b VAE) behind the SDVAE interface.

Note:
    Week 1 `.npz` files under `dataset/processed/latents/` are strictly SD-VAE-only
    (`[T, 4, H/8, W/8]`). Experimental 3D causal VAE outputs must stay under
    `models/vae/outputs/` unless the team contract is revised.
"""

from __future__ import annotations

import torch
from diffusers import AutoencoderKLCogVideoX

DEFAULT_COGVIDEO_MODEL_ID = "THUDM/CogVideoX-2b"
DEFAULT_COGVIDEO_SUBFOLDER = "vae"
DEFAULT_FALLBACK_SCALING_FACTOR = 1.0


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


class CogVideoVAE:
    """Wrapper around `AutoencoderKLCogVideoX` matching the `SDVAE` `[T, C, H, W]` API.

    Reads `scaling_factor` from `vae.config.scaling_factor` when present, and falls back
    to `1.0` otherwise. When running on CPU (`device.type == "cpu"`), dtype is forced
    to `torch.float32`.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_COGVIDEO_MODEL_ID,
        subfolder: str = DEFAULT_COGVIDEO_SUBFOLDER,
        device: str | torch.device = "auto",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string")
        if not isinstance(subfolder, str) or not subfolder.strip():
            raise ValueError("subfolder must be a non-empty string")

        self.model_id: str = model_id
        self.subfolder: str = subfolder
        self.device: torch.device = _resolve_device(device)
        self.dtype: torch.dtype = torch.float32 if self.device.type == "cpu" else dtype

        vae = AutoencoderKLCogVideoX.from_pretrained(
            model_id,
            subfolder=subfolder,
            torch_dtype=self.dtype,
        )
        vae = vae.to(self.device)
        vae.eval()
        if hasattr(vae, "requires_grad_"):
            vae.requires_grad_(False)
        self.vae = vae

        config = getattr(vae, "config", None)
        scaling_factor = getattr(config, "scaling_factor", None)
        if scaling_factor is None:
            self.latent_scale: float = DEFAULT_FALLBACK_SCALING_FACTOR
            self.scaling_factor_source: str = "fallback_1.0"
        else:
            self.latent_scale = float(scaling_factor)
            self.scaling_factor_source = "vae.config.scaling_factor"

    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        """Encode `[T, 3, H, W]` frames in `[-1, 1]` to `[T_lat, C_lat, h, w]`."""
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

        # [T, 3, H, W] -> [1, 3, T, H, W]
        video_5d = frames.to(device=self.device, dtype=self.dtype).unsqueeze(0).permute(0, 2, 1, 3, 4)
        with torch.no_grad():
            latents_5d = self.vae.encode(video_5d).latent_dist.mode() * self.latent_scale

        # [1, C_lat, T_lat, h, w] -> [T_lat, C_lat, h, w]
        latents = latents_5d.squeeze(0).permute(1, 0, 2, 3)
        if not torch.isfinite(latents).all():
            raise ValueError("Encoded 3D latents contain NaN or Inf values")
        return latents

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode `[T_lat, C_lat, h, w]` latents back to `[T_out, 3, H, W]`."""
        if not isinstance(latents, torch.Tensor):
            raise TypeError(f"latents must be a torch.Tensor, got {type(latents).__name__}")
        if latents.ndim != 4:
            raise ValueError(
                f"latents must be 4D [T_lat, C_lat, h, w], got shape {tuple(latents.shape)}"
            )
        if (
            latents.shape[0] <= 0
            or latents.shape[1] <= 0
            or latents.shape[2] <= 0
            or latents.shape[3] <= 0
        ):
            raise ValueError(f"latents dimensions must be positive, got {tuple(latents.shape)}")
        if not torch.isfinite(latents).all():
            raise ValueError("latents must not contain NaN or Inf values")

        # [T_lat, C_lat, h, w] -> [1, C_lat, T_lat, h, w]
        z_5d = latents.to(device=self.device, dtype=self.dtype).unsqueeze(0).permute(0, 2, 1, 3, 4)
        with torch.no_grad():
            decoded_5d = self.vae.decode(z_5d / self.latent_scale).sample

        # [1, 3, T_out, H, W] -> [T_out, 3, H, W]
        decoded = decoded_5d.squeeze(0).permute(1, 0, 2, 3)
        if not torch.isfinite(decoded).all():
            raise ValueError("Decoded 3D frames contain NaN or Inf values")
        return decoded
