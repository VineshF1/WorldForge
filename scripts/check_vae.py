"""Smoke-check SD VAE encode/decode on a real or synthetic 128x128 RGB frame."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from models.vae.sdvae import SDVAE

ROOT = Path(__file__).resolve().parents[1]
DATASET_FRAME_PATH = ROOT / "dataset" / "raw" / "ep_0001" / "frames" / "000000.png"
OUTPUT_IMAGE_PATH = ROOT / "models" / "vae" / "outputs" / "check_vae.png"


def _make_rgb_gradient(height: int = 128, width: int = 128) -> np.ndarray:
    x = np.linspace(0, 255, width, dtype=np.float32)
    y = np.linspace(0, 255, height, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    bb = 255.0 - 0.5 * (xx + yy)
    rgb = np.stack([xx, yy, bb], axis=-1).clip(0, 255).astype(np.uint8)
    return rgb


def _load_or_generate_frame() -> tuple[np.ndarray, str]:
    if DATASET_FRAME_PATH.is_file():
        with Image.open(DATASET_FRAME_PATH) as img:
            rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
        return rgb, str(DATASET_FRAME_PATH)
    return _make_rgb_gradient(128, 128), "synthetic 128x128 RGB gradient"


def _frame_to_tensor(rgb: np.ndarray) -> torch.Tensor:
    norm = (rgb.astype(np.float32) / 127.5) - 1.0
    chw = np.transpose(norm, (2, 0, 1))
    return torch.from_numpy(chw).unsqueeze(0)


def _tensor_to_uint8(tensor: torch.Tensor) -> np.ndarray:
    img = tensor[0].detach().cpu().clamp(-1.0, 1.0)
    img = ((img + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8)
    return img.permute(1, 2, 0).numpy()


def main() -> int:
    rgb_in, source_desc = _load_or_generate_frame()
    frames = _frame_to_tensor(rgb_in)

    vae = SDVAE()
    print(f"Model ID: {vae.model_id}")
    print(f"Device: {vae.device}")
    print(f"Latent scale: {vae.latent_scale}")
    print(f"Input source: {source_desc}")
    print(f"Input shape: {tuple(frames.shape)}, dtype: {frames.dtype}")

    latents = vae.encode(frames)
    if not torch.isfinite(latents).all():
        raise RuntimeError("NaN or Inf encountered in encoded latents")

    print(
        f"Latent shape: {tuple(latents.shape)}, "
        f"dtype: {latents.dtype}, "
        f"min: {latents.min().item():.6f}, "
        f"max: {latents.max().item():.6f}"
    )

    reconstructed = vae.decode(latents)
    if not torch.isfinite(reconstructed).all():
        raise RuntimeError("NaN or Inf encountered in decoded frames")

    print(f"Decoded shape: {tuple(reconstructed.shape)}, dtype: {reconstructed.dtype}")

    rgb_out = _tensor_to_uint8(reconstructed)
    side_by_side = np.concatenate([rgb_in, rgb_out], axis=1)

    OUTPUT_IMAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(side_by_side).save(OUTPUT_IMAGE_PATH)
    print(f"Saved side-by-side PNG: {OUTPUT_IMAGE_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
