"""Smoke-check CogVideoX-2b 3D causal VAE on 5 synthetic frames."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from models.vae.cogvideo import CogVideoVAE

DEFAULT_OUTPUT_PATH = Path("models/vae/outputs/check_video_vae.png")


def _make_synthetic_clip(num_frames: int = 5, size: int = 64) -> torch.Tensor:
    if num_frames <= 0 or num_frames > 5 and not torch.cuda.is_available():
        num_frames = min(num_frames, 5)
    frames: list[torch.Tensor] = []
    x = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    y = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    for idx in range(num_frames):
        shift = -0.8 + 0.4 * idx
        zz = np.clip(0.5 * (xx + yy) + shift, -1.0, 1.0).astype(np.float32)
        chw = np.stack([xx, yy, zz], axis=0)
        frames.append(torch.from_numpy(chw))
    return torch.stack(frames, dim=0)


def _tensor_to_uint8(frame_chw: torch.Tensor) -> np.ndarray:
    img = frame_chw.detach().cpu().clamp(-1.0, 1.0)
    img = ((img + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8)
    return img.permute(1, 2, 0).numpy()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smoke-check CogVideoX-2b 3D causal VAE.")
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--size", type=int, default=64, choices=[64, 128])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args(argv)

    num_frames = args.frames if torch.cuda.is_available() else min(args.frames, 5)
    clip = _make_synthetic_clip(num_frames=num_frames, size=args.size)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    vae = CogVideoVAE(device="auto", dtype=torch.float32)
    load_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    latents = vae.encode(clip)
    encode_s = time.perf_counter() - t1

    if not torch.isfinite(latents).all():
        raise RuntimeError("NaN or Inf encountered in 3D VAE latents")

    t2 = time.perf_counter()
    decoded = vae.decode(latents)
    decode_s = time.perf_counter() - t2

    if not torch.isfinite(decoded).all():
        raise RuntimeError("NaN or Inf encountered in 3D VAE decoded frames")

    total_s = time.perf_counter() - t0
    print(f"Model ID: {vae.model_id} (subfolder={vae.subfolder})")
    print(f"Device: {vae.device}, dtype: {vae.dtype}")
    print(f"Scaling factor: {vae.latent_scale} ({vae.scaling_factor_source})")
    print(f"Input shape: {tuple(clip.shape)}, dtype: {clip.dtype}")
    print(
        f"Latent shape: {tuple(latents.shape)}, dtype: {latents.dtype}, "
        f"min: {latents.min().item():.6f}, max: {latents.max().item():.6f}"
    )
    print(f"Decoded shape: {tuple(decoded.shape)}, dtype: {decoded.dtype}")
    print(f"Elapsed: load={load_s:.2f}s, encode={encode_s:.2f}s, decode={decode_s:.2f}s, total={total_s:.2f}s")

    if vae.device.type == "cuda":
        peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
        print(f"Peak VRAM: {peak_mb:.2f} MB")
    else:
        print("Peak VRAM: N/A (CPU)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(_tensor_to_uint8(decoded[0])).save(args.out)
    print(f"Saved reconstructed frame: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
