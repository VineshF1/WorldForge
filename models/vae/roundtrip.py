"""Single-frame SD VAE round-trip evaluation with PSNR, SSIM, and timings."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from models.vae.metrics import psnr, ssim
from models.vae.sdvae import DEFAULT_MODEL_ID, SDVAE

DEFAULT_OUTPUT_PATH = Path("models/vae/outputs/roundtrip.png")
TARGET_SIZE = (128, 128)


def _make_rgb_gradient(height: int = 128, width: int = 128) -> np.ndarray:
    x = np.linspace(0.0, 255.0, width, dtype=np.float32)
    y = np.linspace(0.0, 255.0, height, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    bb = 255.0 - 0.5 * (xx + yy)
    return np.stack([xx, yy, bb], axis=-1).clip(0.0, 255.0).astype(np.uint8)


def load_frame_float(frame_path: Path | None) -> tuple[np.ndarray, str]:
    """Load and resize a frame to 128x128 float32 in [-1, 1], or fall back to a gradient."""
    if frame_path is None:
        rgb_u8 = _make_rgb_gradient(*TARGET_SIZE)
        source_desc = "synthetic 128x128 RGB gradient (--frame omitted)"
    elif not frame_path.is_file():
        rgb_u8 = _make_rgb_gradient(*TARGET_SIZE)
        source_desc = f"synthetic 128x128 RGB gradient (--frame missing: {frame_path})"
    else:
        with Image.open(frame_path) as img:
            rgb_img = img.convert("RGB")
            if rgb_img.size != TARGET_SIZE:
                rgb_img = rgb_img.resize(TARGET_SIZE, Image.Resampling.BILINEAR)
            rgb_u8 = np.asarray(rgb_img, dtype=np.uint8)
        source_desc = str(frame_path)

    float_hwc = (rgb_u8.astype(np.float32) / 127.5) - 1.0
    return float_hwc, source_desc


def _float_hwc_to_uint8(arr: np.ndarray) -> np.ndarray:
    return ((np.clip(arr, -1.0, 1.0) + 1.0) * 127.5).round().clip(0, 255).astype(np.uint8)


def run_roundtrip(
    frame_path: Path | None,
    out_path: Path,
    model_id: str = DEFAULT_MODEL_ID,
    device: str = "auto",
) -> dict[str, object]:
    orig_hwc, source_desc = load_frame_float(frame_path)
    frames = torch.from_numpy(np.transpose(orig_hwc, (2, 0, 1))).unsqueeze(0)

    vae = SDVAE(model_id=model_id, device=device)

    t0 = time.perf_counter()
    latents = vae.encode(frames)
    encode_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    decoded = vae.decode(latents)
    decode_s = time.perf_counter() - t1

    if not torch.isfinite(latents).all() or not torch.isfinite(decoded).all():
        raise RuntimeError("NaN or Inf encountered during VAE round-trip")

    recon_hwc = decoded[0].detach().cpu().clamp(-1.0, 1.0).permute(1, 2, 0).numpy().astype(np.float32)

    psnr_val = psnr(orig_hwc, recon_hwc)
    ssim_val = ssim(orig_hwc, recon_hwc)

    orig_u8 = _float_hwc_to_uint8(orig_hwc)
    recon_u8 = _float_hwc_to_uint8(recon_hwc)
    diff_u8 = (np.abs(orig_hwc - recon_hwc) * 127.5).round().clip(0, 255).astype(np.uint8)
    triptych = np.concatenate([orig_u8, recon_u8, diff_u8], axis=1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(triptych).save(out_path)

    return {
        "source": source_desc,
        "model_id": vae.model_id,
        "device": str(vae.device),
        "latent_shape": tuple(latents.shape),
        "encode_ms": encode_s * 1000.0,
        "decode_ms": decode_s * 1000.0,
        "psnr": psnr_val,
        "ssim": ssim_val,
        "out_path": out_path,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run single-frame SD VAE round-trip metrics.")
    parser.add_argument(
        "--frame",
        type=Path,
        default=None,
        help="Path to input PNG/image frame (falls back to synthetic 128x128 gradient if missing).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output path for original | reconstructed | abs diff PNG.",
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Hugging Face VAE model ID.")
    parser.add_argument("--device", default="auto", help="Torch device (auto, cpu, cuda, mps).")
    args = parser.parse_args(argv)

    result = run_roundtrip(
        frame_path=args.frame,
        out_path=args.out,
        model_id=args.model_id,
        device=args.device,
    )

    print(f"Input source: {result['source']}")
    print(f"Model ID: {result['model_id']} (device: {result['device']})")
    print(f"Latent shape: {result['latent_shape']}")
    print(f"Encode time: {result['encode_ms']:.2f} ms")
    print(f"Decode time: {result['decode_ms']:.2f} ms")
    print(f"PSNR: {result['psnr']:.4f} dB")
    print(f"SSIM: {result['ssim']:.6f}")
    print(f"Saved roundtrip PNG (original | reconstructed | abs diff): {result['out_path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
