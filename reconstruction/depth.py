"""Monocular depth and normals for a scene photo (Week 2 Day 9).

Model: depth-anything/Depth-Anything-V2-Small-hf (Apache-2.0, CPU inference).
Depth is relative, not metric, and normals are derived from the depth gradient
in pixel space, so they are an estimate rather than measured surface normals.

Raw candidate depth must be finite and use "larger = farther". Any positive
relative or metric range is min-max normalised to the relative contract below;
absolute metric scale is discarded (candidates returning inverse/disparity or
non-finite maps are incompatible without explicit preprocessing).

Outputs are written beside the source photo in backend/uploads/<scene_id>/:
  depth.npy    float32 (H, W), min-max normalised to [0, 1]; 1.0 is the
               model's largest predicted depth value for the image
  depth.png    8-bit grayscale preview of depth.npy
  normals.png  8-bit RGB, each channel is normal * 0.5 + 0.5
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
MODEL_LICENSE = "Apache-2.0"
SOURCE_NAMES = ("source.jpg", "source.png")


def _require_finite(name: str, array: np.ndarray) -> None:
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")


def find_source(scene_dir: Path) -> Path:
    for name in SOURCE_NAMES:
        candidate = scene_dir / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"no source.jpg or source.png in {scene_dir}")


def pipeline_device(device: str | int) -> int:
    """Map 'cpu'/'cuda'/'cuda:N' (or an int) to a transformers pipeline device."""
    if isinstance(device, int):
        return device
    normalized = device.strip().lower()
    if normalized == "cpu":
        return -1
    if normalized in ("cuda", "gpu"):
        return 0
    if normalized.startswith(("cuda:", "gpu:")):
        index = normalized.split(":", 1)[1]
        if index.isdigit():
            return int(index)
    raise ValueError(f"unsupported device {device!r}; use 'cpu', 'cuda', or 'cuda:N'")


def load_model(model_id: str = MODEL_ID, device: str | int = "cpu"):
    from transformers import pipeline

    return pipeline("depth-estimation", model=model_id, device=pipeline_device(device))


def depth_to_array(output: object) -> np.ndarray:
    """Accept the HF pipeline dict, a torch tensor, a PIL image, or an array."""
    if isinstance(output, dict):
        value = output.get("predicted_depth")
        if value is None:
            value = output.get("depth")
    else:
        value = output
    if value is None:
        raise ValueError("model output has no depth map")

    if isinstance(value, Image.Image):
        array = np.asarray(value.convert("L"), dtype=np.float32)
    elif hasattr(value, "detach"):
        array = value.detach().cpu().float().numpy()  # type: ignore[union-attr]
    else:
        array = np.asarray(value)

    array = np.squeeze(np.asarray(array, dtype=np.float32))
    if array.ndim != 2:
        raise ValueError(f"expected a 2D depth map, got shape {array.shape}")
    _require_finite("depth map", array)
    return array


def normalize_depth(depth: np.ndarray) -> np.ndarray:
    depth = np.asarray(depth, dtype=np.float32)
    _require_finite("depth map", depth)
    low = float(depth.min())
    high = float(depth.max())
    if high - low < 1e-8:
        return np.zeros_like(depth, dtype=np.float32)
    return ((depth - low) / (high - low)).astype(np.float32)


def normals_from_depth(depth_normalized: np.ndarray) -> np.ndarray:
    """Pixel-space normals from a normalized depth field, unit length."""
    depth_normalized = np.asarray(depth_normalized, dtype=np.float32)
    _require_finite("depth map", depth_normalized)
    grad_y, grad_x = np.gradient(depth_normalized)
    ones = np.ones_like(grad_x, dtype=np.float32)
    normals = np.dstack((-grad_x, -grad_y, ones))
    length = np.linalg.norm(normals, axis=2, keepdims=True)
    return (normals / np.maximum(length, 1e-8)).astype(np.float32)


def save_outputs(
    depth_normalized: np.ndarray, normals: np.ndarray, out_dir: Path
) -> tuple[Path, Path, Path]:
    _require_finite("depth map", np.asarray(depth_normalized, dtype=np.float32))
    _require_finite("normals", np.asarray(normals, dtype=np.float32))
    depth_npy = out_dir / "depth.npy"
    depth_png = out_dir / "depth.png"
    normals_png = out_dir / "normals.png"

    np.save(depth_npy, depth_normalized.astype(np.float32))
    Image.fromarray((depth_normalized * 255).round().clip(0, 255).astype("uint8")).save(
        depth_png
    )
    rgb = (normals * 0.5 + 0.5) * 255
    Image.fromarray(rgb.round().clip(0, 255).astype("uint8")).save(normals_png)
    return depth_npy, depth_png, normals_png


def run(
    scene_dir: Path,
    model: object | None = None,
    model_id: str = MODEL_ID,
    device: str | int = "cpu",
) -> dict[str, object]:
    scene_dir = Path(scene_dir)
    source = find_source(scene_dir)
    if model is None:
        model = load_model(model_id, device=device)

    with Image.open(source) as image:
        rgb = image.convert("RGB")
        started = time.perf_counter()
        raw = depth_to_array(model(rgb))  # type: ignore[operator]
        depth_normalized = normalize_depth(raw)
        normals = normals_from_depth(depth_normalized)
        elapsed_ms = (time.perf_counter() - started) * 1000.0

    depth_npy, depth_png, normals_png = save_outputs(
        depth_normalized, normals, scene_dir
    )
    return {
        "scene_id": scene_dir.name,
        "source": str(source),
        "model_id": model_id,
        "model_license": MODEL_LICENSE,
        "depth_shape": list(depth_normalized.shape),
        "depth_raw_min": float(raw.min()),
        "depth_raw_max": float(raw.max()),
        "depth_raw_mean": float(raw.mean()),
        "depth_normalized_min": float(depth_normalized.min()),
        "depth_normalized_max": float(depth_normalized.max()),
        "normals_shape": list(normals.shape),
        "normals_min": float(normals.min()),
        "normals_max": float(normals.max()),
        "elapsed_ms": round(elapsed_ms, 2),
        "depth_npy": str(depth_npy),
        "depth_png": str(depth_png),
        "normals_png": str(normals_png),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Estimate depth and normals beside an uploaded scene photo."
    )
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--device", default="cpu", help="'cpu', 'cuda', or 'cuda:N'")
    args = parser.parse_args(argv)

    result = run(args.scene_dir, model_id=args.model_id, device=args.device)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
