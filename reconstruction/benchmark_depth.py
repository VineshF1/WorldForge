"""Benchmark candidate depth models on one uploaded scene photo (optional).

Compares the current small CPU model against other Depth Anything V2 variants
or Depth Anything 3 candidates on the same photo: weight load time, per-run
inference time, peak CUDA memory, and raw output range. Preview PNGs go to
<scene_dir>/bench/ (gitignored under backend/uploads/); depth.npy, depth.png
and normals.png are never touched.

Depth Anything 3 ids (for example depth-anything/DA3-SMALL,
depth-anything/DA3MONO-LARGE, depth-anything/DA3METRIC-LARGE) load through the
optional ``depth-anything-3`` package, imported lazily here and not added to
requirements. No ``trust_remote_code`` is used; a missing package or failed
model records an error entry and the rest of the run continues.

Run on the WSL CUDA host (Bhargav's RTX 4060) from the repo root:
  python -m reconstruction.benchmark_depth --scene-dir backend/uploads/sample \
    --device cuda --models depth-anything/Depth-Anything-V2-Small-hf \
      depth-anything/DA3-SMALL depth-anything/DA3MONO-LARGE \
      depth-anything/DA3METRIC-LARGE
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from PIL import Image

from .depth import MODEL_ID, depth_to_array, find_source, load_model, normalize_depth

DEFAULT_MODELS = (
    MODEL_ID,
    "depth-anything/Depth-Anything-V2-Base-hf",
    "depth-anything/Depth-Anything-V2-Large-hf",
    "depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf",
)

# Apache-2.0 DA3 candidates checked 2026-12-24 (ids are case-insensitive on
# Hugging Face; these are the canonical spellings). Licence clearance is a
# separate gate: DA3-LARGE, DA3-GIANT and nested giant weights are CC BY-NC.
DA3_CANDIDATE_MODELS = (
    "depth-anything/DA3-SMALL",
    "depth-anything/DA3-BASE",
    "depth-anything/DA3MONO-LARGE",
    "depth-anything/DA3METRIC-LARGE",
)


def short_name(model_id: str) -> str:
    return model_id.rsplit("/", 1)[-1].lower().removesuffix("-hf")


def _torch():
    try:
        import torch
    except ImportError:
        return None
    return torch


def _cuda_active(torch) -> bool:
    return torch is not None and bool(torch.cuda.is_available())


def _cuda_target(torch, device: str):
    """Return the selected ``torch.device``, or ``None`` for a CPU run."""
    if torch is None or not torch.cuda.is_available():
        return None
    normalized = device.strip().lower()
    if normalized != "cuda" and not normalized.startswith("cuda:"):
        return None
    try:
        return torch.device(normalized)
    except (RuntimeError, ValueError):
        return None


def is_da3_model(model_id: str) -> bool:
    """Load recognition by id prefix; licence approval is a separate gate."""
    return model_id.strip().lower().startswith("depth-anything/da3")


def _da3_device(device: str) -> str:
    normalized = device.strip().lower()
    if normalized in ("", "cpu"):
        return "cpu"
    if normalized == "gpu":
        return "cuda"
    if normalized.startswith("gpu:"):
        return "cuda:" + normalized.split(":", 1)[1]
    return normalized


class _Da3Adapter:
    """Adapt DepthAnything3.inference(...) to the depth pipeline call shape."""

    def __init__(self, model: object) -> None:
        self._model = model

    def __call__(self, image: Image.Image) -> dict[str, object]:
        prediction = self._model.inference([image])  # type: ignore[attr-defined]
        depth = getattr(prediction, "depth", None)
        if depth is None:
            raise RuntimeError("Depth Anything 3 prediction has no depth map")
        return {"predicted_depth": depth}


def load_da3_model(model_id: str, device: str = "cpu") -> _Da3Adapter:
    """Load a DA3 candidate via the optional package; never trust remote code."""
    try:
        from depth_anything_3.api import DepthAnything3
    except ImportError as exc:
        raise RuntimeError(
            f"{model_id} requires the optional 'depth-anything-3' package "
            f"(not in requirements; install only after approval): {exc}"
        ) from exc
    model = DepthAnything3.from_pretrained(model_id)
    model = model.to(device=_da3_device(device))
    return _Da3Adapter(model)


def load_depth_model(model_id: str, device: str = "cpu") -> object:
    if is_da3_model(model_id):
        return load_da3_model(model_id, device)
    return load_model(model_id, device=device)


def benchmark(
    scene_dir: Path,
    models: Sequence[str] = DEFAULT_MODELS,
    device: str = "cuda",
    runs: int = 3,
    warmup: int = 1,
    loader: Callable[..., object] | None = None,
) -> dict[str, object]:
    scene_dir = Path(scene_dir)
    source = find_source(scene_dir)
    out_dir = scene_dir / "bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    if loader is None:
        loader = load_depth_model
    torch = _torch()
    cuda = _cuda_active(torch)
    cuda_target = _cuda_target(torch, device)
    use_cuda = cuda_target is not None
    runs = max(1, runs)
    warmup = max(0, warmup)

    with Image.open(source) as image:
        rgb = image.convert("RGB")

    results: list[dict[str, object]] = []
    for model_id in models:
        model = None
        try:
            if use_cuda:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(cuda_target)
            started = time.perf_counter()
            model = loader(model_id, device=device)
            load_ms = (time.perf_counter() - started) * 1000.0

            for _ in range(warmup):
                model(rgb)  # type: ignore[operator]

            timings: list[float] = []
            raw = None
            for _ in range(runs):
                if use_cuda:
                    torch.cuda.synchronize(cuda_target)
                started = time.perf_counter()
                raw = depth_to_array(model(rgb))  # type: ignore[operator]
                if use_cuda:
                    torch.cuda.synchronize(cuda_target)
                timings.append((time.perf_counter() - started) * 1000.0)

            preview = out_dir / f"{short_name(model_id)}.png"
            normalized = normalize_depth(raw)  # type: ignore[arg-type]
            Image.fromarray(
                (normalized * 255).round().clip(0, 255).astype("uint8")
            ).save(preview)

            peak_allocated_mb = None
            peak_reserved_mb = None
            if use_cuda:
                peak_allocated_mb = round(
                    torch.cuda.max_memory_allocated(cuda_target) / 1024**2, 1
                )
                peak_reserved_mb = round(
                    torch.cuda.max_memory_reserved(cuda_target) / 1024**2, 1
                )

            results.append(
                {
                    "model_id": model_id,
                    "device": device,
                    "load_ms": round(load_ms, 1),
                    "runs_ms": [round(value, 1) for value in timings],
                    "median_ms": round(statistics.median(timings), 1),
                    "mean_ms": round(statistics.mean(timings), 2),
                    "peak_allocated_mb": peak_allocated_mb,
                    "peak_reserved_mb": peak_reserved_mb,
                    "depth_shape": list(raw.shape),  # type: ignore[union-attr]
                    "raw_min": float(raw.min()),  # type: ignore[union-attr]
                    "raw_max": float(raw.max()),  # type: ignore[union-attr]
                    "raw_mean": float(raw.mean()),  # type: ignore[union-attr]
                    "preview": str(preview),
                }
            )
        except Exception as exc:  # noqa: BLE001 — one bad/OOM model must not abort the run
            results.append(
                {
                    "model_id": model_id,
                    "device": device,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
        finally:
            model = None
            if use_cuda:
                torch.cuda.empty_cache()

    return {
        "scene_id": scene_dir.name,
        "source": str(source),
        "device": device,
        "cuda_available": cuda,
        "torch_version": getattr(torch, "__version__", None),
        "warmup": warmup,
        "runs": runs,
        "models": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark depth models on one uploaded scene photo."
    )
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        help=(
            "Hugging Face model ids to benchmark; Depth Anything 3 ids load "
            "through the optional depth-anything-3 package."
        ),
    )
    parser.add_argument("--device", default="cuda", help="'cpu', 'cuda', or 'cuda:N'")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args(argv)

    result = benchmark(
        args.scene_dir,
        models=args.models,
        device=args.device,
        runs=args.runs,
        warmup=args.warmup,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
