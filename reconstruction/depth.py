"""Monocular depth and normals for a scene photo (Week 2 Day 9; Week 3 Day 17).

Depth Anything V2 Small (``depth-anything/Depth-Anything-V2-Small-hf``,
Apache-2.0) stays the fallback/benchmark model. The Week 3 Day 17 GO candidate
is Depth Anything 3 ``depth-anything/DA3METRIC-LARGE`` (Apache-2.0), loaded
through the optional ``depth-anything-3`` package on the RTX 4060 GPU.
Relative model output has unknown absolute scale, so it is min-max normalised
to the contract below; absolute metric scale is discarded.

Raw candidate depth must be finite and use "larger = farther". V2 Small's
Hugging Face pipeline returns relative inverse depth ("larger = closer"), so
``run`` negates its raw map before normalisation; DA3 predictions already use
"larger = farther". Non-finite maps are rejected.

Outputs are written beside the source photo in backend/uploads/<scene_id>/:
  depth.npy    float32 (H, W), min-max normalised to [0, 1]; 1.0 is the
               model's largest predicted depth value for the image
  depth.png    8-bit grayscale preview of depth.npy
  normals.png  8-bit RGB, each channel is normal * 0.5 + 0.5
"""

from __future__ import annotations

import argparse
import contextlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
DA3_MODEL_ID = "depth-anything/DA3METRIC-LARGE"
MODEL_LICENSE = "Apache-2.0"
SOURCE_NAMES = ("source.jpg", "source.png")
DA3_PROCESS_RES_FLOOR = 504
_DA3_RES_MULTIPLE = 14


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


def is_da3_model(model_id: str) -> bool:
    """Load recognition by id prefix; licence approval is a separate gate."""
    return model_id.strip().lower().startswith("depth-anything/da3")


def _da3_device(device: str | int) -> str:
    if isinstance(device, int):
        return "cpu" if device < 0 else f"cuda:{device}"
    normalized = device.strip().lower()
    if normalized in ("", "cpu"):
        return "cpu"
    if normalized == "gpu":
        return "cuda"
    if normalized.startswith("gpu:"):
        return "cuda:" + normalized.split(":", 1)[1]
    return normalized


def round_process_res(target_long_side: int) -> int:
    """Round the requested long side up to DA3's multiple of 14."""
    if isinstance(target_long_side, bool) or not isinstance(target_long_side, int):
        raise TypeError("target_long_side must be an integer")
    if target_long_side < 1:
        raise ValueError(f"target_long_side must be >= 1, got {target_long_side}")
    return ((target_long_side + _DA3_RES_MULTIPLE - 1) // _DA3_RES_MULTIPLE) * (
        _DA3_RES_MULTIPLE
    )


def _process_res_ladder(start: int) -> list[int]:
    """80% step-down ladder from the rounded target down to the 504 floor."""
    floor = min(DA3_PROCESS_RES_FLOOR, start)
    ladder = [start]
    while ladder[-1] > floor:
        next_res = (int(ladder[-1] * 0.8) // _DA3_RES_MULTIPLE) * _DA3_RES_MULTIPLE
        if next_res < floor or next_res >= ladder[-1]:
            next_res = floor
        ladder.append(next_res)
    return ladder


def _is_cuda_oom(exc: BaseException) -> bool:
    try:
        import torch

        oom_type = getattr(torch.cuda, "OutOfMemoryError", None)
        if isinstance(oom_type, type) and isinstance(exc, oom_type):
            return True
    except ImportError:
        pass
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _empty_cuda_cache() -> None:
    try:
        import torch
    except ImportError:
        return
    with contextlib.suppress(Exception):
        torch.cuda.empty_cache()


class _Da3Adapter:
    """Adapt ``DepthAnything3.inference`` to the Hugging Face pipeline shape.

    With an explicit ``process_res`` the value is passed unchanged and never
    silently reduced. With ``target_long_side`` the long side is rounded up to
    a multiple of 14 and, only on a CUDA OOM, stepped down by 20% at a time
    until the 504 floor.
    """

    def __init__(
        self,
        model: object,
        *,
        process_res: int | None = None,
        target_long_side: int | None = None,
        device: str | int = "cpu",
    ) -> None:
        if process_res is not None and target_long_side is not None:
            raise ValueError("pass either process_res or target_long_side, not both")
        if process_res is not None:
            if isinstance(process_res, bool) or not isinstance(process_res, int):
                raise TypeError("process_res must be an integer")
            if process_res < 1:
                raise ValueError(f"process_res must be >= 1, got {process_res}")
            self._ladder = [process_res]
        elif target_long_side is not None:
            self._ladder = _process_res_ladder(round_process_res(target_long_side))
        else:
            self._ladder = [None]
        self._model = model
        self._rung = 0
        self.device = _da3_device(device)
        self.target_long_side = target_long_side
        self.process_res: int | None = self._ladder[0]

    def _can_step_down(self) -> bool:
        return (
            self.target_long_side is not None
            and self.device.startswith("cuda")
            and self._rung + 1 < len(self._ladder)
        )

    def __call__(self, image: Image.Image) -> dict[str, object]:
        while True:
            kwargs: dict[str, object] = {}
            if self.process_res is not None:
                kwargs["process_res"] = self.process_res
            try:
                prediction = self._model.inference([image], **kwargs)  # type: ignore[attr-defined]
            except Exception as exc:
                if self._can_step_down() and _is_cuda_oom(exc):
                    self._rung += 1
                    self.process_res = self._ladder[self._rung]
                    _empty_cuda_cache()
                    continue
                raise
            depth = getattr(prediction, "depth", None)
            if depth is None:
                raise RuntimeError("Depth Anything 3 prediction has no depth map")
            return {"predicted_depth": depth}


def load_da3_model(
    model_id: str = DA3_MODEL_ID,
    device: str | int = "cpu",
    *,
    process_res: int | None = None,
    target_long_side: int | None = None,
) -> _Da3Adapter:
    """Load a DA3 model via the optional package; never trust remote code."""
    try:
        from depth_anything_3.api import DepthAnything3
    except ImportError as exc:
        raise RuntimeError(
            f"{model_id} requires the optional 'depth-anything-3' package "
            f"(pinned in requirements/reconstruction.txt): {exc}"
        ) from exc
    model = DepthAnything3.from_pretrained(model_id)
    resolved_device = _da3_device(device)
    model = model.to(device=resolved_device)
    return _Da3Adapter(
        model,
        process_res=process_res,
        target_long_side=target_long_side,
        device=resolved_device,
    )


def load_model(
    model_id: str = MODEL_ID,
    device: str | int = "cpu",
    *,
    process_res: int | None = None,
    target_long_side: int | None = None,
):
    """Load a DA3 candidate through its optional package, else V2 via HF."""
    if is_da3_model(model_id):
        return load_da3_model(
            model_id,
            device=device,
            process_res=process_res,
            target_long_side=target_long_side,
        )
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


def _v2_small_needs_flip(model_id: str) -> bool:
    """V2 Small's HF pipeline returns inverse depth; other inputs keep order."""
    return model_id.strip().lower() == MODEL_ID.lower()


def run(
    scene_dir: Path,
    model: object | None = None,
    model_id: str = MODEL_ID,
    device: str | int = "cpu",
    *,
    process_res: int | None = None,
    target_long_side: int | None = None,
) -> dict[str, object]:
    scene_dir = Path(scene_dir)
    source = find_source(scene_dir)
    if model is None:
        load_kwargs: dict[str, object] = {}
        if process_res is not None:
            load_kwargs["process_res"] = process_res
        if target_long_side is not None:
            load_kwargs["target_long_side"] = target_long_side
        model = load_model(model_id, device=device, **load_kwargs)

    with Image.open(source) as image:
        rgb = image.convert("RGB")
        started = time.perf_counter()
        raw = depth_to_array(model(rgb))  # type: ignore[operator]
        if _v2_small_needs_flip(model_id):
            raw = -raw
        depth_normalized = normalize_depth(raw)
        normals = normals_from_depth(depth_normalized)
        elapsed_ms = (time.perf_counter() - started) * 1000.0

    depth_npy, depth_png, normals_png = save_outputs(
        depth_normalized, normals, scene_dir
    )
    actual_process_res: int | None = None
    configured_target: int | None = None
    if is_da3_model(model_id):
        actual_process_res = getattr(model, "process_res", None)
        if actual_process_res is None:
            actual_process_res = process_res
        if actual_process_res is None and target_long_side is not None:
            actual_process_res = round_process_res(target_long_side)
        configured_target = getattr(model, "target_long_side", None)
        if configured_target is None:
            configured_target = target_long_side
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
        "depth_process_res": actual_process_res,
        "depth_target_long_side": configured_target,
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
    parser.add_argument(
        "--process-res",
        type=int,
        default=None,
        help="DA3 explicit inference resolution (long side, multiple of 14); "
        "never steps down on OOM.",
    )
    parser.add_argument(
        "--target-long-side",
        type=int,
        default=None,
        help="DA3 target long side, rounded up to a multiple of 14; steps "
        "down by 20% on CUDA OOM to the 504 floor.",
    )
    args = parser.parse_args(argv)
    if args.process_res is not None and args.target_long_side is not None:
        parser.error("--process-res and --target-long-side are mutually exclusive")

    result = run(
        args.scene_dir,
        model_id=args.model_id,
        device=args.device,
        process_res=args.process_res,
        target_long_side=args.target_long_side,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
