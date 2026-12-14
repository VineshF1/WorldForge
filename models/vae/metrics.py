"""Image reconstruction quality metrics (PSNR and SSIM) in [-1, 1] float space."""

from __future__ import annotations

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

FLOAT_DATA_RANGE = 2.0


def _to_float_hwc(image: np.ndarray | torch.Tensor, name: str) -> np.ndarray:
    if isinstance(image, torch.Tensor):
        arr = image.detach().cpu().numpy()
    elif isinstance(image, np.ndarray):
        arr = image
    else:
        raise TypeError(f"{name} must be a numpy.ndarray or torch.Tensor, got {type(image).__name__}")

    if not np.issubdtype(arr.dtype, np.floating):
        raise ValueError(
            f"{name} must use a floating dtype in [-1, 1], got {arr.dtype}"
        )
    if arr.ndim != 3:
        raise ValueError(f"{name} must be 3D [H, W, C], got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must not contain NaN or Inf values")
    return arr


def _validate_pair(a: np.ndarray | torch.Tensor, b: np.ndarray | torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    arr_a = _to_float_hwc(a, "a")
    arr_b = _to_float_hwc(b, "b")
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"Shape mismatch: {arr_a.shape} vs {arr_b.shape}")
    return arr_a, arr_b


def psnr(a: np.ndarray | torch.Tensor, b: np.ndarray | torch.Tensor) -> float:
    """Compute PSNR (dB) between two [-1, 1] float [H, W, C] images (data_range=2.0)."""
    arr_a, arr_b = _validate_pair(a, b)
    if np.array_equal(arr_a, arr_b):
        return float("inf")
    return float(peak_signal_noise_ratio(arr_a, arr_b, data_range=FLOAT_DATA_RANGE))


def ssim(a: np.ndarray | torch.Tensor, b: np.ndarray | torch.Tensor) -> float:
    """Compute SSIM between two [-1, 1] float [H, W, C] images (data_range=2.0)."""
    arr_a, arr_b = _validate_pair(a, b)
    if np.array_equal(arr_a, arr_b):
        return 1.0
    return float(
        structural_similarity(
            arr_a,
            arr_b,
            data_range=FLOAT_DATA_RANGE,
            channel_axis=-1,
        )
    )
