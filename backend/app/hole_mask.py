"""Occlusion hole masks on the renderer pixel grid and Pavan's latent grid.

The renderer paints ``HOLE_BACKGROUND`` wherever no vertex with reliable depth
covers a pixel: disocclusion after a camera move, geometry outside the frustum,
or geometry behind/at the camera. ``models.dit.refine`` uses the same RGB
background and max-pools pixel masks per latent cell (``32x32`` pixels per cell
at ``512x512`` for a ``16x16`` SD VAE latent grid).
"""

from __future__ import annotations

import numpy as np

HOLE_BACKGROUND = (12, 13, 14)
HOLE_LATENT_SIZE = 16


def pixel_hole_mask(image: np.ndarray) -> np.ndarray:
    """Return a boolean ``[H, W]`` mask of pixels with no rendered geometry."""
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be an [H, W, 3] numpy array")
    background = np.asarray(HOLE_BACKGROUND, dtype=image.dtype)
    return np.all(image == background, axis=-1)


def latent_hole_mask(
    pixel_mask: np.ndarray,
    latent_size: int = HOLE_LATENT_SIZE,
) -> np.ndarray:
    """Max-pool a boolean ``[H, W]`` pixel mask onto a ``[L, L]`` latent mask.

    Any hole pixel marks its latent cell as a hole, matching
    ``models.dit.refine.downsample_hole_mask``.
    """
    if not isinstance(pixel_mask, np.ndarray):
        raise TypeError(f"pixel_mask must be a numpy array, got {type(pixel_mask).__name__}")
    if pixel_mask.dtype != np.dtype(bool):
        raise TypeError(f"pixel_mask must have dtype bool, got {pixel_mask.dtype}")
    if pixel_mask.ndim != 2:
        raise ValueError(f"pixel_mask must be 2D, got shape {tuple(pixel_mask.shape)}")
    if isinstance(latent_size, bool) or not isinstance(latent_size, int) or latent_size < 1:
        raise ValueError(f"latent_size must be a positive integer, got {latent_size!r}")
    height, width = pixel_mask.shape
    if height < latent_size or width < latent_size:
        raise ValueError(
            f"pixel_mask shape {(height, width)} cannot be smaller than "
            f"latent_size {latent_size}"
        )
    if height != width or height % latent_size != 0:
        raise ValueError(
            f"pixel_mask shape {(height, width)} must be a square integer multiple "
            f"of latent_size {latent_size}"
        )
    scale = height // latent_size
    return pixel_mask.reshape(latent_size, scale, latent_size, scale).any(axis=(1, 3))


def hole_bbox(pixel_mask: np.ndarray) -> list[int] | None:
    """Return ``[x0, y0, x1, y1]`` bounds of the True pixels, or ``None`` if empty."""
    if not isinstance(pixel_mask, np.ndarray) or pixel_mask.ndim != 2:
        raise ValueError("pixel_mask must be a 2D numpy array")
    ys, xs = np.nonzero(pixel_mask)
    if xs.size == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
