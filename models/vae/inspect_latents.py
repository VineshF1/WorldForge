"""Inspect a Week 1 `.npz` latent file and flag NaNs, Infs, or collapsed channels."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_NEAR_ZERO_VAR_THRESHOLD = 1e-6


def _scalar_text(archive: Any, key: str, default: str = "N/A") -> str:
    if key not in archive.files:
        return default
    arr = archive[key]
    if arr.ndim == 0:
        return str(arr.item())
    return str(arr)


def compute_latent_stats(
    path: str | Path,
    *,
    near_zero_var_threshold: float = DEFAULT_NEAR_ZERO_VAR_THRESHOLD,
) -> dict[str, Any]:
    """Load an `.npz` file and compute global and per-channel latent statistics."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Latent file not found: {target}")

    file_size_bytes = target.stat().st_size

    with np.load(target, allow_pickle=False) as archive:
        if "latents" not in archive.files:
            raise ValueError(f"Latent file {target} is missing 'latents' key")

        latents = archive["latents"]
        if latents.ndim != 4:
            raise ValueError(f"Expected 4D latents [T, C, H, W], got shape {latents.shape}")

        latent_scale = _scalar_text(archive, "latent_scale")
        vae_model = _scalar_text(archive, "vae_model")
        source_episode = _scalar_text(archive, "source_episode")

    num_channels = latents.shape[1]
    channels: list[dict[str, Any]] = []
    total_nans = 0
    total_infs = 0
    near_zero_var_channels: list[int] = []

    for ch_idx in range(num_channels):
        slice_ch = latents[:, ch_idx, :, :]
        nan_count = int(np.isnan(slice_ch).sum())
        inf_count = int(np.isinf(slice_ch).sum())
        total_nans += nan_count
        total_infs += inf_count

        finite_vals = slice_ch[np.isfinite(slice_ch)].astype(np.float64, copy=False)
        if finite_vals.size > 0:
            mean = float(finite_vals.mean())
            std = float(finite_vals.std())
            var = float(finite_vals.var())
            vmin = float(finite_vals.min())
            vmax = float(finite_vals.max())
        else:
            mean = std = var = vmin = vmax = float("nan")

        low_var = (not np.isfinite(var)) or (var < near_zero_var_threshold)
        if low_var:
            near_zero_var_channels.append(ch_idx)

        channels.append(
            {
                "channel": ch_idx,
                "mean": mean,
                "std": std,
                "var": var,
                "min": vmin,
                "max": vmax,
                "nan_count": nan_count,
                "inf_count": inf_count,
                "near_zero_var": low_var,
            }
        )

    return {
        "path": str(target),
        "file_size_bytes": file_size_bytes,
        "shape": tuple(latents.shape),
        "dtype": str(latents.dtype),
        "latent_scale": latent_scale,
        "vae_model": vae_model,
        "source_episode": source_episode,
        "near_zero_var_threshold": near_zero_var_threshold,
        "total_nans": total_nans,
        "total_infs": total_infs,
        "near_zero_var_channels": near_zero_var_channels,
        "channels": channels,
    }


def format_latent_stats(stats: dict[str, Any]) -> str:
    """Format computed latent statistics and anomaly flags into a human-readable report."""
    size_bytes = int(stats["file_size_bytes"])
    size_kb = size_bytes / 1024.0
    lines = [
        f"Path: {stats['path']}",
        f"File size: {size_bytes} bytes ({size_kb:.2f} KB)",
        f"Shape: {stats['shape']}",
        f"Dtype: {stats['dtype']}",
        f"latent_scale: {stats['latent_scale']}",
        f"vae_model: {stats['vae_model']}",
        f"source_episode: {stats['source_episode']}",
        "Per-channel stats:",
    ]

    for ch in stats["channels"]:
        flags = []
        if ch["nan_count"] > 0:
            flags.append(f"NaN={ch['nan_count']}")
        if ch["inf_count"] > 0:
            flags.append(f"Inf={ch['inf_count']}")
        if ch["near_zero_var"]:
            flags.append("NEAR_ZERO_VAR")
        flag_suffix = f" [FLAG: {', '.join(flags)}]" if flags else ""
        lines.append(
            f"  ch{ch['channel']}: mean={ch['mean']:.6f}, std={ch['std']:.6f}, "
            f"min={ch['min']:.6f}, max={ch['max']:.6f}{flag_suffix}"
        )

    anomalies = []
    if stats["total_nans"] > 0:
        anomalies.append(f"NaNs detected ({stats['total_nans']})")
    if stats["total_infs"] > 0:
        anomalies.append(f"Infs detected ({stats['total_infs']})")
    if stats["near_zero_var_channels"]:
        anomalies.append(
            f"near-zero variance (<{stats['near_zero_var_threshold']:.1e}) "
            f"in channels {stats['near_zero_var_channels']}"
        )

    if anomalies:
        lines.append(f"Flags: WARNING - {'; '.join(anomalies)}")
    else:
        lines.append("Flags: OK (no NaN/Inf or near-zero variance channels)")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect a WorldForge .npz latent file.")
    parser.add_argument("--path", type=Path, required=True, help="Path to latent .npz file.")
    parser.add_argument(
        "--var-threshold",
        type=float,
        default=DEFAULT_NEAR_ZERO_VAR_THRESHOLD,
        help="Variance threshold below which a channel is flagged.",
    )
    args = parser.parse_args(argv)

    stats = compute_latent_stats(args.path, near_zero_var_threshold=args.var_threshold)
    print(format_latent_stats(stats))
    return 0


if __name__ == "__main__":
    sys.exit(main())
