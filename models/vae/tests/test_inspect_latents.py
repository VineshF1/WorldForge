"""Unit tests for models.vae.inspect_latents and models.vae.benchmark formatters."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from models.vae.benchmark import format_benchmark_report
from models.vae.inspect_latents import compute_latent_stats, format_latent_stats
from models.vae.latent_io import save_latents


def test_format_latent_stats_clean_episode(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    latents = rng.standard_normal((4, 4, 16, 16), dtype=np.float32)
    actions = np.array([7, 0, 1, 3], dtype=np.int64)
    frame_indices = np.arange(4, dtype=np.int64)
    path = tmp_path / "ep_0001.npz"

    save_latents(
        path,
        latents,
        actions,
        frame_indices,
        0.18215,
        "stabilityai/sd-vae-ft-mse",
        "ep_0001",
    )

    stats = compute_latent_stats(path)
    formatted = format_latent_stats(stats)

    assert "Shape: (4, 4, 16, 16)" in formatted
    assert "Dtype: float32" in formatted
    assert "latent_scale: 0.18215" in formatted
    assert "vae_model: stabilityai/sd-vae-ft-mse" in formatted
    assert "File size:" in formatted
    assert "ch0: mean=" in formatted
    assert "ch3: mean=" in formatted
    assert "Flags: OK" in formatted


def test_format_latent_stats_flags_nan_inf_and_low_variance(tmp_path: Path) -> None:
    latents = np.ones((4, 4, 8, 8), dtype=np.float32)
    # Channel 0 has variation, channel 1 is constant (near-zero var),
    # channel 2 has NaN, channel 3 has Inf.
    latents[:, 0, :, :] = np.linspace(-1.0, 1.0, 4 * 8 * 8, dtype=np.float32).reshape(4, 8, 8)
    latents[0, 2, 0, 0] = np.nan
    latents[0, 3, 0, 0] = np.inf

    path = tmp_path / "bad.npz"
    np.savez(
        path,
        latents=latents,
        actions=np.zeros((4,), dtype=np.int64),
        frame_indices=np.arange(4, dtype=np.int64),
        latent_scale=np.float32(0.18215),
        vae_model=np.asarray("stabilityai/sd-vae-ft-mse", dtype=np.str_),
        source_episode=np.asarray("ep_bad", dtype=np.str_),
    )

    stats = compute_latent_stats(path)
    formatted = format_latent_stats(stats)

    assert "NaN=1" in formatted
    assert "Inf=1" in formatted
    assert "NEAR_ZERO_VAR" in formatted
    assert "Flags: WARNING" in formatted


def test_format_benchmark_report_includes_oom_and_numbers() -> None:
    summary = {
        "model_id": "stabilityai/sd-vae-ft-mse",
        "device_type": "cpu",
        "hardware": "TestCPU",
        "resolution": 128,
        "repeats": 3,
        "rows": [
            {
                "T": 1,
                "resolution": 128,
                "status": "ok",
                "encode_mean_ms": 120.5,
                "encode_median_ms": 118.0,
                "decode_mean_ms": 240.25,
                "decode_median_ms": 238.5,
                "memory_label": "RSS (MB)",
                "memory_mb": 512.0,
            },
            {
                "T": 32,
                "resolution": 128,
                "status": "OOM",
                "encode_mean_ms": None,
                "encode_median_ms": None,
                "decode_mean_ms": None,
                "decode_median_ms": None,
                "memory_label": "RSS (MB)",
                "memory_mb": "OOM",
            },
        ],
    }

    report = format_benchmark_report(summary)
    assert "Hardware: TestCPU" in report
    assert "| 1 | 120.50 | 118.00 | 240.25 | 238.50 | 512.00 |" in report
    assert "| 32 | OOM | OOM | OOM | OOM | OOM |" in report
