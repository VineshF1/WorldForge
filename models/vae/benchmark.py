"""Benchmark SDVAE encode/decode latency and memory across batch lengths."""

from __future__ import annotations

import argparse
import gc
import platform
import statistics
import sys
import time
from typing import Any

import torch

from models.vae.sdvae import DEFAULT_MODEL_ID, SDVAE


def get_device_string(device: torch.device) -> str:
    if device.type == "cuda":
        return str(torch.cuda.get_device_name(0))
    return platform.processor() or platform.machine() or "CPU"


def _get_rss_mb() -> float | None:
    try:
        import psutil
    except ImportError:
        return None
    return psutil.Process().memory_info().rss / (1024.0**2)


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):
        return True
    cuda_oom = getattr(torch.cuda, "OutOfMemoryError", None)
    if cuda_oom is not None and isinstance(exc, cuda_oom):
        return True
    return "out of memory" in str(exc).lower()


def run_benchmark(
    sizes: list[int],
    resolution: int = 128,
    *,
    repeats: int = 3,
    device: str = "auto",
    model_id: str = DEFAULT_MODEL_ID,
) -> dict[str, Any]:
    """Benchmark SDVAE encode and decode for each frame count in ``sizes``."""
    vae = SDVAE(model_id=model_id, device=device, dtype=torch.float32)
    hardware = get_device_string(vae.device)
    rows: list[dict[str, Any]] = []

    for num_frames in sizes:
        if num_frames < 1:
            raise ValueError(f"Frame count T must be >= 1, got {num_frames}")

        frames = torch.randn(
            (num_frames, 3, resolution, resolution),
            dtype=torch.float32,
        ).clamp(-1.0, 1.0)

        if vae.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        try:
            # Warmup once
            latents = vae.encode(frames)
            _ = vae.decode(latents)
            _sync_if_cuda(vae.device)

            encode_times_ms: list[float] = []
            decode_times_ms: list[float] = []

            for _ in range(repeats):
                _sync_if_cuda(vae.device)
                t0 = time.perf_counter()
                latents = vae.encode(frames)
                _sync_if_cuda(vae.device)
                encode_times_ms.append((time.perf_counter() - t0) * 1000.0)

                _sync_if_cuda(vae.device)
                t1 = time.perf_counter()
                _ = vae.decode(latents)
                _sync_if_cuda(vae.device)
                decode_times_ms.append((time.perf_counter() - t1) * 1000.0)

            if vae.device.type == "cuda":
                mem_metric_label = "Peak VRAM (MB)"
                mem_value: float | str | None = torch.cuda.max_memory_allocated() / (1024.0**2)
            else:
                mem_metric_label = "RSS (MB)"
                mem_value = _get_rss_mb()

            rows.append(
                {
                    "T": num_frames,
                    "resolution": resolution,
                    "status": "ok",
                    "encode_mean_ms": statistics.mean(encode_times_ms),
                    "encode_median_ms": statistics.median(encode_times_ms),
                    "decode_mean_ms": statistics.mean(decode_times_ms),
                    "decode_median_ms": statistics.median(decode_times_ms),
                    "memory_label": mem_metric_label,
                    "memory_mb": mem_value,
                }
            )
        except (MemoryError, RuntimeError) as exc:
            if not _is_oom_error(exc):
                raise
            rows.append(
                {
                    "T": num_frames,
                    "resolution": resolution,
                    "status": "OOM",
                    "encode_mean_ms": None,
                    "encode_median_ms": None,
                    "decode_mean_ms": None,
                    "decode_median_ms": None,
                    "memory_label": "Peak VRAM (MB)" if vae.device.type == "cuda" else "RSS (MB)",
                    "memory_mb": "OOM",
                }
            )
        finally:
            gc.collect()
            if vae.device.type == "cuda":
                torch.cuda.empty_cache()

    return {
        "model_id": vae.model_id,
        "device_type": vae.device.type,
        "hardware": hardware,
        "resolution": resolution,
        "repeats": repeats,
        "rows": rows,
    }


def format_benchmark_report(summary: dict[str, Any]) -> str:
    """Format benchmark results into a Markdown-compatible summary report."""
    rows = summary["rows"]
    mem_col = rows[0]["memory_label"] if rows else "Memory (MB)"
    lines = [
        f"Model: {summary['model_id']}",
        f"Device type: {summary['device_type']}",
        f"Hardware: {summary['hardware']}",
        f"Resolution: {summary['resolution']}x{summary['resolution']} (warmup=1, repeats={summary['repeats']})",
        "",
        f"| T | Encode mean (ms) | Encode median (ms) | Decode mean (ms) | Decode median (ms) | {mem_col} |",
        "|---:|---:|---:|---:|---:|---:|",
    ]

    for row in rows:
        if row["status"] == "OOM":
            lines.append(f"| {row['T']} | OOM | OOM | OOM | OOM | OOM |")
            continue
        mem_val = row["memory_mb"]
        mem_str = f"{mem_val:.2f}" if isinstance(mem_val, float) else "unavailable"
        lines.append(
            f"| {row['T']} | {row['encode_mean_ms']:.2f} | {row['encode_median_ms']:.2f} | "
            f"{row['decode_mean_ms']:.2f} | {row['decode_median_ms']:.2f} | {mem_str} |"
        )

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark SDVAE encode/decode latency and memory.")
    parser.add_argument("--sizes", type=int, nargs="+", default=[1, 8, 32])
    parser.add_argument("--resolution", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    args = parser.parse_args(argv)

    summary = run_benchmark(
        sizes=args.sizes,
        resolution=args.resolution,
        repeats=args.repeats,
        device=args.device,
        model_id=args.model_id,
    )
    print(format_benchmark_report(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
