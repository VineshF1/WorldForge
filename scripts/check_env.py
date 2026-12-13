"""Environment diagnostic script for WorldForge ML/VAE dependencies."""

from __future__ import annotations

import importlib
import platform
import sys


def _get_version(module_name: str) -> str | None:
    try:
        mod = importlib.import_module(module_name)
    except ImportError:
        return None
    return getattr(mod, "__version__", "unknown")


def main() -> int:
    print(f"Python: {platform.python_version()}")

    packages = ("torch", "torchvision", "diffusers", "transformers")
    versions: dict[str, str | None] = {}
    for pkg in packages:
        ver = _get_version(pkg)
        versions[pkg] = ver
        print(f"{pkg}: {ver if ver is not None else 'MISSING'}")

    if versions["torch"] is None:
        print("CUDA available: False (torch not installed)")
        print("Device name: N/A")
        print("Recommended device: N/A")
        return 1

    import torch

    cuda_available = bool(torch.cuda.is_available())
    print(f"CUDA available: {cuda_available}")

    if cuda_available:
        device_idx = 0
        device_name = torch.cuda.get_device_name(device_idx)
        props = torch.cuda.get_device_properties(device_idx)
        total_vram_gb = props.total_memory / (1024**3)
        print(f"Device name: {device_name}")
        print(f"Total VRAM: {total_vram_gb:.2f} GB ({props.total_memory} bytes)")
        recommended = "cuda"
    else:
        mps_backend = getattr(torch.backends, "mps", None)
        mps_available = bool(mps_backend is not None and mps_backend.is_available())
        cpu_name = platform.processor() or platform.machine() or "CPU"
        print(f"Device name: {cpu_name}")
        recommended = "mps" if mps_available else "cpu"

    print(f"Recommended device: {recommended}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
