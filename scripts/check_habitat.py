"""Check Habitat-Sim + HM3D minival and capture one RGB/depth smoke frame.

Run in the Linux/WSL2 Habitat environment from the repository root::

    # NVIDIA RTX 4060 through Mesa D3D12 on WSL2:
    python scripts/check_habitat.py --hm3d-root /root/hm3d --wsl-d3d12
    # Explicit CPU/llvmpipe fallback:
    python scripts/check_habitat.py --hm3d-root /root/hm3d --gpu-device-id -1

Prints a PASS/FAIL table and exits non-zero when any check fails. Frames and
depth are written under the gitignored ``dataset/raw/_hm3d_smoke/`` directory
and are never committed. GPU rendering through CUDA EGL needs NVIDIA's EGL
vendor library; ``--wsl-d3d12`` selects Mesa's D3D12 backend instead. Passing
``--gpu-device-id -1`` without that flag runs explicitly on CPU/llvmpipe.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "dataset" / "configs" / "habitat_hm3d.yaml"
DEFAULT_OUT = ROOT / "dataset" / "raw" / "_hm3d_smoke"

Row = tuple[str, str, str]


def _row(name: str, ok: bool, detail: str) -> Row:
    return (name, "PASS" if ok else "FAIL", detail)


def _print_table(rows: list[Row]) -> None:
    check_width = max([len("CHECK"), *(len(row[0]) for row in rows)])
    status_width = max([len("STATUS"), *(len(row[1]) for row in rows)])
    print(f"{'CHECK':<{check_width}} | {'STATUS':<{status_width}} | DETAIL")
    for name, status, detail in rows:
        print(f"{name:<{check_width}} | {status:<{status_width}} | {detail}")
    passed = sum(1 for _, status, _ in rows if status == "PASS")
    failed = len(rows) - passed
    print(f"\n{passed} passed, {failed} failed")


def load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_scene_glb(hm3d_root: Path, config: dict, scene: str) -> Path:
    """Return the scene GLB, accepting either a split root or flat extract."""
    stem = scene.split("-", 1)[-1] if "-" in scene else scene
    candidates = (
        hm3d_root / config["split"] / scene,
        hm3d_root / scene,
    )
    for scene_dir in candidates:
        glb = scene_dir / f"{stem}.basis.glb"
        if glb.is_file():
            return glb
    return candidates[0] / f"{stem}.basis.glb"


def _find_nvidia_egl_vendor() -> str | None:
    """Return NVIDIA's EGL ICD json if the driver installed one."""
    env_paths = os.environ.get("__EGL_VENDOR_LIBRARY_FILENAMES", "")
    for raw in env_paths.split(":"):
        path = Path(raw) if raw else None
        if path and "nvidia" in path.name.lower() and path.is_file():
            return str(path)
    for root in (
        Path("/usr/share/glvnd/egl_vendor.d"),
        Path("/etc/glvnd/egl_vendor.d"),
    ):
        if root.is_dir():
            for path in sorted(root.glob("*nvidia*.json")):
                return str(path)
    return None


def _normalise_rgb(value, size: tuple[int, int]) -> np.ndarray:
    rgb = np.asarray(value)
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError(f"rgb observation must be HxWx3, got {rgb.shape}")
    rgb = rgb[:, :, :3]
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    if rgb.shape[:2] != size:
        from PIL import Image

        rgb = np.asarray(
            Image.fromarray(rgb).resize(
                (size[1], size[0]), Image.Resampling.BILINEAR
            ),
            dtype=np.uint8,
        )
    return rgb


def _normalise_depth(value, size: tuple[int, int]) -> np.ndarray:
    depth = np.asarray(value)
    if depth.ndim == 3 and depth.shape[2] == 1:
        depth = depth[:, :, 0]
    if depth.shape != size:
        raise ValueError(
            f"depth observation must be {size[0]}x{size[1]}, got {depth.shape}"
        )
    if not np.issubdtype(depth.dtype, np.floating):
        depth = depth.astype(np.float32)
    if not np.isfinite(depth).all():
        raise ValueError("depth observation contains NaN or Inf")
    return depth.astype(np.float32, copy=False)


def capture(
    *,
    hm3d_root: Path,
    scene: str,
    out_dir: Path,
    config: dict,
    gpu_device_id: int,
    wsl_d3d12: bool,
    rows: list[Row],
) -> bool:
    try:
        import habitat_sim
    except Exception as error:  # noqa: BLE001 - report any import failure as a FAIL row
        rows.append(
            _row(
                "habitat_sim",
                False,
                f"import failed: {type(error).__name__}: {error}",
            )
        )
        return False

    version = getattr(habitat_sim, "__version__", "unknown")
    rows.append(_row("habitat_sim", True, f"version={version}"))

    width, height = config["frame_size"]
    size = (int(height), int(width))
    glb = resolve_scene_glb(hm3d_root, config, scene)
    rows.append(
        _row(
            "scene_glb",
            glb.is_file(),
            f"{glb} ({glb.stat().st_size if glb.is_file() else 0} bytes)",
        )
    )
    if not glb.is_file():
        return False

    if gpu_device_id >= 0:
        vendor = _find_nvidia_egl_vendor()
        rows.append(
            _row(
                "gpu_egl",
                vendor is not None,
                vendor
                or "NVIDIA EGL vendor json not found; use --gpu-device-id -1 "
                "for explicit CPU rendering",
            )
        )
        if vendor is None:
            return False

    if wsl_d3d12:
        device_detail = (
            f"gpu_device_id={gpu_device_id} Mesa D3D12 WSL2 "
            "(NVIDIA adapter requested; see Renderer line above)"
        )
    elif gpu_device_id < 0:
        device_detail = "gpu_device_id=-1 (CPU/llvmpipe rendering)"
    else:
        device_detail = f"gpu_device_id={gpu_device_id} (CUDA EGL requested)"
    rows.append(_row("renderer", True, device_detail))

    backend = habitat_sim.SimulatorConfiguration()
    backend.scene_id = str(glb.resolve())
    backend.gpu_device_id = gpu_device_id
    backend.random_seed = 0

    rgb_spec = habitat_sim.CameraSensorSpec()
    rgb_spec.uuid = "rgb"
    rgb_spec.sensor_type = habitat_sim.SensorType.COLOR
    rgb_spec.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
    rgb_spec.resolution = [height, width]

    depth_spec = habitat_sim.CameraSensorSpec()
    depth_spec.uuid = "depth"
    depth_spec.sensor_type = habitat_sim.SensorType.DEPTH
    depth_spec.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
    depth_spec.resolution = [height, width]

    agent_cfg = habitat_sim.agent.AgentConfiguration()
    agent_cfg.sensor_specifications = [rgb_spec, depth_spec]

    sim_config = habitat_sim.Configuration(backend, [agent_cfg])
    sim = None
    try:
        sim = habitat_sim.Simulator(sim_config)
        sim.reset()
        agent = sim.get_agent(0)
        state = agent.state
        navmesh_loaded = bool(sim.pathfinder.is_loaded)
        rows.append(
            _row(
                "reset",
                True,
                f"scene={scene} navmesh_loaded={navmesh_loaded} "
                f"agent_pos={np.round(state.position, 3).tolist()}",
            )
        )
        observations = sim.get_sensor_observations()
    except Exception as error:  # noqa: BLE001 - report any simulator failure as a FAIL row
        rows.append(
            _row(
                "simulator",
                False,
                f"{type(error).__name__}: {error}",
            )
        )
        return False
    finally:
        if sim is not None:
            sim.close()

    ok = True
    if "rgb" not in observations:
        rows.append(_row("rgb", False, "obs['rgb'] missing"))
        ok = False
    else:
        try:
            rgb = _normalise_rgb(observations["rgb"], size)
            rows.append(
                _row(
                    "rgb",
                    True,
                    f"shape={rgb.shape} dtype={rgb.dtype} "
                    f"min={int(rgb.min())} max={int(rgb.max())}",
                )
            )
        except Exception as error:  # noqa: BLE001 - report normalisation failure
            rows.append(_row("rgb", False, f"{type(error).__name__}: {error}"))
            ok = False
            rgb = None

    if "depth" not in observations:
        rows.append(_row("depth", False, "obs['depth'] missing"))
        ok = False
        depth = None
    else:
        try:
            raw_depth = np.asarray(observations["depth"])
            depth = _normalise_depth(raw_depth, size)
            values_ok = bool(depth.max() > 0.0)
            rows.append(
                _row(
                    "depth",
                    values_ok,
                    f"raw_shape={raw_depth.shape} shape={depth.shape} "
                    f"dtype={depth.dtype} min={float(depth.min()):.4f} "
                    f"max={float(depth.max()):.4f} metres",
                )
            )
            ok = ok and values_ok
        except Exception as error:  # noqa: BLE001 - report depth normalisation failure
            rows.append(_row("depth", False, f"{type(error).__name__}: {error}"))
            ok = False
            depth = None

    if rgb is not None and depth is not None and ok:
        try:
            from PIL import Image

            out_dir.mkdir(parents=True, exist_ok=True)
            frame_path = out_dir / "frame.png"
            depth_path = out_dir / "depth.npy"
            Image.fromarray(rgb).save(frame_path)
            np.save(depth_path, depth)
            saved_ok = frame_path.is_file() and depth_path.is_file()
            rows.append(
                _row(
                    "save",
                    saved_ok,
                    f"{frame_path} ({frame_path.stat().st_size} bytes), "
                    f"{depth_path} ({depth_path.stat().st_size} bytes)",
                )
            )
            ok = ok and saved_ok
        except Exception as error:  # noqa: BLE001 - report save failure as a FAIL row
            rows.append(_row("save", False, f"{type(error).__name__}: {error}"))
            ok = False
    else:
        rows.append(_row("save", False, "skipped: missing RGB or depth"))
        ok = False

    return ok


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check Habitat-Sim/HM3D and capture one smoke frame."
    )
    parser.add_argument(
        "--hm3d-root",
        type=Path,
        default=Path("dataset/raw/hm3d_scenes"),
        help="HM3D root containing minival/ or the extracted scene folders.",
    )
    parser.add_argument("--scene", default=None)
    parser.add_argument(
        "--gpu-device-id",
        type=int,
        default=None,
        help="Habitat-Sim GPU id; -1 forces CPU/llvmpipe unless --wsl-d3d12.",
    )
    parser.add_argument(
        "--wsl-d3d12",
        action="store_true",
        help="Use Mesa D3D12 on WSL2 (sets GALLIUM_DRIVER=d3d12, "
        "MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA, gpu_device_id=-1).",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_config()
    except Exception as error:  # noqa: BLE001 - report invalid config clearly
        print(f"FAIL: cannot read {CONFIG_PATH}: {error}", file=sys.stderr)
        return 1

    gpu_device_id = args.gpu_device_id
    if args.wsl_d3d12:
        os.environ["GALLIUM_DRIVER"] = "d3d12"
        os.environ["MESA_D3D12_DEFAULT_ADAPTER_NAME"] = "NVIDIA"
        os.environ["LIBGL_ALWAYS_SOFTWARE"] = "false"
        if gpu_device_id is None:
            gpu_device_id = -1
    elif gpu_device_id is None:
        gpu_device_id = 0

    scene = args.scene or config["smoke_scene"]
    rows: list[Row] = []
    ok = capture(
        hm3d_root=args.hm3d_root,
        scene=scene,
        out_dir=args.out,
        config=config,
        gpu_device_id=gpu_device_id,
        wsl_d3d12=args.wsl_d3d12,
        rows=rows,
    )
    _print_table(rows)
    return 0 if ok and all(status == "PASS" for _, status, _ in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
