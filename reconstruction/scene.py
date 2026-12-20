"""Photo + depth to a layered mesh scene (Week 2 Day 10).

Representation choice: layered mesh. The photo and its relative depth become one
textured heightfield in camera space, split into depth-band layers so a renderer
can cull, mask occlusion holes, and refine layer by layer. Gaussian splats were
rejected for now: the pipeline is CPU-only, no splatting library is pinned, and a
glTF mesh loads in a standard viewer without custom rasterisation.

Camera: pinhole at the origin looking down -Z, +Y up, horizontal FOV from EXIF
when it has a usable focal length plus sensor width (or a 35 mm-equivalent
focal length), otherwise 65 degrees. Depth is relative, so it is mapped
linearly to ``near_m..far_m``; absolute scale is arbitrary.

Artifacts under backend/uploads/<scene_id>/scene/ (gitignored, never committed):
  scene.gltf   glTF 2.0 mesh, one primitive and one photo material
  mesh.bin     positions, normals, uvs, uint32 indices (little-endian)
  texture.png  downsampled source photo
  scene.json   descriptor, also returned by GET /api/scenes/{scene_id}/scene
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .depth import find_source

DEFAULT_GRID_LONG_SIDE = 160
DEFAULT_TEXTURE_LONG_SIDE = 512
DEFAULT_LAYERS = 6
DEFAULT_FOV_DEGREES = 65.0
NEAR_M = 1.0
FAR_M = 6.0

EXIF_FOCAL_LENGTH = 37386
EXIF_FOCAL_PLANE_X_RESOLUTION = 41486
EXIF_FOCAL_PLANE_RESOLUTION_UNIT = 41488
EXIF_PIXEL_X_DIMENSION = 40962
EXIF_FOCAL_LENGTH_35MM = 41989

# EXIF resolution unit -> millimetres per unit (2 inch, 3 cm, 4 mm, 5 µm).
_RESOLUTION_UNIT_MM = {2: 25.4, 3: 10.0, 4: 1.0, 5: 0.001}


def _positive_float(value: object) -> float | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def horizontal_fov_from_exif(image: Image.Image) -> float | None:
    """Horizontal field of view in degrees, or ``None`` when EXIF cannot give it.

    Focal length alone does not determine the field of view without a sensor
    size. Prefer focal length plus focal-plane resolution, which yields the
    sensor width; otherwise fall back to the 35 mm-equivalent focal length and
    a 36 mm frame width.
    """
    exif = image.getexif()
    focal_mm = _positive_float(exif.get(EXIF_FOCAL_LENGTH))
    if focal_mm is None:
        return None

    resolution = _positive_float(exif.get(EXIF_FOCAL_PLANE_X_RESOLUTION))
    unit = exif.get(EXIF_FOCAL_PLANE_RESOLUTION_UNIT)
    pixel_width = _positive_float(exif.get(EXIF_PIXEL_X_DIMENSION)) or float(
        image.width
    )
    mm_per_unit = _RESOLUTION_UNIT_MM.get(unit)
    if resolution is not None and mm_per_unit is not None:
        sensor_width_mm = pixel_width / resolution * mm_per_unit
        # Reject implausible values (a phone is ~5 mm, full frame is 36 mm).
        if 0.5 <= sensor_width_mm <= 100.0:
            return math.degrees(
                2.0 * math.atan(sensor_width_mm / (2.0 * focal_mm))
            )

    focal_35mm = _positive_float(exif.get(EXIF_FOCAL_LENGTH_35MM))
    if focal_35mm is not None:
        return math.degrees(2.0 * math.atan(36.0 / (2.0 * focal_35mm)))
    return None


def _grid_shape(width: int, height: int, long_side: int) -> tuple[int, int]:
    """Grid size with the long side pinned, aspect preserved, minimum 2."""
    if width >= height:
        grid_w = long_side
        grid_h = max(2, round(long_side * height / width))
    else:
        grid_h = long_side
        grid_w = max(2, round(long_side * width / height))
    return grid_w, grid_h


def _resize_rgb(image: Image.Image, long_side: int) -> np.ndarray:
    width, height = _grid_shape(image.width, image.height, long_side)
    resized = image.convert("RGB").resize((width, height), Image.LANCZOS)
    return np.asarray(resized, dtype=np.uint8)


def _resize_depth(depth: np.ndarray, width: int, height: int) -> np.ndarray:
    if depth.shape == (height, width):
        return depth.astype(np.float32)
    image = Image.fromarray(depth.astype(np.float32))
    return np.asarray(image.resize((width, height), Image.BILINEAR), dtype=np.float32)


def load_depth(scene_dir: Path) -> np.ndarray:
    path = scene_dir / "depth.npy"
    if not path.is_file():
        raise FileNotFoundError(
            f"no depth.npy in {scene_dir}; run reconstruction.depth first"
        )
    depth = np.asarray(np.load(path), dtype=np.float32)
    if depth.ndim == 3 and depth.shape[0] == 1:
        depth = depth[0]
    if depth.ndim != 2:
        raise ValueError(f"expected a 2D depth map, got shape {depth.shape}")
    if not np.all(np.isfinite(depth)):
        raise ValueError("depth.npy contains non-finite values")
    low = float(depth.min())
    high = float(depth.max())
    if high - low < 1e-8:
        return np.zeros_like(depth, dtype=np.float32)
    return ((depth - low) / (high - low)).astype(np.float32)


def build_mesh(
    depth_normalized: np.ndarray,
    *,
    fov_degrees: float = DEFAULT_FOV_DEGREES,
    near_m: float = NEAR_M,
    far_m: float = FAR_M,
    layers: int = DEFAULT_LAYERS,
) -> dict[str, object]:
    """Lift a normalized depth grid into camera-space geometry."""
    height, width = depth_normalized.shape
    if layers < 1:
        raise ValueError("layers must be at least 1")
    layers = min(layers, height * width)

    focal_px = 0.5 * width / np.tan(np.radians(fov_degrees) / 2.0)
    center_x = (width - 1) / 2.0
    center_y = (height - 1) / 2.0

    columns, rows = np.meshgrid(
        np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
    )
    distance = near_m + depth_normalized * (far_m - near_m)
    x = (columns - center_x) * distance / focal_px
    y = -(rows - center_y) * distance / focal_px
    positions = np.stack((x, y, -distance), axis=-1).reshape(-1, 3)
    uvs = np.stack(
        ((columns + 0.5) / width, (rows + 0.5) / height), axis=-1
    ).reshape(-1, 2)
    normals = _vertex_normals(positions, height, width)

    cell_depth = 0.25 * (
        depth_normalized[:-1, :-1]
        + depth_normalized[:-1, 1:]
        + depth_normalized[1:, :-1]
        + depth_normalized[1:, 1:]
    )
    cell_layer = np.clip((cell_depth * layers).astype(np.int32), 0, layers - 1)
    cell_rows, cell_cols = np.meshgrid(
        np.arange(height - 1), np.arange(width - 1), indexing="ij"
    )
    cell_rows = cell_rows.ravel()
    cell_cols = cell_cols.ravel()
    top_left = cell_rows * width + cell_cols
    triangles = np.stack(
        (
            np.stack((top_left, top_left + width, top_left + 1), axis=1),
            np.stack((top_left + 1, top_left + width, top_left + width + 1), axis=1),
        ),
        axis=1,
    ).reshape(-1, 3)
    order = np.argsort(cell_layer.ravel(), kind="stable")
    indices = triangles.reshape(-1, 2, 3)[order].reshape(-1)

    counts = np.bincount(cell_layer.ravel(), minlength=layers)
    layer_stats = []
    triangle_start = 0
    for index in range(layers):
        count = int(counts[index])
        selected = cell_depth[cell_layer == index]
        layer_stats.append(
            {
                "index": index,
                "triangle_start": triangle_start,
                "triangle_count": count * 2,
                "depth_min": index / layers,
                "depth_max": (index + 1) / layers,
                "mean_depth_m": (
                    round(float(near_m + selected.mean() * (far_m - near_m)), 4)
                    if count
                    else None
                ),
            }
        )
        triangle_start += count * 2

    return {
        "positions": positions,
        "normals": normals,
        "uvs": uvs,
        "indices": indices.astype(np.uint32),
        "layers": layer_stats,
        "bounds": {
            "min": [float(value) for value in positions.min(axis=0)],
            "max": [float(value) for value in positions.max(axis=0)],
        },
        "focal_px": float(focal_px),
        "vertical_fov_degrees": float(
            np.degrees(
                2.0
                * np.arctan(
                    np.tan(np.radians(fov_degrees) / 2.0) * height / width
                )
            )
        ),
    }


def _vertex_normals(positions: np.ndarray, height: int, width: int) -> np.ndarray:
    """Camera-space normals from the metric heightfield, facing +Z."""
    grid = positions.reshape(height, width, 3)
    tangent_u = np.gradient(grid, axis=1)
    tangent_v = np.gradient(grid, axis=0)
    normals = np.cross(tangent_v, tangent_u)
    length = np.linalg.norm(normals, axis=2, keepdims=True)
    normals = normals / np.maximum(length, 1e-8)
    return normals.reshape(-1, 3).astype(np.float32)


def write_gltf(
    out_dir: Path,
    positions: np.ndarray,
    normals: np.ndarray,
    uvs: np.ndarray,
    indices: np.ndarray,
    texture_name: str = "texture.png",
) -> Path:
    """Write mesh.bin and scene.gltf; return the glTF path."""
    blobs = [
        np.ascontiguousarray(positions, dtype="<f4").tobytes(),
        np.ascontiguousarray(normals, dtype="<f4").tobytes(),
        np.ascontiguousarray(uvs, dtype="<f4").tobytes(),
        np.ascontiguousarray(indices, dtype="<u4").tobytes(),
    ]
    offsets = [0]
    for blob in blobs[:-1]:
        offsets.append(offsets[-1] + len(blob))
    (out_dir / "mesh.bin").write_bytes(b"".join(blobs))

    position_min = [float(value) for value in positions.min(axis=0)]
    position_max = [float(value) for value in positions.max(axis=0)]
    document = {
        "asset": {"version": "2.0", "generator": "WorldForge reconstruction/scene.py"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "photo_scene"}],
        "meshes": [
            {
                "name": "layered_mesh",
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": 0,
                            "NORMAL": 1,
                            "TEXCOORD_0": 2,
                        },
                        "indices": 3,
                        "material": 0,
                        "mode": 4,
                    }
                ],
            }
        ],
        "materials": [
            {
                "name": "photo",
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "metallicFactor": 0.0,
                    "roughnessFactor": 1.0,
                },
            }
        ],
        "textures": [{"sampler": 0, "source": 0}],
        "images": [{"uri": texture_name}],
        "samplers": [
            {"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}
        ],
        "buffers": [{"uri": "mesh.bin", "byteLength": sum(len(b) for b in blobs)}],
        "bufferViews": [
            {
                "buffer": 0,
                "byteOffset": offsets[0],
                "byteLength": len(blobs[0]),
                "target": 34962,
            },
            {
                "buffer": 0,
                "byteOffset": offsets[1],
                "byteLength": len(blobs[1]),
                "target": 34962,
            },
            {
                "buffer": 0,
                "byteOffset": offsets[2],
                "byteLength": len(blobs[2]),
                "target": 34962,
            },
            {
                "buffer": 0,
                "byteOffset": offsets[3],
                "byteLength": len(blobs[3]),
                "target": 34963,
            },
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": int(positions.shape[0]),
                "type": "VEC3",
                "min": position_min,
                "max": position_max,
            },
            {
                "bufferView": 1,
                "componentType": 5126,
                "count": int(normals.shape[0]),
                "type": "VEC3",
            },
            {
                "bufferView": 2,
                "componentType": 5126,
                "count": int(uvs.shape[0]),
                "type": "VEC2",
            },
            {
                "bufferView": 3,
                "componentType": 5125,
                "count": int(indices.size),
                "type": "SCALAR",
            },
        ],
    }
    gltf_path = out_dir / "scene.gltf"
    gltf_path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return gltf_path


def build_scene(
    scene_dir: Path,
    *,
    grid_long_side: int = DEFAULT_GRID_LONG_SIDE,
    texture_long_side: int = DEFAULT_TEXTURE_LONG_SIDE,
    layers: int = DEFAULT_LAYERS,
    fov_degrees: float | None = None,
    near_m: float = NEAR_M,
    far_m: float = FAR_M,
) -> dict[str, object]:
    """Build the scene beside the photo; the source photo is never modified."""
    scene_dir = Path(scene_dir)
    source = find_source(scene_dir)
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    started = time.perf_counter()

    depth = load_depth(scene_dir)
    with Image.open(source) as image:
        width, height = image.size
        rgb = image.convert("RGB")
        grid_w, grid_h = _grid_shape(width, height, grid_long_side)
        depth_grid = _resize_depth(depth, grid_w, grid_h)
        texture = _resize_rgb(rgb, texture_long_side)
        resolved_fov = (
            fov_degrees
            if fov_degrees is not None
            else horizontal_fov_from_exif(image) or DEFAULT_FOV_DEGREES
        )

    mesh = build_mesh(
        depth_grid,
        fov_degrees=resolved_fov,
        near_m=near_m,
        far_m=far_m,
        layers=layers,
    )

    out_dir = scene_dir / "scene"
    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(texture).save(out_dir / "texture.png", optimize=True)
    write_gltf(
        out_dir,
        mesh["positions"],
        mesh["normals"],
        mesh["uvs"],
        mesh["indices"],
    )

    after = hashlib.sha256(source.read_bytes()).hexdigest()
    if before != after:
        raise RuntimeError("source photo changed during scene build")

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    artifacts = {
        name: (out_dir / name).stat().st_size
        for name in ("scene.gltf", "mesh.bin", "texture.png")
    }
    descriptor = {
        "scene_id": scene_dir.name,
        "representation": "layered_mesh",
        "ready": True,
        "source": {
            "width": width,
            "height": height,
            "sha256": before,
        },
        "camera": {
            "fov_degrees": float(resolved_fov),
            "vertical_fov_degrees": mesh["vertical_fov_degrees"],
            "aspect": round(width / height, 6),
            "focal_px": mesh["focal_px"],
            "grid": [grid_w, grid_h],
            "position": [0.0, 0.0, 0.0],
            "forward": [0.0, 0.0, -1.0],
            "up": [0.0, 1.0, 0.0],
        },
        "scale": {
            "mode": "relative",
            "near_m": float(near_m),
            "far_m": float(far_m),
            "note": (
                "Depth is relative, not metric; normalized depth is mapped "
                "linearly to near_m..far_m and absolute scale is unverified."
            ),
        },
        "mesh": {
            "gltf": "scene.gltf",
            "buffer": "mesh.bin",
            "texture": "texture.png",
            "vertices": int(mesh["positions"].shape[0]),
            "triangles": int(mesh["indices"].size // 3),
            "layers": len(mesh["layers"]),
            "bounds": mesh["bounds"],
        },
        "layers": mesh["layers"],
        "artifacts": artifacts,
        "elapsed_ms": round(elapsed_ms, 2),
    }
    (out_dir / "scene.json").write_text(
        json.dumps(descriptor, indent=2) + "\n", encoding="utf-8"
    )
    return descriptor


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build a layered mesh scene beside an uploaded photo."
    )
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument("--grid-long-side", type=int, default=DEFAULT_GRID_LONG_SIDE)
    parser.add_argument(
        "--texture-long-side", type=int, default=DEFAULT_TEXTURE_LONG_SIDE
    )
    parser.add_argument("--layers", type=int, default=DEFAULT_LAYERS)
    parser.add_argument(
        "--fov-degrees",
        type=float,
        default=None,
        help="Horizontal FOV in degrees; default reads EXIF, else 65.",
    )
    args = parser.parse_args(argv)

    result = build_scene(
        args.scene_dir,
        grid_long_side=args.grid_long_side,
        texture_long_side=args.texture_long_side,
        layers=args.layers,
        fov_degrees=args.fov_degrees,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
