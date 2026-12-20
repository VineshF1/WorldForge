"""Photo upload and scene endpoints: validate, store locally, never log."""

import json
import uuid
from io import BytesIO
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from backend.app.active_scene import SCENE_ID_PATTERN, set_active_scene
from backend.app.config import get_settings
from reconstruction.scene import horizontal_fov_from_exif

MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MIN_LONG_SIDE = 1024
ASSUMED_FOV_DEGREES = 65

_JPEG_MAGIC = b"\xff\xd8\xff"
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

_SCENE_ASSETS = {
    "scene.gltf": "model/gltf+json",
    "mesh.bin": "application/octet-stream",
    "texture.png": "image/png",
}


class SceneResponse(BaseModel):
    scene_id: str
    width: int
    height: int
    warnings: list[str]


def _detect_extension(data: bytes) -> str | None:
    """Return the stored extension from the bytes, never from the filename."""
    if data.startswith(_JPEG_MAGIC):
        return ".jpg"
    if data.startswith(_PNG_MAGIC):
        return ".png"
    return None


def _read_photo(data: bytes) -> tuple[str, int, int, list[str]]:
    """Validate the photo spec and return its format, size and warnings."""
    if not data:
        raise HTTPException(
            status_code=400, detail="Upload is empty; send one JPEG or PNG photo."
        )
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Photo is larger than 15 MB; resize or re-export it.",
        )
    extension = _detect_extension(data)
    if extension is None:
        raise HTTPException(
            status_code=400, detail="Upload must be a JPEG or PNG image."
        )

    measured_fov: float | None = None
    try:
        with Image.open(BytesIO(data)) as image:
            image.load()
            width, height = image.size
            measured_fov = horizontal_fov_from_exif(image)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
        raise HTTPException(
            status_code=400,
            detail="Photo could not be decoded; re-export it as JPEG or PNG.",
        ) from exc

    long_side = max(width, height)
    if long_side < MIN_LONG_SIDE:
        raise HTTPException(
            status_code=400,
            detail=(
                "Photo is too small: long side must be at least "
                f"{MIN_LONG_SIDE} px (got {long_side})."
            ),
        )

    warnings: list[str] = []
    if measured_fov is None:
        warnings.append(
            "FOV assumed: no usable EXIF focal length and sensor width; "
            f"using ~{ASSUMED_FOV_DEGREES}\u00b0 horizontal field of view."
        )
    return extension, width, height, warnings


def _store_photo(data: bytes, extension: str, uploads_dir: Path) -> str:
    scene_id = uuid.uuid4().hex
    scene_dir = uploads_dir / scene_id
    scene_dir.mkdir(parents=True)
    stored = scene_dir / f"source{extension}"
    try:
        stored.write_bytes(data)
    except OSError:
        stored.unlink(missing_ok=True)
        scene_dir.rmdir()
        raise
    return scene_id


def get_uploads_dir() -> Path:
    return get_settings().uploads_dir


router = APIRouter()


@router.post("/api/scenes", response_model=SceneResponse)
async def create_scene(
    photo: Annotated[UploadFile, File()],
    uploads_dir: Annotated[Path, Depends(get_uploads_dir)],
) -> SceneResponse:
    data = await photo.read(MAX_UPLOAD_BYTES + 1)
    extension, width, height, warnings = _read_photo(data)
    scene_id = _store_photo(data, extension, uploads_dir)
    return SceneResponse(
        scene_id=scene_id,
        width=width,
        height=height,
        warnings=warnings,
    )


def _scene_root(scene_id: str, uploads_dir: Path) -> Path:
    """Resolve the scene directory, rejecting ids that could escape uploads_dir."""
    if not SCENE_ID_PATTERN.fullmatch(scene_id):
        raise HTTPException(status_code=400, detail="Invalid scene id.")
    return uploads_dir / scene_id / "scene"


@router.get("/api/scenes/{scene_id}/scene")
def get_scene(
    scene_id: str,
    uploads_dir: Annotated[Path, Depends(get_uploads_dir)],
) -> dict[str, object]:
    """Return the scene descriptor built by ``reconstruction.scene``.

    Shape (also written to ``<scene>/scene/scene.json``)::

        {
          "scene_id": str, "representation": "layered_mesh", "ready": true,
          "source": {"width": int, "height": int, "sha256": str},
          "camera": {
            "fov_degrees": float,          # horizontal, from the upload contract
            "vertical_fov_degrees": float,
            "aspect": float, "focal_px": float, "grid": [w, h],
            "position": [0, 0, 0], "forward": [0, 0, -1], "up": [0, 1, 0]
          },
          "scale": {"mode": "relative", "near_m": float, "far_m": float,
                    "note": str},
          "mesh": {
            "gltf": "scene.gltf", "buffer": "mesh.bin", "texture": "texture.png",
            "vertices": int, "triangles": int, "layers": int,
            "bounds": {"min": [x, y, z], "max": [x, y, z]}
          },
          "layers": [
            {"index": int, "triangle_start": int, "triangle_count": int,
             "depth_min": float, "depth_max": float, "mean_depth_m": float|null}
          ],
          "artifacts": {"scene.gltf": bytes, "mesh.bin": bytes,
                        "texture.png": bytes},
          "elapsed_ms": float
        }

    Assets are fetched from ``/api/scenes/{scene_id}/scene/{name}`` for the
    three names in ``mesh``. ``layers[*].triangle_start``/``triangle_count``
    index the glTF primitive's triangle order, so a viewer can draw one layer
    with ``setDrawRange(start * 3, count * 3)``.
    """
    descriptor = _scene_root(scene_id, uploads_dir) / "scene.json"
    if not descriptor.is_file():
        raise HTTPException(
            status_code=404, detail="Scene is not built for this scene id."
        )
    try:
        scene = json.loads(descriptor.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=500, detail="Scene descriptor is unreadable."
        ) from exc
    if scene.get("ready") is True:
        set_active_scene(scene_id)
    return scene


@router.get("/api/scenes/{scene_id}/scene/{asset}")
def get_scene_asset(
    scene_id: str,
    asset: str,
    uploads_dir: Annotated[Path, Depends(get_uploads_dir)],
) -> FileResponse:
    """Serve a whitelisted scene artifact (glTF, mesh buffer, texture)."""
    if asset not in _SCENE_ASSETS:
        raise HTTPException(status_code=404, detail="Unknown scene asset.")
    path = _scene_root(scene_id, uploads_dir) / asset
    if not path.is_file():
        raise HTTPException(
            status_code=404, detail="Scene asset is not built for this scene id."
        )
    return FileResponse(path, media_type=_SCENE_ASSETS[asset])
