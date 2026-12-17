"""Photo upload endpoint: validate the photo spec, store locally, never log."""

import uuid
from io import BytesIO
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from backend.app.config import get_settings

MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MIN_LONG_SIDE = 1024
ASSUMED_FOV_DEGREES = 65
EXIF_FOCAL_LENGTH = 37386

_JPEG_MAGIC = b"\xff\xd8\xff"
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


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

    try:
        with Image.open(BytesIO(data)) as image:
            image.load()
            width, height = image.size
            focal_length = image.getexif().get(EXIF_FOCAL_LENGTH)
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
    if focal_length is None:
        warnings.append(
            f"No EXIF focal length; assuming ~{ASSUMED_FOV_DEGREES}\u00b0 "
            "horizontal field of view."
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
