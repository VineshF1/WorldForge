import logging
from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.active_scene import get_active_scene_id
from backend.app.config import get_settings
from backend.app.main import app

MAX_BYTES = 15 * 1024 * 1024


def _image_bytes(
    fmt: str = "PNG",
    size: tuple[int, int] = (1024, 768),
    *,
    focal_length: float | None = None,
    extra_exif: dict[int, object] | None = None,
) -> bytes:
    image = Image.new("RGB", size, (120, 120, 120))
    buffer = BytesIO()
    if focal_length is None and not extra_exif:
        image.save(buffer, format=fmt)
    else:
        metadata = Image.Exif()
        if focal_length is not None:
            metadata[37386] = focal_length
        for tag, value in (extra_exif or {}).items():
            metadata[tag] = value
        image.save(buffer, format=fmt, exif=metadata)
    return buffer.getvalue()


@pytest.fixture()
def uploads_dir(tmp_path, monkeypatch):
    directory = tmp_path / "uploads"
    monkeypatch.setenv("WORLDFORGE_UPLOADS_DIR", str(directory))
    get_settings.cache_clear()
    yield directory
    get_settings.cache_clear()


@pytest.fixture()
def client(uploads_dir):
    return TestClient(app)


def test_upload_stores_photo_and_returns_metadata(client, uploads_dir):
    payload = _image_bytes("PNG")

    response = client.post(
        "/api/scenes", files={"photo": ("room.png", payload, "image/png")}
    )

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"scene_id", "width", "height", "warnings"}
    assert len(body["scene_id"]) == 32
    assert set(body["scene_id"]) <= set("0123456789abcdef")
    assert (body["width"], body["height"]) == (1024, 768)
    scene_dir = uploads_dir / body["scene_id"]
    stored = scene_dir / "source.png"
    assert stored.read_bytes() == payload
    assert (scene_dir / "depth.npy").is_file()
    assert (scene_dir / "normals.png").is_file()
    assert (scene_dir / "scene" / "scene.json").is_file()
    assert get_active_scene_id() == body["scene_id"]
    assert body["warnings"] == [
        (
            "FOV assumed: no usable EXIF focal length and sensor width; "
            "using ~65\u00b0 horizontal field of view."
        )
    ]


def test_jpeg_with_only_a_focal_length_warns_that_fov_is_assumed(client):
    payload = _image_bytes("JPEG", focal_length=50.0)

    response = client.post(
        "/api/scenes", files={"photo": ("room.jpg", payload, "image/jpeg")}
    )

    assert response.status_code == 200
    assert response.json()["warnings"] == [
        (
            "FOV assumed: no usable EXIF focal length and sensor width; "
            "using ~65\u00b0 horizontal field of view."
        )
    ]


def test_jpeg_with_35mm_equivalent_has_no_warning(client, uploads_dir):
    payload = _image_bytes(
        "JPEG", focal_length=4.25, extra_exif={41989: 26}
    )

    response = client.post(
        "/api/scenes", files={"photo": ("room.jpg", payload, "image/jpeg")}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["warnings"] == []
    assert (uploads_dir / body["scene_id"] / "source.jpg").read_bytes() == payload


def test_jpeg_with_focal_plane_resolution_has_no_warning(client):
    payload = _image_bytes(
        "JPEG",
        focal_length=4.25,
        extra_exif={41486: 18327.27, 41488: 2, 40962: 4032},
    )

    response = client.post(
        "/api/scenes", files={"photo": ("room.jpg", payload, "image/jpeg")}
    )

    assert response.status_code == 200
    assert response.json()["warnings"] == []


def test_each_upload_gets_its_own_scene_directory(client):
    payload = _image_bytes("PNG")

    ids = {
        client.post(
            "/api/scenes", files={"photo": ("room.png", payload, "image/png")}
        ).json()["scene_id"]
        for _ in range(2)
    }

    assert len(ids) == 2


def test_rejects_content_that_is_not_jpeg_or_png(client, uploads_dir):
    response = client.post(
        "/api/scenes", files={"photo": ("room.jpg", b"not an image", "image/jpeg")}
    )

    assert response.status_code == 400
    assert "JPEG or PNG" in response.json()["detail"]
    assert not uploads_dir.exists() or not any(uploads_dir.iterdir())


def test_rejects_a_photo_below_the_long_side_minimum(client, uploads_dir):
    payload = _image_bytes("JPEG", (512, 512))

    response = client.post(
        "/api/scenes", files={"photo": ("room.jpg", payload, "image/jpeg")}
    )

    assert response.status_code == 400
    assert "too small" in response.json()["detail"]
    assert not uploads_dir.exists() or not any(uploads_dir.iterdir())


def test_rejects_a_photo_over_the_size_limit(client):
    payload = b"\xff\xd8\xff" + b"0" * MAX_BYTES

    response = client.post(
        "/api/scenes", files={"photo": ("room.jpg", payload, "image/jpeg")}
    )

    assert response.status_code == 413
    assert "15 MB" in response.json()["detail"]


def test_rejects_an_empty_upload(client):
    response = client.post(
        "/api/scenes", files={"photo": ("room.png", b"", "image/png")}
    )

    assert response.status_code == 400
    assert "empty" in response.json()["detail"]


def test_upload_does_not_log_photo_bytes_or_paths(client, uploads_dir, caplog):
    caplog.set_level(logging.DEBUG)
    payload = _image_bytes("PNG")

    response = client.post(
        "/api/scenes", files={"photo": ("room.png", payload, "image/png")}
    )

    assert response.status_code == 200
    scene_id = response.json()["scene_id"]
    assert str(uploads_dir) not in caplog.text
    assert "source.png" not in caplog.text
    assert scene_id not in caplog.text
