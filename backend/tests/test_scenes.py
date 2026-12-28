import logging
from io import BytesIO

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import backend.app.scenes as scenes_module
from backend.app.active_scene import get_active_scene_id
from backend.app.config import get_settings
from backend.app.main import app

MAX_BYTES = 15 * 1024 * 1024
_REAL_LOAD_DEPTH_MODEL = scenes_module._load_depth_model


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


@pytest.mark.parametrize("size", [(966, 1288), (1456, 1932)])
def test_portrait_upload_keeps_frozen_response_and_depth_outputs(
    client, uploads_dir, fake_depth_model, size
):
    payload = _image_bytes("PNG", size)

    response = client.post(
        "/api/scenes", files={"photo": ("portrait.png", payload, "image/png")}
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {"scene_id", "width", "height", "warnings"}
    assert (body["width"], body["height"]) == size
    scene_dir = uploads_dir / body["scene_id"]
    for name in ("depth.npy", "depth.png", "normals.png"):
        assert (scene_dir / name).is_file()
    saved = np.load(scene_dir / "depth.npy")
    assert saved.shape == (size[1], size[0])
    assert fake_depth_model.calls == [size]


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


def test_scene_depth_loader_uses_configured_model_device_and_target(monkeypatch):
    monkeypatch.setenv(
        "WORLDFORGE_DEPTH_MODEL_ID", "depth-anything/DA3METRIC-LARGE"
    )
    monkeypatch.setenv("WORLDFORGE_DEPTH_DEVICE", "cuda:1")
    monkeypatch.setenv("WORLDFORGE_DEPTH_TARGET_LONG_SIDE", "1920")
    get_settings.cache_clear()
    from reconstruction import depth as depth_module

    seen: dict[str, object] = {}

    def fake_load_model(model_id, device="cpu", **kwargs):
        seen.update(model_id=model_id, device=device, kwargs=kwargs)
        return "depth-model"

    monkeypatch.setattr(depth_module, "load_model", fake_load_model)
    monkeypatch.setattr(scenes_module, "_load_depth_model", _REAL_LOAD_DEPTH_MODEL)
    monkeypatch.setattr(scenes_module, "_DEPTH_MODEL", None)

    try:
        assert scenes_module._get_depth_model() == "depth-model"
    finally:
        get_settings.cache_clear()

    assert seen == {
        "model_id": "depth-anything/DA3METRIC-LARGE",
        "device": "cuda:1",
        "kwargs": {"target_long_side": 1920},
    }


def test_prepare_scene_passes_configured_model_id_to_depth_run(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "WORLDFORGE_DEPTH_MODEL_ID", "depth-anything/DA3METRIC-LARGE"
    )
    get_settings.cache_clear()
    import reconstruction.scene as scene_module
    from reconstruction import depth as depth_module

    seen: dict[str, object] = {}

    def fake_run(scene_dir, model=None, model_id=depth_module.MODEL_ID, **kwargs):
        seen.update(scene_dir=scene_dir, model=model, model_id=model_id)
        return {}

    monkeypatch.setattr(scenes_module, "_get_depth_model", lambda: "depth-model")
    monkeypatch.setattr(depth_module, "run", fake_run)
    monkeypatch.setattr(
        scene_module, "build_scene", lambda scene_dir: {"ready": True}
    )

    try:
        assert scenes_module._prepare_scene(tmp_path) == {"ready": True}
    finally:
        get_settings.cache_clear()

    assert seen == {
        "scene_dir": tmp_path,
        "model": "depth-model",
        "model_id": "depth-anything/DA3METRIC-LARGE",
    }


def test_configured_v2_fallback_loads_v2_small_on_cpu(monkeypatch):
    monkeypatch.setenv(
        "WORLDFORGE_DEPTH_MODEL_ID", "depth-anything/Depth-Anything-V2-Small-hf"
    )
    monkeypatch.setenv("WORLDFORGE_DEPTH_DEVICE", "cpu")
    get_settings.cache_clear()
    from reconstruction import depth as depth_module

    seen: dict[str, object] = {}

    def fake_load_model(model_id, device="cpu", **kwargs):
        seen.update(model_id=model_id, device=device, kwargs=kwargs)
        return "v2-model"

    monkeypatch.setattr(depth_module, "load_model", fake_load_model)
    monkeypatch.setattr(scenes_module, "_load_depth_model", _REAL_LOAD_DEPTH_MODEL)
    monkeypatch.setattr(scenes_module, "_DEPTH_MODEL", None)

    try:
        assert scenes_module._get_depth_model() == "v2-model"
    finally:
        get_settings.cache_clear()

    assert seen == {
        "model_id": "depth-anything/Depth-Anything-V2-Small-hf",
        "device": "cpu",
        "kwargs": {"target_long_side": 1280},
    }


def test_da3_cuda_load_failure_returns_503_without_silent_fallback(
    client, uploads_dir, monkeypatch
):
    monkeypatch.setenv(
        "WORLDFORGE_DEPTH_MODEL_ID", "depth-anything/DA3METRIC-LARGE"
    )
    monkeypatch.setenv("WORLDFORGE_DEPTH_DEVICE", "cuda")
    get_settings.cache_clear()
    from reconstruction import depth as depth_module

    calls: list[tuple[object, ...]] = []

    def failing_load_model(model_id, device="cpu", **kwargs):
        calls.append((model_id, device, kwargs))
        raise RuntimeError("CUDA unavailable")

    monkeypatch.setattr(depth_module, "load_model", failing_load_model)
    monkeypatch.setattr(scenes_module, "_load_depth_model", _REAL_LOAD_DEPTH_MODEL)
    monkeypatch.setattr(scenes_module, "_DEPTH_MODEL", None)

    try:
        response = client.post(
            "/api/scenes",
            files={"photo": ("room.png", _image_bytes("PNG"), "image/png")},
        )
    finally:
        get_settings.cache_clear()

    assert response.status_code == 503
    assert "could not be prepared" in response.json()["detail"]
    assert calls == [
        (
            "depth-anything/DA3METRIC-LARGE",
            "cuda",
            {"target_long_side": 1280},
        )
    ]
    assert not uploads_dir.exists() or not any(uploads_dir.iterdir())


def test_da3_inference_failure_returns_503_without_fallback(
    client, uploads_dir, monkeypatch
):
    monkeypatch.setenv(
        "WORLDFORGE_DEPTH_MODEL_ID", "depth-anything/DA3METRIC-LARGE"
    )
    monkeypatch.setenv("WORLDFORGE_DEPTH_DEVICE", "cuda")
    get_settings.cache_clear()
    from reconstruction import depth as depth_module

    load_calls: list[tuple[object, ...]] = []

    def fake_load_model(model_id, device="cpu", **kwargs):
        load_calls.append((model_id, device, kwargs))
        return object()

    def failing_run(scene_dir, **kwargs):
        raise RuntimeError("DA3 CUDA inference failed")

    monkeypatch.setattr(depth_module, "load_model", fake_load_model)
    monkeypatch.setattr(depth_module, "run", failing_run)
    monkeypatch.setattr(scenes_module, "_load_depth_model", _REAL_LOAD_DEPTH_MODEL)
    monkeypatch.setattr(scenes_module, "_DEPTH_MODEL", None)

    try:
        response = client.post(
            "/api/scenes",
            files={"photo": ("room.png", _image_bytes("PNG"), "image/png")},
        )
    finally:
        get_settings.cache_clear()

    assert response.status_code == 503
    assert (
        response.json()["detail"]
        == "Scene could not be prepared from this photo; try again."
    )
    assert load_calls == [
        (
            "depth-anything/DA3METRIC-LARGE",
            "cuda",
            {"target_long_side": 1280},
        )
    ]
    assert get_active_scene_id() is None
    assert not uploads_dir.exists() or not any(uploads_dir.iterdir())
