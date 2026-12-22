import hashlib
import itertools
import json
import logging
import math
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.config import get_settings
from backend.app.main import app
from backend.app.scenes import _scene_root
from reconstruction import scene as scene_mod
from reconstruction.scene import (
    build_mesh,
    build_scene,
    horizontal_fov_from_exif,
    load_depth,
)

SCENE_ID = "a" * 32


def _make_scene(
    root: Path, scene_id: str = SCENE_ID, size: tuple[int, int] = (96, 72)
) -> Path:
    scene_dir = root / scene_id
    scene_dir.mkdir(parents=True)
    Image.new("RGB", size, (100, 120, 140)).save(scene_dir / "source.png")
    width, height = size
    rows, columns = np.mgrid[0:height, 0:width]
    depth = (
        (columns / max(width - 1, 1)) * 0.6 + (rows / max(height - 1, 1)) * 0.4
    ).astype(np.float32)
    np.save(scene_dir / "depth.npy", depth)
    return scene_dir


def _build(scene_dir: Path) -> dict[str, object]:
    return build_scene(
        scene_dir, grid_long_side=16, texture_long_side=32, layers=3
    )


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


def test_build_scene_writes_gltf_beside_the_photo(tmp_path):
    scene_dir = _make_scene(tmp_path)

    descriptor = _build(scene_dir)

    out_dir = scene_dir / "scene"
    assert sorted(p.name for p in out_dir.iterdir()) == [
        "mesh.bin",
        "scene.gltf",
        "scene.json",
        "texture.png",
    ]
    assert sorted(p.name for p in scene_dir.iterdir()) == [
        "depth.npy",
        "scene",
        "source.png",
    ]
    assert descriptor["representation"] == "layered_mesh"
    assert descriptor["ready"] is True
    assert descriptor["mesh"]["vertices"] == 16 * 12
    assert descriptor["mesh"]["triangles"] == 2 * 15 * 11
    assert descriptor["mesh"]["layers"] == 3
    assert descriptor["camera"]["grid"] == [16, 12]
    assert descriptor["camera"]["position"] == [0.0, 0.0, 0.0]
    assert descriptor["camera"]["forward"] == [0.0, 0.0, -1.0]
    assert descriptor["scale"]["mode"] == "relative"
    assert json.loads((out_dir / "scene.json").read_text()) == descriptor


def test_source_photo_is_unchanged_and_hashed(tmp_path):
    scene_dir = _make_scene(tmp_path)
    original = (scene_dir / "source.png").read_bytes()

    descriptor = _build(scene_dir)

    assert (scene_dir / "source.png").read_bytes() == original
    assert descriptor["source"]["sha256"] == hashlib.sha256(original).hexdigest()


def test_gltf_matches_the_descriptor_and_buffer(tmp_path):
    scene_dir = _make_scene(tmp_path)

    descriptor = _build(scene_dir)
    out_dir = scene_dir / "scene"
    gltf = json.loads((out_dir / "scene.gltf").read_text())

    assert gltf["asset"]["version"] == "2.0"
    assert gltf["buffers"][0]["uri"] == "mesh.bin"
    assert gltf["buffers"][0]["byteLength"] == (out_dir / "mesh.bin").stat().st_size
    assert gltf["images"][0]["uri"] == "texture.png"
    assert gltf["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"] == {
        "index": 0
    }
    assert gltf["meshes"][0]["primitives"][0]["mode"] == 4
    assert gltf["accessors"][0]["count"] == descriptor["mesh"]["vertices"]
    assert gltf["accessors"][3]["count"] == descriptor["mesh"]["triangles"] * 3
    assert gltf["accessors"][0]["min"] == descriptor["mesh"]["bounds"]["min"]
    assert gltf["accessors"][0]["max"] == descriptor["mesh"]["bounds"]["max"]


def test_layers_cover_every_triangle_contiguously(tmp_path):
    descriptor = _build(_make_scene(tmp_path))

    layers = descriptor["layers"]
    assert layers[0]["triangle_start"] == 0
    assert sum(layer["triangle_count"] for layer in layers) == (
        descriptor["mesh"]["triangles"]
    )
    for previous, current in itertools.pairwise(layers):
        assert current["triangle_start"] == (
            previous["triangle_start"] + previous["triangle_count"]
        )
    assert all(layer["mean_depth_m"] is not None for layer in layers)


def test_scene_geometry_sits_in_front_of_the_camera(tmp_path):
    descriptor = _build(_make_scene(tmp_path))

    minimum = descriptor["mesh"]["bounds"]["min"]
    maximum = descriptor["mesh"]["bounds"]["max"]
    assert -6.0 <= minimum[2] < maximum[2] < 0.0
    assert minimum[0] < 0.0 < maximum[0]
    assert minimum[1] < 0.0 < maximum[1]
    assert descriptor["camera"]["focal_px"] > 0.0
    assert 0.0 < descriptor["camera"]["vertical_fov_degrees"] < 90.0


def test_mesh_winding_faces_the_camera():
    mesh = build_mesh(np.full((5, 5), 0.5, dtype=np.float32), layers=2)
    triangle = mesh["indices"][:3]
    corners = mesh["positions"][triangle]
    normal = np.cross(corners[1] - corners[0], corners[2] - corners[0])

    assert normal[2] > 0.0

    ramp = build_mesh(np.linspace(0.0, 0.05, 25, dtype=np.float32).reshape(5, 5))
    lengths = np.linalg.norm(ramp["normals"], axis=1)
    assert np.allclose(lengths, 1.0, atol=1e-5)


def test_flat_depth_gives_camera_facing_normals():
    mesh = build_mesh(np.zeros((5, 5), dtype=np.float32))

    assert np.allclose(mesh["normals"][:, 0], 0.0)
    assert np.allclose(mesh["normals"][:, 1], 0.0)
    assert np.allclose(mesh["normals"][:, 2], 1.0)
    assert np.allclose(mesh["positions"][:, 2], -1.0)


def test_build_requires_depth_and_source(tmp_path):
    missing_depth = _make_scene(tmp_path / "no-depth")
    (missing_depth / "depth.npy").unlink()
    with pytest.raises(FileNotFoundError, match="depth"):
        build_scene(missing_depth)

    missing_source = _make_scene(tmp_path / "no-source")
    (missing_source / "source.png").unlink()
    with pytest.raises(FileNotFoundError, match="source"):
        build_scene(missing_source)


def test_load_depth_normalizes_and_rejects_bad_maps(tmp_path):
    scene_dir = tmp_path / "scene"
    scene_dir.mkdir()
    np.save(scene_dir / "depth.npy", np.array([[2.0, 3.0]], dtype=np.float32))

    assert np.allclose(load_depth(scene_dir), [[0.0, 1.0]])

    np.save(scene_dir / "depth.npy", np.zeros((2, 2, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="2D"):
        load_depth(scene_dir)

    np.save(scene_dir / "depth.npy", np.array([[np.nan, 1.0]], dtype=np.float32))
    with pytest.raises(ValueError, match="non-finite"):
        load_depth(scene_dir)


def test_cli_prints_the_descriptor(tmp_path, capsys):
    scene_dir = _make_scene(tmp_path)

    assert (
        scene_mod.main(
            [
                "--scene-dir",
                str(scene_dir),
                "--grid-long-side",
                "16",
                "--texture-long-side",
                "32",
                "--layers",
                "3",
            ]
        )
        == 0
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["scene_id"] == SCENE_ID
    assert payload["mesh"]["triangles"] == 2 * 15 * 11


def test_scene_route_returns_the_descriptor(client, uploads_dir):
    scene_dir = _make_scene(uploads_dir)
    descriptor = _build(scene_dir)

    response = client.get(f"/api/scenes/{SCENE_ID}/scene")

    assert response.status_code == 200
    assert response.json() == descriptor


def test_scene_asset_route_serves_gltf_buffer_and_texture(client, uploads_dir):
    scene_dir = _make_scene(uploads_dir)
    descriptor = _build(scene_dir)

    gltf = client.get(f"/api/scenes/{SCENE_ID}/scene/scene.gltf")
    assert gltf.status_code == 200
    assert gltf.headers["content-type"].startswith("model/gltf+json")
    assert gltf.json()["asset"]["version"] == "2.0"

    buffer = client.get(f"/api/scenes/{SCENE_ID}/scene/mesh.bin")
    assert buffer.status_code == 200
    assert buffer.headers["content-type"] == "application/octet-stream"
    assert len(buffer.content) == descriptor["artifacts"]["mesh.bin"]

    texture = client.get(f"/api/scenes/{SCENE_ID}/scene/texture.png")
    assert texture.status_code == 200
    assert texture.headers["content-type"] == "image/png"
    with Image.open(BytesIO(texture.content)) as image:
        assert image.size == (32, 24)


def test_scene_routes_404_when_not_built(client):
    response = client.get(f"/api/scenes/{'b' * 32}/scene")

    assert response.status_code == 404
    assert "not built" in response.json()["detail"]
    assert (
        client.get(f"/api/scenes/{'b' * 32}/scene/scene.gltf").status_code == 404
    )


def test_scene_routes_reject_unknown_ids_and_assets(client, uploads_dir):
    _build(_make_scene(uploads_dir))

    assert client.get("/api/scenes/bad%20id/scene").status_code == 400
    assert client.get(f"/api/scenes/{'c' * 65}/scene").status_code == 400
    assert (
        client.get(f"/api/scenes/{SCENE_ID}/scene/scene.json").status_code == 404
    )
    assert (
        client.get(f"/api/scenes/{SCENE_ID}/scene/secret.txt").status_code == 404
    )

    with pytest.raises(HTTPException) as error:
        _scene_root("..", uploads_dir)
    assert error.value.status_code == 400


def _make_exif_scene(root: Path, tags: dict[int, object], size=(96, 72)) -> Path:
    scene_dir = root / SCENE_ID
    scene_dir.mkdir(parents=True)
    image = Image.new("RGB", size, (100, 120, 140))
    metadata = Image.Exif()
    for tag, value in tags.items():
        metadata[tag] = value
    image.save(scene_dir / "source.jpg", format="JPEG", exif=metadata)
    width, height = image.size
    rows, columns = np.mgrid[0:height, 0:width]
    depth = (
        (columns / max(width - 1, 1)) * 0.6 + (rows / max(height - 1, 1)) * 0.4
    ).astype(np.float32)
    np.save(scene_dir / "depth.npy", depth)
    return scene_dir


def test_horizontal_fov_from_exif_rejects_focal_length_alone():
    image = Image.new("RGB", (96, 72))
    metadata = Image.Exif()
    metadata[37386] = 50.0
    buffer = BytesIO()
    image.save(buffer, format="JPEG", exif=metadata)

    with Image.open(BytesIO(buffer.getvalue())) as loaded:
        assert horizontal_fov_from_exif(loaded) is None
    assert horizontal_fov_from_exif(image) is None


def test_build_scene_derives_fov_from_35mm_equivalent(tmp_path):
    scene_dir = _make_exif_scene(tmp_path, {37386: 4.25, 41989: 26})

    descriptor = build_scene(
        scene_dir, grid_long_side=16, texture_long_side=32, layers=3
    )

    expected = math.degrees(2.0 * math.atan(36.0 / (2.0 * 26.0)))
    grid_w, grid_h = descriptor["camera"]["grid"]
    assert descriptor["camera"]["fov_degrees"] == pytest.approx(expected)
    assert descriptor["camera"]["focal_px"] == pytest.approx(
        0.5 * grid_w / math.tan(math.radians(expected) / 2.0)
    )
    assert descriptor["camera"]["vertical_fov_degrees"] == pytest.approx(
        math.degrees(
            2.0
            * math.atan(
                math.tan(math.radians(expected) / 2.0) * grid_h / grid_w
            )
        )
    )


def test_build_scene_prefers_sensor_width_over_35mm_equivalent(tmp_path):
    scene_dir = _make_exif_scene(
        tmp_path,
        {
            37386: 4.25,
            41486: 18327.27,
            41488: 2,
            40962: 4032,
            41989: 26,
        },
    )

    descriptor = build_scene(
        scene_dir, grid_long_side=16, texture_long_side=32, layers=3
    )

    sensor_width_mm = 4032 / 18327.27 * 25.4
    expected = math.degrees(
        2.0 * math.atan(sensor_width_mm / (2.0 * 4.25))
    )
    assert descriptor["camera"]["fov_degrees"] == pytest.approx(expected)


def test_build_scene_keeps_65_degrees_without_usable_exif(tmp_path):
    descriptor = _build(_make_scene(tmp_path))

    assert descriptor["camera"]["fov_degrees"] == pytest.approx(65.0)


def test_explicit_fov_overrides_exif(tmp_path):
    scene_dir = _make_exif_scene(tmp_path, {37386: 4.25, 41989: 26})

    descriptor = build_scene(
        scene_dir,
        grid_long_side=16,
        texture_long_side=32,
        layers=3,
        fov_degrees=70.0,
    )

    assert descriptor["camera"]["fov_degrees"] == pytest.approx(70.0)
    assert descriptor["camera"]["focal_px"] == pytest.approx(
        0.5 * 16 / math.tan(math.radians(70.0) / 2.0)
    )


def test_upload_then_descriptor_carries_exif_fov(
    client, uploads_dir, fake_depth_model
):
    image = Image.new("RGB", (1024, 768), (100, 120, 140))
    metadata = Image.Exif()
    metadata[37386] = 4.25
    metadata[41989] = 26
    buffer = BytesIO()
    image.save(buffer, format="JPEG", exif=metadata)

    response = client.post(
        "/api/scenes",
        files={"photo": ("room.jpg", buffer.getvalue(), "image/jpeg")},
    )
    assert response.status_code == 200
    assert response.json()["warnings"] == []
    assert fake_depth_model.calls == [(1024, 768)]

    scene_id = response.json()["scene_id"]
    scene_dir = uploads_dir / scene_id
    descriptor = client.get(f"/api/scenes/{scene_id}/scene").json()

    expected = math.degrees(2.0 * math.atan(36.0 / (2.0 * 26.0)))
    assert descriptor["ready"] is True
    assert descriptor["camera"]["fov_degrees"] == pytest.approx(expected)
    assert (scene_dir / "depth.npy").is_file()
    assert (scene_dir / "normals.png").is_file()


def test_upload_without_usable_exif_descriptor_keeps_65_degrees(
    client, fake_depth_model
):
    image = Image.new("RGB", (1024, 768), (100, 120, 140))
    buffer = BytesIO()
    image.save(buffer, format="PNG")

    response = client.post(
        "/api/scenes",
        files={"photo": ("room.png", buffer.getvalue(), "image/png")},
    )
    assert response.status_code == 200
    assert "FOV assumed" in response.json()["warnings"][0]

    scene_id = response.json()["scene_id"]
    descriptor = client.get(f"/api/scenes/{scene_id}/scene").json()
    assert descriptor["camera"]["fov_degrees"] == pytest.approx(65.0)


def test_scene_route_does_not_log_ids_or_paths(client, uploads_dir, caplog):
    _build(_make_scene(uploads_dir))
    caplog.set_level(logging.DEBUG, logger="backend")

    assert client.get(f"/api/scenes/{SCENE_ID}/scene").status_code == 200
    assert client.get(f"/api/scenes/{SCENE_ID}/scene/scene.gltf").status_code == 200

    messages = [
        record.getMessage()
        for record in caplog.records
        if record.name.startswith("backend")
    ]
    assert all(
        SCENE_ID not in message and str(uploads_dir) not in message
        for message in messages
    )
