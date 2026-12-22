"""Day 13 tests: upload -> depth -> scene -> active track -> cleanup flow."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from aiortc.mediastreams import MediaStreamError
from fastapi.testclient import TestClient
from PIL import Image

import backend.app.scenes as scenes_module
from backend.app import signaling
from backend.app.actions import ActionQueue
from backend.app.active_scene import get_active_scene_id, set_active_scene
from backend.app.config import get_settings
from backend.app.main import app
from backend.app.refinement import MODEL_UNAVAILABLE_LABEL, HoleRefiner
from backend.app.render import TURN_DEGREES, SceneVideoTrack
from backend.app.scene_storage import delete_scene_uploads, scene_upload_dir
from backend.app.signaling import _release_track, video_track_for
from reconstruction.scene import build_scene

VIDEO_SDP = "v=0\r\nm=video 9 UDP/TLS/RTP/SAVPF 96\r\n"
SCENE_ID = "a" * 32


def _photo_bytes(size: tuple[int, int] = (1024, 768)) -> bytes:
    image = Image.new("RGB", size, (120, 135, 150))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _upload(client: TestClient, payload: bytes | None = None) -> dict[str, object]:
    response = client.post(
        "/api/scenes",
        files={"photo": ("room.png", payload or _photo_bytes(), "image/png")},
    )
    assert response.status_code == 200, response.text
    return response.json()


def _build_scene_dir(root: Path, scene_id: str = SCENE_ID) -> Path:
    scene_dir = root / scene_id
    scene_dir.mkdir(parents=True)
    Image.new("RGB", (96, 72), (80, 110, 140)).save(scene_dir / "source.png")
    rows, columns = np.mgrid[0:72, 0:96]
    depth = (
        (columns / 95) * 0.6 + (rows / 71) * 0.4
    ).astype(np.float32)
    np.save(scene_dir / "depth.npy", depth)
    build_scene(scene_dir, grid_long_side=16, texture_long_side=32, layers=3)
    return scene_dir


@pytest.fixture()
def uploads_dir(tmp_path, monkeypatch):
    directory = tmp_path / "uploads"
    monkeypatch.setenv("WORLDFORGE_UPLOADS_DIR", str(directory))
    monkeypatch.delenv("WORLDFORGE_DIT_CHECKPOINT", raising=False)
    get_settings.cache_clear()
    yield directory
    get_settings.cache_clear()


@pytest.fixture()
def client(uploads_dir):
    return TestClient(app)


def test_upload_runs_depth_then_builds_scene_and_activates_track(
    client, uploads_dir, fake_depth_model
):
    payload = _photo_bytes()

    body = _upload(client, payload)

    scene_id = str(body["scene_id"])
    assert set(body) == {"scene_id", "width", "height", "warnings"}
    assert fake_depth_model.calls == [(1024, 768)]
    scene_dir = uploads_dir / scene_id
    assert (scene_dir / "source.png").read_bytes() == payload
    assert (scene_dir / "depth.npy").is_file()
    assert (scene_dir / "depth.png").is_file()
    assert (scene_dir / "normals.png").is_file()
    depth = np.load(scene_dir / "depth.npy")
    assert depth.shape == (768, 1024)
    assert depth.min() == pytest.approx(0.0)
    assert depth.max() == pytest.approx(1.0, abs=1e-6)

    descriptor = json.loads((scene_dir / "scene" / "scene.json").read_text())
    assert descriptor["scene_id"] == scene_id
    assert descriptor["ready"] is True
    assert descriptor["representation"] == "layered_mesh"
    assert descriptor["source"]["width"] == 1024
    assert descriptor["source"]["height"] == 768
    assert descriptor["mesh"]["vertices"] > 0
    assert descriptor["mesh"]["triangles"] > 0

    # The upload itself activates the renderer scene, before any descriptor GET.
    assert get_active_scene_id() == scene_id
    fetched = client.get(f"/api/scenes/{scene_id}/scene")
    assert fetched.status_code == 200
    assert fetched.json() == descriptor

    queue = ActionQueue()
    track = video_track_for(VIDEO_SDP, queue, uploads_dir)
    assert isinstance(track, SceneVideoTrack)
    assert track.scene_id == scene_id
    assert track.uploads_dir == uploads_dir
    messages: list[dict[str, object]] = []
    track.set_frame_callback(messages.append)

    asyncio.run(track.recv())
    queue.submit("TURN_LEFT", 1)
    asyncio.run(track.recv())

    assert track.camera_pose.yaw_degrees == pytest.approx(TURN_DEGREES)
    assert track.last_metadata is not None
    assert track.last_metadata["type"] == "frame"
    assert track.last_metadata["action"] == "TURN_LEFT"
    generated = track.last_metadata["generated"]
    assert isinstance(generated, dict)
    assert generated["reason"] == "model_unavailable"
    assert generated["label"] == MODEL_UNAVAILABLE_LABEL
    assert generated["pixel_fraction"] > 0.0
    assert messages[-1] == track.last_metadata

    # RESET returns the camera to the shot pose without deleting the scene;
    # session cleanup happens on disconnect/DELETE.
    queue.submit("RESET", 2)
    asyncio.run(track.recv())
    assert track.camera_pose.position == pytest.approx((0.0, 0.0, 0.0))
    assert track.camera_pose.yaw_degrees == pytest.approx(0.0)
    assert scene_dir.exists()
    assert get_active_scene_id() == scene_id
    track.stop()


def test_depth_model_is_loaded_once_and_reused(
    client, uploads_dir, monkeypatch, fake_depth_model
):
    loads: list[int] = []
    model = fake_depth_model
    monkeypatch.setattr(scenes_module, "_DEPTH_MODEL", None)

    def load_once():
        loads.append(1)
        return model

    monkeypatch.setattr(scenes_module, "_load_depth_model", load_once)

    first = _upload(client)
    second = _upload(client)

    assert first["scene_id"] != second["scene_id"]
    assert len(loads) == 1
    assert model.calls == [(1024, 768), (1024, 768)]
    assert (uploads_dir / str(first["scene_id"]) / "scene" / "scene.json").is_file()
    assert (uploads_dir / str(second["scene_id"]) / "scene" / "scene.json").is_file()


def test_missing_depth_dependencies_clean_up_upload(
    client, uploads_dir, monkeypatch, caplog
):
    def missing():
        raise ModuleNotFoundError("No module named 'transformers'")

    monkeypatch.setattr(scenes_module, "_DEPTH_MODEL", None)
    monkeypatch.setattr(scenes_module, "_load_depth_model", missing)

    response = client.post(
        "/api/scenes",
        files={"photo": ("room.png", _photo_bytes(), "image/png")},
    )

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert "depth model dependencies" in detail
    assert "transformers" not in detail
    assert not uploads_dir.exists() or not any(uploads_dir.iterdir())
    assert get_active_scene_id() is None
    assert str(uploads_dir) not in caplog.text


def test_failed_build_removes_new_upload_and_keeps_previous_scene(
    client, uploads_dir, fake_depth_model, monkeypatch
):
    first = _upload(client)
    first_id = str(first["scene_id"])
    first_dir = uploads_dir / first_id
    assert get_active_scene_id() == first_id

    def broken_build(scene_dir, **kwargs):
        raise RuntimeError("build failed after depth")

    monkeypatch.setattr(
        "reconstruction.scene.build_scene", broken_build
    )
    response = client.post(
        "/api/scenes",
        files={"photo": ("room.png", _photo_bytes(), "image/png")},
    )

    assert response.status_code == 503
    assert "could not be prepared" in response.json()["detail"]
    assert sorted(path.name for path in uploads_dir.iterdir()) == [first_id]
    assert first_dir.is_dir()
    assert get_active_scene_id() == first_id


def test_delete_scene_removes_only_that_upload_and_clears_active(
    client, uploads_dir, fake_depth_model
):
    first_id = str(_upload(client)["scene_id"])
    second_id = str(_upload(client)["scene_id"])
    assert get_active_scene_id() == second_id

    response = client.delete(f"/api/scenes/{second_id}")

    assert response.status_code == 204
    assert not (uploads_dir / second_id).exists()
    assert (uploads_dir / first_id).is_dir()
    assert get_active_scene_id() is None
    assert client.delete(f"/api/scenes/{second_id}").status_code == 404

    assert client.get(f"/api/scenes/{first_id}/scene").status_code == 200
    assert get_active_scene_id() == first_id
    assert client.delete(f"/api/scenes/{first_id}").status_code == 204
    assert get_active_scene_id() is None
    assert not (uploads_dir / first_id).exists()


def test_delete_scene_rejects_invalid_ids(client, uploads_dir):
    assert client.delete("/api/scenes/bad%20id").status_code == 400
    assert client.delete(f"/api/scenes/{'c' * 65}").status_code == 400
    assert client.delete(f"/api/scenes/{'d' * 32}").status_code == 404


def test_scene_storage_rejects_paths_outside_uploads(tmp_path):
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep", encoding="utf-8")

    assert scene_upload_dir("..", uploads) is None
    assert scene_upload_dir("../outside", uploads) is None
    assert scene_upload_dir("a/b", uploads) is None
    assert scene_upload_dir("", uploads) is None
    assert delete_scene_uploads("..", uploads) is False
    assert delete_scene_uploads("../outside", uploads) is False
    assert (outside / "keep.txt").read_text(encoding="utf-8") == "keep"

    target = uploads / ("e" * 32)
    target.mkdir()
    assert scene_upload_dir("e" * 32, uploads) == target.resolve()
    assert delete_scene_uploads("e" * 32, uploads) is True
    assert not target.exists()
    assert delete_scene_uploads("e" * 32, uploads) is False


def test_disconnect_release_stops_track_and_deletes_temp_upload(tmp_path):
    scene_id = "f" * 32
    scene_dir = _build_scene_dir(tmp_path, scene_id)
    set_active_scene(scene_id)
    track = video_track_for(VIDEO_SDP, ActionQueue(), tmp_path)
    assert isinstance(track, SceneVideoTrack)

    _release_track(track, cleanup_session=True)

    assert get_active_scene_id() is None
    assert not scene_dir.exists()
    with pytest.raises(MediaStreamError):
        asyncio.run(track.recv())


def test_release_keeps_shared_scene_until_last_track_closes(tmp_path):
    scene_id = "1" * 32
    scene_dir = _build_scene_dir(tmp_path, scene_id)
    set_active_scene(scene_id)
    first = video_track_for(VIDEO_SDP, ActionQueue(), tmp_path)
    second = video_track_for(VIDEO_SDP, ActionQueue(), tmp_path)
    assert isinstance(first, SceneVideoTrack)
    assert isinstance(second, SceneVideoTrack)
    signaling._scene_tracks.update({first, second})

    _release_track(first, cleanup_session=True)
    assert scene_dir.exists()
    assert get_active_scene_id() == scene_id

    _release_track(second, cleanup_session=True)
    assert not scene_dir.exists()
    assert get_active_scene_id() is None


def test_failed_negotiation_release_keeps_scene_session(tmp_path):
    scene_id = "2" * 32
    scene_dir = _build_scene_dir(tmp_path, scene_id)
    set_active_scene(scene_id)
    track = video_track_for(VIDEO_SDP, ActionQueue(), tmp_path)
    assert isinstance(track, SceneVideoTrack)
    signaling._scene_tracks.add(track)

    _release_track(track, cleanup_session=False)

    assert scene_dir.exists()
    assert get_active_scene_id() == scene_id
    assert signaling._scene_tracks == set()


def test_delete_scene_stops_registered_scene_track(
    client, uploads_dir, fake_depth_model
):
    scene_id = str(_upload(client)["scene_id"])
    set_active_scene(scene_id)
    track = video_track_for(VIDEO_SDP, ActionQueue(), uploads_dir)
    assert isinstance(track, SceneVideoTrack)
    signaling._scene_tracks.add(track)

    assert client.delete(f"/api/scenes/{scene_id}").status_code == 204

    assert signaling._scene_tracks == set()
    assert get_active_scene_id() is None
    with pytest.raises(MediaStreamError):
        asyncio.run(track.recv())


def test_stop_drops_pending_refinement_and_callback(tmp_path):
    class BlockingRefiner:
        def __init__(self, base: HoleRefiner) -> None:
            self.base = base
            self.started = threading.Event()
            self.release = threading.Event()
            self.refine_calls = 0

        def quick_result(self, rendered, action, **kwargs):
            return self.base.quick_result(rendered, action, **kwargs)

        def failure_result(self, rendered, action, detail, **kwargs):
            return self.base.failure_result(rendered, action, detail, **kwargs)

        def refine(self, rendered, action, **kwargs):
            self.refine_calls += 1
            self.started.set()
            self.release.wait(5)
            return self.base.refine(rendered, action, **kwargs)

    base = HoleRefiner(checkpoint_path=tmp_path / "missing.pt")
    refiner = BlockingRefiner(base)
    positions = np.array([[0.0, 0.0, -2.0]], dtype=np.float32)
    colors = np.array([[180, 160, 140]], dtype=np.uint8)
    from backend.app.render import SceneGeometry

    geometry = SceneGeometry(positions, colors, 60.0)
    track = SceneVideoTrack(geometry, ActionQueue(), refiner=refiner)
    messages: list[object] = []
    track.set_frame_callback(messages.append)
    rendered = np.full((32, 32, 3), 80, dtype=np.uint8)
    rendered[:, 16:] = np.array([12, 13, 14], dtype=np.uint8)
    first_key = (0.0, 0.0, 0.0, 30.0, "TURN_LEFT")
    second_key = (0.0, 0.0, 0.0, -30.0, "TURN_RIGHT")

    assert track._request_refinement(first_key, rendered, "TURN_LEFT") is None
    assert refiner.started.wait(2.0)
    assert track._request_refinement(second_key, rendered, "TURN_RIGHT") is None
    assert track._pending_job is not None

    track.stop()
    refiner.release.set()
    deadline = time.monotonic() + 2.0
    while track._worker_active and time.monotonic() < deadline:
        time.sleep(0.01)

    assert not track._worker_active
    assert refiner.refine_calls == 1
    assert track._pending_job is None
    assert track._completed_results == {}
    assert track._request_refinement(first_key, rendered, "TURN_LEFT") is None
    assert refiner.refine_calls == 1
    with pytest.raises(MediaStreamError):
        asyncio.run(track.recv())
