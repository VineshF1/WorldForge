import asyncio
import math
import threading
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from aiortc.mediastreams import MediaStreamError
from fastapi.testclient import TestClient
from PIL import Image

import backend.app.render as render_module
from backend.app.actions import ActionQueue
from backend.app.active_scene import get_active_scene_id, set_active_scene
from backend.app.config import get_settings
from backend.app.hole_mask import pixel_hole_mask
from backend.app.main import app
from backend.app.refinement import PENDING_LABEL, RefinedFrame
from backend.app.render import (
    FPS,
    HEIGHT,
    MOVE_STEP_M,
    TURN_DEGREES,
    WIDTH,
    CameraPose,
    ObservedGeometryTrack,
    SceneGeometry,
    SceneVideoTrack,
    build_scene_track,
)
from backend.app.signaling import video_track_for
from backend.app.tracks import DummyVideoTrack
from reconstruction.scene import build_scene

SCENE_ID = "b" * 32
VIDEO_SDP = "v=0\r\nm=video 9 UDP/TLS/RTP/SAVPF 96\r\n"
DATACHANNEL_SDP = (
    "v=0\r\nm=application 9 UDP/DTLS/SCTP webrtc-datachannel\r\n"
)


def _build_scene_dir(root: Path, scene_id: str = SCENE_ID) -> Path:
    scene_dir = root / scene_id
    scene_dir.mkdir(parents=True)
    image = Image.new("RGB", (96, 72), (8, 8, 8))
    for x in range(44, 52):
        for y in range(72):
            image.putpixel((x, y), (250, 250, 250))
    image.save(scene_dir / "source.png")
    width, height = image.size
    rows, columns = np.mgrid[0:height, 0:width]
    depth = (
        (columns / max(width - 1, 1)) * 0.25
        + (rows / max(height - 1, 1)) * 0.15
    ).astype(np.float32)
    np.save(scene_dir / "depth.npy", depth)
    build_scene(scene_dir, grid_long_side=16, texture_long_side=32, layers=3)
    return scene_dir


@pytest.fixture()
def built_scene(tmp_path):
    return _build_scene_dir(tmp_path)


def _centroid_x(frame: np.ndarray) -> float:
    luminance = frame.astype(np.float32).mean(axis=2)
    brightness = np.clip(luminance - luminance.min() - 80.0, 0.0, None)
    total = brightness.sum()
    assert total > 0, "marker not visible in rendered frame"
    columns = np.arange(frame.shape[1], dtype=np.float32)
    return float((brightness.sum(axis=0) * columns).sum() / total)


def test_move_forward_backward_uses_view_direction_and_step():
    pose = CameraPose()
    assert pose.apply("MOVE_FORWARD") is None
    assert pose.position == pytest.approx((0.0, 0.0, -MOVE_STEP_M))
    assert pose.apply("MOVE_BACKWARD") is None
    assert pose.position == pytest.approx((0.0, 0.0, 0.0))

    pose.apply("TURN_LEFT")
    pose.apply("MOVE_FORWARD")
    yaw = math.radians(TURN_DEGREES)
    assert pose.position == pytest.approx(
        (-math.sin(yaw) * MOVE_STEP_M, 0.0, -math.cos(yaw) * MOVE_STEP_M)
    )


def test_turns_are_thirty_degrees_and_twelve_turns_return_to_start():
    pose = CameraPose()
    pose.apply("TURN_LEFT")
    assert pose.yaw_degrees == pytest.approx(30.0)
    pose.apply("TURN_RIGHT")
    pose.apply("TURN_RIGHT")
    assert pose.yaw_degrees == pytest.approx(-30.0)

    left_turns = CameraPose()
    for _ in range(12):
        left_turns.apply("TURN_LEFT")
    assert left_turns.yaw_degrees == pytest.approx(0.0)

    right_turns = CameraPose()
    for _ in range(12):
        right_turns.apply("TURN_RIGHT")
    assert right_turns.yaw_degrees == pytest.approx(0.0)


def test_none_stop_and_pick_hold_the_pose_and_pick_is_labelled_imagined():
    pose = CameraPose(x=1.0, z=-2.0, yaw_degrees=30.0)
    before = (pose.position, pose.yaw_degrees)

    assert pose.apply("NONE") is None
    assert pose.apply("STOP") is None
    label = pose.apply("PICK_OBJECT")

    assert (pose.position, pose.yaw_degrees) == before
    assert label is not None
    assert "imagined" in label
    assert "no object state persisted" in label


def test_reset_returns_to_shot_pose():
    pose = CameraPose()
    pose.apply("TURN_LEFT")
    pose.apply("MOVE_FORWARD")
    pose.apply("TURN_LEFT")
    pose.apply("MOVE_FORWARD")

    pose.apply("RESET")

    assert pose.position == pytest.approx((0.0, 0.0, 0.0))
    assert pose.yaw_degrees == pytest.approx(0.0)


def test_turn_left_moves_the_view_right_and_turn_right_moves_it_left(built_scene):
    geometry = SceneGeometry.load(built_scene / "scene")
    base = geometry.render(CameraPose())
    # Half a step keeps the centred marker inside the square frame; the pose
    # tests cover the full 30 degree turn.
    half_turn = TURN_DEGREES / 2
    left = geometry.render(CameraPose(yaw_degrees=half_turn))
    right = geometry.render(CameraPose(yaw_degrees=-half_turn))

    assert _centroid_x(left) > _centroid_x(base) + 10
    assert _centroid_x(right) < _centroid_x(base) - 10


def test_project_moves_a_forward_point_right_on_turn_left(built_scene):
    geometry = SceneGeometry.load(built_scene / "scene")
    base = geometry.project(CameraPose(), WIDTH, HEIGHT)
    assert (base[:, 2] > 0).any()
    nearest = int(np.argmin(np.abs(base[:, 0] - (WIDTH - 1) / 2)))
    left = geometry.project(CameraPose(yaw_degrees=TURN_DEGREES), WIDTH, HEIGHT)
    right = geometry.project(CameraPose(yaw_degrees=-TURN_DEGREES), WIDTH, HEIGHT)

    assert left[nearest, 0] > base[nearest, 0]
    assert right[nearest, 0] < base[nearest, 0]


def test_scene_render_is_512_square_and_not_blank(built_scene):
    geometry = SceneGeometry.load(built_scene / "scene")
    frame = geometry.render(CameraPose())

    assert frame.shape == (HEIGHT, WIDTH, 3)
    assert frame.dtype == np.uint8
    assert (WIDTH, HEIGHT, FPS) == (512, 512, 10)
    assert frame.std() > 1.0


def test_splat_radius_grows_with_forward_move_to_cover_gaps(tmp_path):
    scene_dir = tmp_path / ("f" * 32)
    scene_dir.mkdir(parents=True)
    Image.new("RGB", (96, 72), (40, 120, 200)).save(scene_dir / "source.png")
    np.save(scene_dir / "depth.npy", np.zeros((72, 96), dtype=np.float32))
    build_scene(scene_dir)
    geometry = SceneGeometry.load(scene_dir / "scene")

    moved_pose = CameraPose()
    moved_pose.apply("MOVE_FORWARD")
    moved_pose.apply("MOVE_FORWARD")
    start_radii = geometry._splat_radii(
        geometry.project(CameraPose(), WIDTH, HEIGHT), WIDTH, HEIGHT
    )
    moved_radii = geometry._splat_radii(
        geometry.project(moved_pose, WIDTH, HEIGHT), WIDTH, HEIGHT
    )
    start = geometry.render(CameraPose())
    moved = geometry.render(moved_pose)
    background = np.array((12, 13, 14), dtype=np.uint8)

    assert (moved_radii > start_radii).all()
    assert np.all(start == background, axis=2).mean() < 0.005
    assert np.all(moved == background, axis=2).mean() < 0.005


def test_track_frame_size_pts_and_pacing(built_scene):
    geometry = SceneGeometry.load(built_scene / "scene")
    track = SceneVideoTrack(geometry, ActionQueue())

    async def two_frames():
        started = time.monotonic()
        first = await track.recv()
        second = await track.recv()
        return first, second, time.monotonic() - started

    first, second, span = asyncio.run(two_frames())

    assert (first.width, first.height) == (WIDTH, HEIGHT)
    assert first.time_base == Fraction(1, FPS)
    assert (first.pts, second.pts) == (0, 1)
    assert 0.09 <= span < 1.0


def test_track_applies_queued_actions_once_per_frame(built_scene):
    geometry = SceneGeometry.load(built_scene / "scene")
    queue = ActionQueue()
    track = SceneVideoTrack(geometry, queue, width=96, height=96, fps=1000)

    async def step():
        return await track.recv()

    asyncio.run(step())
    assert track.camera_pose.position == pytest.approx((0.0, 0.0, 0.0))

    queue.submit("MOVE_FORWARD", 1)
    asyncio.run(step())
    assert track.camera_pose.z == pytest.approx(-MOVE_STEP_M)

    queue.submit("TURN_LEFT", 2)
    asyncio.run(step())
    assert track.camera_pose.yaw_degrees == pytest.approx(TURN_DEGREES)

    queue.submit("PICK_OBJECT", 3)
    unsigned = (track.camera_pose.position, track.camera_pose.yaw_degrees)
    asyncio.run(step())
    assert (track.camera_pose.position, track.camera_pose.yaw_degrees) == unsigned
    assert track.imagined_picks == 1
    assert track.last_label is not None
    assert "imagined" in track.last_label

    queue.submit("MOVE_FORWARD", 4)
    queue.submit("STOP", 5)
    asyncio.run(step())
    assert track.camera_pose.z == pytest.approx(-MOVE_STEP_M)

    queue.submit("RESET", 6)
    asyncio.run(step())
    assert track.camera_pose.position == pytest.approx((0.0, 0.0, 0.0))
    assert track.camera_pose.yaw_degrees == pytest.approx(0.0)


class _GeneratedFillRefiner:
    """Paint holes with a sentinel so generated pixels cannot be missed."""

    def __init__(self) -> None:
        self.sentinel = np.array([255, 0, 255], dtype=np.uint8)
        self.refine_calls = 0

    def _metadata(self, action, holes, *, filled, reason):
        return {
            "action": action,
            "generated": {
                "label": PENDING_LABEL if not filled else "generated sentinel",
                "filled": filled,
                "reason": reason,
                "pixel_fraction": float(holes.mean()),
                "latent_fraction": float(holes.mean()),
                "bbox": None,
                "latent_cells": 0,
                "detail": None,
            },
            "num_inference_steps": 1,
            "sampler": "ddim",
        }

    def quick_result(self, rendered_rgb, action, *, pixel_mask=None):
        holes = pixel_hole_mask(rendered_rgb)
        return RefinedFrame(
            frame=rendered_rgb.copy(),
            pixel_hole_mask=holes,
            latent_hole_mask=holes.copy(),
            generated_mask=np.zeros_like(holes),
            metadata=self._metadata(
                action,
                holes,
                filled=False,
                reason="mask_empty" if not holes.any() else "refining",
            ),
        )

    def refine(self, rendered_rgb, action, *, pixel_mask=None):
        self.refine_calls += 1
        holes = pixel_hole_mask(rendered_rgb)
        frame = rendered_rgb.copy()
        frame[holes] = self.sentinel
        return RefinedFrame(
            frame=frame,
            pixel_hole_mask=holes,
            latent_hole_mask=holes.copy(),
            generated_mask=holes.copy(),
            metadata=self._metadata(
                action, holes, filled=True, reason="refined"
            ),
        )

    def failure_result(self, rendered_rgb, action, detail, *, pixel_mask=None):
        return self.quick_result(rendered_rgb, action)


def _plane_geometry(n: int = 48, extent: float = 1.8, depth: float = -2.0):
    lin = np.linspace(-extent, extent, n, dtype=np.float32)
    yy, xx = np.meshgrid(lin, lin, indexing="ij")
    positions = np.stack(
        [xx.ravel(), yy.ravel(), np.full(n * n, depth, dtype=np.float32)],
        axis=1,
    )
    colors = np.tile(np.array([220, 180, 140], dtype=np.uint8), (n * n, 1))
    return SceneGeometry(positions, colors, 60.0, grid=(n, n))


def test_observed_track_matches_geometry_and_mirrors_actions():
    geometry = _plane_geometry()
    queue = ActionQueue()
    refiner = _GeneratedFillRefiner()
    primary = SceneVideoTrack(
        geometry, queue, width=96, height=64, fps=1000, refiner=refiner
    )
    observed = primary.build_observed_track()
    assert isinstance(observed, ObservedGeometryTrack)

    async def grab(track):
        frame = await track.recv()
        return frame, np.asarray(frame.to_image())

    async def scenario():
        try:
            primary_frame, _ = await grab(primary)
            observed_frame, observed_arr = await grab(observed)
            assert (observed_frame.width, observed_frame.height) == (96, 64)
            assert observed_frame.time_base == Fraction(1, 1000)
            assert observed_frame.pts == primary_frame.pts == 0
            assert np.array_equal(
                observed_arr, geometry.render(primary.camera_pose, 96, 64)
            )

            queue.submit("MOVE_FORWARD", 1)
            await grab(primary)
            assert primary.camera_pose.z == pytest.approx(-MOVE_STEP_M)
            queue.submit("TURN_LEFT", 2)
            await grab(primary)
            assert primary.camera_pose.yaw_degrees == pytest.approx(
                TURN_DEGREES
            )
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if (
                    primary.last_metadata is not None
                    and primary.last_metadata["generated"]["reason"] == "refined"
                ):
                    break
                await grab(primary)
                await asyncio.sleep(0.01)
            assert refiner.refine_calls == 1
            assert queue.next() is None
            raw = geometry.render(primary.camera_pose, 96, 64)
            holes = pixel_hole_mask(raw)
            assert holes.any()
            refined = primary.last_refinement.frame
            assert np.all(refined[holes] == refiner.sentinel)
            assert not np.array_equal(refined, raw)

            _, observed_arr = await grab(observed)
            assert np.array_equal(observed_arr, raw)
            assert not np.any(
                np.all(observed_arr == refiner.sentinel, axis=-1)
            )
            assert refiner.refine_calls == 1

            queue.submit("RESET", 3)
            await grab(primary)
            _, observed_arr = await grab(observed)
            assert primary.camera_pose.position == pytest.approx((0.0, 0.0, 0.0))
            assert primary.camera_pose.yaw_degrees == pytest.approx(0.0)
            assert np.array_equal(
                observed_arr, geometry.render(CameraPose(), 96, 64)
            )
            assert queue.next() is None
        finally:
            observed.stop()
            primary.stop()

        with pytest.raises(MediaStreamError):
            await observed.recv()
        with pytest.raises(MediaStreamError):
            await primary.recv()

    asyncio.run(scenario())


class _BlockingFillRefiner(_GeneratedFillRefiner):
    def __init__(self) -> None:
        super().__init__()
        self.started = threading.Event()
        self.release = threading.Event()

    def refine(self, rendered_rgb, action, *, pixel_mask=None):
        self.started.set()
        assert self.release.wait(5.0)
        return super().refine(rendered_rgb, action, pixel_mask=pixel_mask)


def test_reset_discards_in_flight_refinement_result():
    geometry = _plane_geometry()
    queue = ActionQueue()
    refiner = _BlockingFillRefiner()
    track = SceneVideoTrack(
        geometry, queue, width=64, height=64, fps=1000, refiner=refiner
    )
    try:
        asyncio.run(track.recv())
        queue.submit("TURN_LEFT", 1)
        asyncio.run(track.recv())
        assert refiner.started.wait(5.0)
        assert track._worker_active

        queue.submit("RESET", 2)
        asyncio.run(track.recv())
        assert track.camera_pose.yaw_degrees == pytest.approx(0.0)
        refiner.release.set()

        deadline = time.monotonic() + 5.0
        while track._worker_active and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not track._worker_active
        assert track._completed_results == {}
        assert track._pending_job is None
    finally:
        refiner.release.set()
        track.stop()


def test_post_reset_refinement_job_is_adopted_not_dropped():
    geometry = _plane_geometry()
    queue = ActionQueue()
    refiner = _BlockingFillRefiner()
    track = SceneVideoTrack(
        geometry, queue, width=64, height=64, fps=1000, refiner=refiner
    )
    try:
        asyncio.run(track.recv())
        queue.submit("TURN_LEFT", 1)
        asyncio.run(track.recv())
        assert refiner.started.wait(5.0)

        queue.submit("RESET", 2)
        asyncio.run(track.recv())
        queue.submit("TURN_LEFT", 3)
        asyncio.run(track.recv())
        assert track._pending_job is not None

        refiner.release.set()
        deadline = time.monotonic() + 5.0
        while (
            (track._worker_active or not track._completed_results)
            and time.monotonic() < deadline
        ):
            time.sleep(0.01)

        assert not track._worker_active
        assert refiner.refine_calls == 2
        assert len(track._completed_results) == 1
        assert next(iter(track._completed_results)) == (
            0.0,
            0.0,
            0.0,
            TURN_DEGREES,
            "TURN_LEFT",
        )
        asyncio.run(track.recv())
        assert track.last_metadata["generated"]["reason"] == "refined"
    finally:
        refiner.release.set()
        track.stop()


def test_observed_track_stops_when_primary_stops():
    geometry = _plane_geometry()
    primary = SceneVideoTrack(
        geometry, ActionQueue(), width=32, height=32, fps=1000
    )
    observed = primary.build_observed_track()
    primary.stop()
    assert observed.stopped
    with pytest.raises(MediaStreamError):
        asyncio.run(observed.recv())


def test_scene_track_is_used_when_active_and_dummy_falls_back(tmp_path, built_scene):
    uploads_dir = built_scene.parent

    assert isinstance(video_track_for(VIDEO_SDP, ActionQueue(), uploads_dir),
                      DummyVideoTrack)
    assert video_track_for(DATACHANNEL_SDP, ActionQueue(), uploads_dir) is None

    set_active_scene(SCENE_ID)
    scene_track = video_track_for(VIDEO_SDP, ActionQueue(), uploads_dir)
    assert isinstance(scene_track, SceneVideoTrack)

    set_active_scene("c" * 32)
    assert isinstance(video_track_for(VIDEO_SDP, ActionQueue(), uploads_dir),
                      DummyVideoTrack)


def test_build_scene_track_returns_none_for_missing_scene(tmp_path):
    assert build_scene_track(None, tmp_path, ActionQueue()) is None
    assert build_scene_track("d" * 32, tmp_path, ActionQueue()) is None


def test_build_scene_track_passes_configured_dit_settings_to_refiner(
    tmp_path, monkeypatch
):
    _build_scene_dir(tmp_path)
    monkeypatch.setenv("WORLDFORGE_NUM_INFERENCE_STEPS", "3")
    monkeypatch.setenv("WORLDFORGE_HISTORY_NOISE_STD", "0.05")
    monkeypatch.setenv("WORLDFORGE_REFINEMENT_SAMPLER", "consistency")
    monkeypatch.delenv("WORLDFORGE_DIT_CHECKPOINT", raising=False)
    get_settings.cache_clear()
    captured: dict[str, object] = {}

    class SpyRefiner:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(render_module, "HoleRefiner", SpyRefiner)
    try:
        track = build_scene_track(SCENE_ID, tmp_path, ActionQueue())
    finally:
        get_settings.cache_clear()

    assert track is not None
    assert captured == {
        "checkpoint_path": None,
        "num_inference_steps": 3,
        "history_noise_std": 0.05,
        "sampler": "consistency",
    }


def test_live_scene_track_reports_configured_steps_in_frame_metadata(
    tmp_path, monkeypatch
):
    _build_scene_dir(tmp_path)
    monkeypatch.setenv("WORLDFORGE_NUM_INFERENCE_STEPS", "3")
    monkeypatch.setenv("WORLDFORGE_HISTORY_NOISE_STD", "0.0")
    monkeypatch.delenv("WORLDFORGE_DIT_CHECKPOINT", raising=False)
    get_settings.cache_clear()
    try:
        track = build_scene_track(SCENE_ID, tmp_path, ActionQueue())
        assert track is not None
        asyncio.run(track.recv())
        track.stop()
    finally:
        get_settings.cache_clear()

    assert track.last_metadata is not None
    assert track.last_metadata["num_inference_steps"] == 3
    # ``auto`` stays unresolved until a model is loaded; never fabricate ddim.
    assert track.last_metadata["sampler"] is None
    assert "history_noise_std" not in track.last_metadata


@pytest.fixture()
def uploads_dir(tmp_path, monkeypatch):
    directory = tmp_path / "uploads"
    monkeypatch.setenv("WORLDFORGE_UPLOADS_DIR", str(directory))
    get_settings.cache_clear()
    yield directory
    get_settings.cache_clear()


def test_scene_descriptor_fetch_activates_the_renderer_scene(uploads_dir):
    _build_scene_dir(uploads_dir, SCENE_ID)
    client = TestClient(app)

    response = client.get(f"/api/scenes/{SCENE_ID}/scene")

    assert response.status_code == 200
    assert get_active_scene_id() == SCENE_ID


def test_missing_scene_does_not_activate_the_renderer(uploads_dir):
    client = TestClient(app)

    response = client.get(f"/api/scenes/{'e' * 32}/scene")

    assert response.status_code == 404
    assert get_active_scene_id() is None
