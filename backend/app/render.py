"""CPU scene renderer and action-driven camera for the WebRTC video track.

The Day 10 scene is a textured heightfield in camera space: 19.2k vertices and
37.8k triangles at the default grid. A NumPy triangle rasteriser measured about
26 s for one 512x512 frame, far outside the 100 ms budget for 10 FPS. Splatting
the vertices as round points measured about 32 ms per frame, so that is what
this module does. Splat radius follows the projected grid spacing, so moving
forward widens nearby points instead of opening gaps between them. Depth is
sorted far to near, which gives point occlusion without a per-pixel z-buffer.

The headless geometry classes live in :mod:`backend.app.scene_geometry` and are
re-exported here unchanged so the WebRTC track and Agent API share one
authoritative Python renderer.

Camera: pinhole at ``CameraPose.position``, -Z forward, +Y up, positive yaw to
the left. Actions use the frozen contract steps: 0.25 m per move, 30 degrees per
turn. ``PICK_OBJECT`` has no physics; it is counted as an imagined label and
never changes object state.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

import numpy as np
from aiortc import VideoStreamTrack
from aiortc.mediastreams import MediaStreamError
from av import VideoFrame
from PIL import Image

from .actions import CAMERA_ACTIONS, ActionQueue
from .refinement import HoleRefiner, RefinedFrame, frame_metadata_message
from .scene_geometry import (
    FPS,
    HEIGHT,
    MAX_SPLAT_RADIUS,
    MIN_DEPTH_M,
    MOVE_STEP_M,
    SPLAT_COVERAGE,
    SPLAT_DEPTH_RATIO,
    SPLAT_RADIUS,
    TURN_DEGREES,
    WIDTH,
    CameraPose,
    SceneGeometry,
)

__all__ = [
    "FPS",
    "HEIGHT",
    "MAX_SPLAT_RADIUS",
    "MIN_DEPTH_M",
    "MOVE_STEP_M",
    "SPLAT_COVERAGE",
    "SPLAT_DEPTH_RATIO",
    "SPLAT_RADIUS",
    "TURN_DEGREES",
    "WIDTH",
    "CameraPose",
    "ObservedGeometryTrack",
    "SceneGeometry",
    "SceneVideoTrack",
    "build_scene_track",
]

class SceneVideoTrack(VideoStreamTrack):
    """Render the active scene at ``FPS`` and apply queued camera actions."""

    def __init__(
        self,
        geometry: SceneGeometry,
        queue: ActionQueue,
        *,
        width: int = WIDTH,
        height: int = HEIGHT,
        fps: int = FPS,
        refiner: HoleRefiner | None = None,
        scene_id: str | None = None,
        uploads_dir: Path | None = None,
    ) -> None:
        super().__init__()
        self._geometry = geometry
        self._queue = queue
        self._width = width
        self._height = height
        self._fps = fps
        self._scene_id = scene_id
        self._uploads_dir = uploads_dir
        self._pose = CameraPose()
        self._index = 0
        self._started: float | None = None
        self._stopped = False
        self._imagined_picks = 0
        self._last_label: str | None = None
        self._refiner = refiner if refiner is not None else HoleRefiner()
        self._last_action = "NONE"
        self._last_result: RefinedFrame | None = None
        self._last_metadata: dict[str, object] | None = None
        self._on_frame: Callable[[dict[str, object]], None] | None = None
        self._refine_lock = threading.Lock()
        self._worker_active = False
        self._worker_job_key: tuple[float, float, float, float, str] | None = None
        self._pending_job: tuple[
            tuple[float, float, float, float, str], np.ndarray, str
        ] | None = None
        self._completed_results: dict[
            tuple[float, float, float, float, str], RefinedFrame
        ] = {}
        self._refinement_generation = 0

    @property
    def camera_pose(self) -> CameraPose:
        return self._pose

    def camera_pose_snapshot(self) -> CameraPose:
        """Copy the current pose for rendering off the event-loop thread."""
        pose = self._pose
        return CameraPose(pose.x, pose.y, pose.z, pose.yaw_degrees)

    @property
    def stopped(self) -> bool:
        return self._stopped

    def build_observed_track(self) -> ObservedGeometryTrack:
        """Create the unrefined comparison follower synced to this track."""
        return ObservedGeometryTrack(
            self._geometry,
            self,
            width=self._width,
            height=self._height,
            fps=self._fps,
        )

    @property
    def scene_id(self) -> str | None:
        return self._scene_id

    @property
    def uploads_dir(self) -> Path | None:
        return self._uploads_dir

    @property
    def frames_sent(self) -> int:
        return self._index

    @property
    def imagined_picks(self) -> int:
        return self._imagined_picks

    @property
    def last_label(self) -> str | None:
        return self._last_label

    @property
    def last_refinement(self) -> RefinedFrame | None:
        return self._last_result

    @property
    def last_metadata(self) -> dict[str, object] | None:
        return self._last_metadata

    def set_frame_callback(
        self, callback: Callable[[dict[str, object]], None] | None
    ) -> None:
        self._on_frame = callback

    def stop(self) -> None:
        """End this session: drop callbacks/jobs so no further work starts."""
        with self._refine_lock:
            self._stopped = True
            self._on_frame = None
            self._pending_job = None
            self._completed_results.clear()

    def _clear_refinement_state(self) -> None:
        """Drop cached refinement results and pending jobs on RESET.

        A RESET returns the camera to the shot pose; clearing the refinement
        cache guarantees the track cannot serve a generated frame computed from
        pre-RESET geometry/context, so stale refinement context is never reused.
        """
        with self._refine_lock:
            self._refinement_generation += 1
            self._worker_job_key = None
            self._completed_results.clear()
            self._pending_job = None

    async def recv(self) -> VideoFrame:
        if self._stopped:
            raise MediaStreamError

        if self._started is None:
            self._started = time.monotonic()

        delay = self._started + self._index / self._fps - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)

        if self._stopped:
            raise MediaStreamError

        action = self._queue.next()
        if action is not None:
            label = self._pose.apply(action)
            if label is not None:
                self._imagined_picks += 1
                self._last_label = label
            if action in CAMERA_ACTIONS or action == "RESET":
                self._last_action = action
            if action == "RESET":
                self._clear_refinement_state()

        # Rendering is CPU-bound; keep the event loop free for pings and acks.
        frame = await asyncio.to_thread(self._render_frame)
        if self._last_result is not None:
            message = frame_metadata_message(self._last_result.metadata, self._index)
            self._last_metadata = message
            if self._on_frame is not None:
                self._on_frame(message)
        self._index += 1
        return frame

    def _completed_for(
        self, job_key: tuple[float, float, float, float, str]
    ) -> RefinedFrame | None:
        with self._refine_lock:
            return self._completed_results.get(job_key)

    def _request_refinement(
        self,
        job_key: tuple[float, float, float, float, str],
        rendered: np.ndarray,
        action: str,
    ) -> RefinedFrame | None:
        with self._refine_lock:
            if self._stopped:
                return None
            completed = self._completed_results.get(job_key)
            if completed is not None:
                return completed
            if self._worker_active:
                if job_key != self._worker_job_key and (
                    self._pending_job is None or self._pending_job[0] != job_key
                ):
                    self._pending_job = (job_key, rendered.copy(), action)
                return None
            self._worker_active = True
            self._worker_job_key = job_key
            generation = self._refinement_generation

        threading.Thread(
            target=self._run_refinement_worker,
            args=(job_key, rendered.copy(), action, generation),
            daemon=True,
        ).start()
        return None

    def _run_refinement_worker(
        self,
        job_key: tuple[float, float, float, float, str],
        rendered: np.ndarray,
        action: str,
        generation: int,
    ) -> None:
        while True:
            try:
                result = self._refiner.refine(rendered, action)
            except Exception as exc:  # noqa: BLE001 - label a failed fill instead of crashing the track
                # Do not fake a fill or leave the worker permanently wedged.
                result = self._refiner.failure_result(
                    rendered, action, f"refinement failed: {exc}"
                )
            with self._refine_lock:
                if self._stopped:
                    self._pending_job = None
                    self._worker_active = False
                    self._worker_job_key = None
                    return
                if generation != self._refinement_generation:
                    # RESET happened while this fill was running; drop it and
                    # only continue with a job queued after the RESET.
                    job = self._pending_job
                    self._pending_job = None
                    if job is None:
                        self._worker_active = False
                        self._worker_job_key = None
                        return
                    job_key, rendered, action = job
                    generation = self._refinement_generation
                    self._worker_job_key = job_key
                    continue
                self._completed_results[job_key] = result
                if len(self._completed_results) > 16:
                    oldest = next(iter(self._completed_results))
                    if oldest != job_key:
                        del self._completed_results[oldest]
                job = self._pending_job
                self._pending_job = None
                if job is None:
                    self._worker_active = False
                    self._worker_job_key = None
                    return
                job_key, rendered, action = job
                self._worker_job_key = job_key

    def _render_frame(self) -> VideoFrame:
        rendered = self._geometry.render(self._pose, self._width, self._height)
        job_key = (
            self._pose.x,
            self._pose.y,
            self._pose.z,
            self._pose.yaw_degrees,
            self._last_action,
        )
        result = self._completed_for(job_key)
        if result is None:
            quick = self._refiner.quick_result(rendered, self._last_action)
            reason = quick.metadata["generated"]["reason"]
            if reason in {"mask_empty", "model_unavailable"}:
                result = quick
            else:
                finished = self._request_refinement(
                    job_key, rendered, self._last_action
                )
                result = finished if finished is not None else quick
        self._last_result = result
        image = Image.fromarray(result.frame)
        frame = VideoFrame.from_image(image)
        frame.pts = self._index
        frame.time_base = Fraction(1, self._fps)
        return frame


class ObservedGeometryTrack(VideoStreamTrack):
    """Render observed geometry for the side-by-side comparison pane.

    Mirrors the primary :class:`SceneVideoTrack` pose at the same width,
    height and FPS, and calls :meth:`SceneGeometry.render` directly. It never
    reads the action queue or touches a refiner, so its frames contain only
    observed pixels with holes left unfilled.
    """

    def __init__(
        self,
        geometry: SceneGeometry,
        primary: SceneVideoTrack,
        *,
        width: int = WIDTH,
        height: int = HEIGHT,
        fps: int = FPS,
    ) -> None:
        super().__init__()
        self._geometry = geometry
        self._primary = primary
        self._width = width
        self._height = height
        self._fps = fps
        self._index = 0
        self._started: float | None = None
        self._stopped = False

    @property
    def camera_pose(self) -> CameraPose:
        return self._primary.camera_pose

    @property
    def scene_id(self) -> str | None:
        return self._primary.scene_id

    @property
    def stopped(self) -> bool:
        return self._stopped or self._primary.stopped

    def stop(self) -> None:
        self._stopped = True

    async def recv(self) -> VideoFrame:
        if self.stopped:
            raise MediaStreamError

        if self._started is None:
            self._started = time.monotonic()

        delay = self._started + self._index / self._fps - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)

        if self.stopped:
            raise MediaStreamError

        pose = self._primary.camera_pose_snapshot()
        rendered = await asyncio.to_thread(
            self._geometry.render, pose, self._width, self._height
        )
        if self.stopped:
            raise MediaStreamError

        frame = VideoFrame.from_image(Image.fromarray(rendered))
        frame.pts = self._index
        frame.time_base = Fraction(1, self._fps)
        self._index += 1
        return frame


def build_scene_track(
    scene_id: str | None,
    uploads_dir: Path,
    queue: ActionQueue,
    *,
    refiner: HoleRefiner | None = None,
) -> SceneVideoTrack | None:
    """Load the active scene, or ``None`` when it is missing or unreadable."""
    if scene_id is None:
        return None
    try:
        geometry = SceneGeometry.load(uploads_dir / scene_id / "scene")
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None
    if refiner is None:
        from .config import get_settings

        settings = get_settings()
        refiner = HoleRefiner(
            checkpoint_path=settings.dit_checkpoint,
            num_inference_steps=settings.num_inference_steps,
            history_noise_std=settings.history_noise_std,
            sampler=settings.refinement_sampler,
        )
    return SceneVideoTrack(
        geometry,
        queue,
        refiner=refiner,
        scene_id=scene_id,
        uploads_dir=uploads_dir,
    )
