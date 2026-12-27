"""CPU scene renderer and action-driven camera for the WebRTC video track.

The Day 10 scene is a textured heightfield in camera space: 19.2k vertices and
37.8k triangles at the default grid. A NumPy triangle rasteriser measured about
26 s for one 512x512 frame, far outside the 100 ms budget for 10 FPS. Splatting
the vertices as round points measured about 32 ms per frame, so that is what
this module does. Splat radius follows the projected grid spacing, so moving
forward widens nearby points instead of opening gaps between them. Depth is
sorted far to near, which gives point occlusion without a per-pixel z-buffer.

Camera: pinhole at ``CameraPose.position``, -Z forward, +Y up, positive yaw to
the left. Actions use the frozen contract steps: 0.25 m per move, 30 degrees per
turn. ``PICK_OBJECT`` has no physics; it is counted as an imagined label and
never changes object state.
"""

from __future__ import annotations

import asyncio
import json
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
from aiortc import VideoStreamTrack
from aiortc.mediastreams import MediaStreamError
from av import VideoFrame
from PIL import Image

from .actions import CAMERA_ACTIONS, ActionQueue
from .hole_mask import (
    HOLE_BACKGROUND,
    HOLE_LATENT_SIZE,
    latent_hole_mask,
    pixel_hole_mask,
)
from .refinement import HoleRefiner, RefinedFrame, frame_metadata_message

WIDTH = 512
HEIGHT = 512
FPS = 10
MOVE_STEP_M = 0.25
TURN_DEGREES = 30.0
MIN_DEPTH_M = 0.05
SPLAT_RADIUS = 3
MAX_SPLAT_RADIUS = 12
SPLAT_COVERAGE = 1.04
SPLAT_DEPTH_RATIO = 1.25
_BACKGROUND = np.array(HOLE_BACKGROUND, dtype=np.uint8)
_IMAGINED_PICK = "PICK_OBJECT (imagined; no object state persisted)"


def _wrap_degrees(value: float) -> float:
    """Keep yaw in (-180, 180] so twelve turns compare equal to zero."""
    wrapped = value % 360.0
    return wrapped - 360.0 if wrapped > 180.0 else wrapped


@dataclass
class CameraPose:
    """Shot pose plus the moves applied since it was taken."""

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    yaw_degrees: float = 0.0

    @property
    def position(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.z)

    @property
    def forward(self) -> tuple[float, float, float]:
        yaw = math.radians(self.yaw_degrees)
        return (-math.sin(yaw), 0.0, -math.cos(yaw))

    def apply(self, action: str) -> str | None:
        """Apply one canonical action and return a label for imagined actions.

        ``NONE`` and ``STOP`` hold the pose: stop is a client-side end of
        movement, and the queue has already dropped any pending camera move.
        """
        if action == "MOVE_FORWARD":
            fx, fy, fz = self.forward
            self.x += fx * MOVE_STEP_M
            self.y += fy * MOVE_STEP_M
            self.z += fz * MOVE_STEP_M
        elif action == "MOVE_BACKWARD":
            fx, fy, fz = self.forward
            self.x -= fx * MOVE_STEP_M
            self.y -= fy * MOVE_STEP_M
            self.z -= fz * MOVE_STEP_M
        elif action == "TURN_LEFT":
            self.yaw_degrees = _wrap_degrees(self.yaw_degrees + TURN_DEGREES)
        elif action == "TURN_RIGHT":
            self.yaw_degrees = _wrap_degrees(self.yaw_degrees - TURN_DEGREES)
        elif action == "RESET":
            self.x = self.y = self.z = 0.0
            self.yaw_degrees = 0.0
        elif action == "PICK_OBJECT":
            return _IMAGINED_PICK
        return None


class SceneGeometry:
    """Vertex positions, baked colours and camera intrinsics for one scene."""

    def __init__(
        self,
        positions: np.ndarray,
        colors: np.ndarray,
        vertical_fov_degrees: float,
        *,
        grid: tuple[int, int] | None = None,
    ) -> None:
        self.positions = positions
        self.colors = colors
        self.vertical_fov_degrees = float(vertical_fov_degrees)
        self.grid = grid

    @classmethod
    def load(cls, scene_dir: Path) -> SceneGeometry:
        descriptor = json.loads(
            (scene_dir / "scene.json").read_text(encoding="utf-8")
        )
        if descriptor.get("ready") is not True:
            raise ValueError("scene is not ready")
        if descriptor.get("representation") != "layered_mesh":
            raise ValueError("unsupported scene representation")

        mesh = descriptor["mesh"]
        count = int(mesh["vertices"])
        if count < 1:
            raise ValueError("scene has no vertices")

        raw = (scene_dir / "mesh.bin").read_bytes()
        positions = np.frombuffer(raw, dtype="<f4", count=count * 3).reshape(-1, 3)
        normals_offset = positions.nbytes
        normals = np.frombuffer(
            raw, dtype="<f4", count=count * 3, offset=normals_offset
        ).reshape(-1, 3)
        uvs_offset = normals_offset + normals.nbytes
        uvs = np.frombuffer(
            raw, dtype="<f4", count=count * 2, offset=uvs_offset
        ).reshape(-1, 2)
        if len(raw) < uvs_offset + uvs.nbytes:
            raise ValueError("mesh buffer is truncated")

        with Image.open(scene_dir / "texture.png") as texture:
            texels = np.asarray(texture.convert("RGB"), dtype=np.uint8)
        if texels.ndim != 3 or texels.shape[2] != 3:
            raise ValueError("scene texture is not RGB")

        columns = np.clip(
            (uvs[:, 0] * texels.shape[1]).astype(np.int32), 0, texels.shape[1] - 1
        )
        rows = np.clip(
            (uvs[:, 1] * texels.shape[0]).astype(np.int32), 0, texels.shape[0] - 1
        )
        base = texels[rows, columns].astype(np.float32)

        # Bake the photo's shading into the points. Normals are camera-space
        # and face +Z, so this keeps surfaces readable after a turn without a
        # per-frame lighting pass.
        light = 0.35 + 0.65 * np.abs(normals[:, 2])
        colors = np.clip(base * light[:, None], 0, 255).astype(np.uint8)

        raw_grid = descriptor["camera"].get("grid")
        grid = (
            (int(raw_grid[0]), int(raw_grid[1]))
            if isinstance(raw_grid, (list, tuple)) and len(raw_grid) == 2
            else None
        )
        return cls(
            positions=positions.astype(np.float32, copy=False),
            colors=colors,
            vertical_fov_degrees=float(
                descriptor["camera"]["vertical_fov_degrees"]
            ),
            grid=grid,
        )

    def project(self, pose: CameraPose, width: int, height: int) -> np.ndarray:
        """Return ``(u, v, depth)`` per vertex for ``pose``."""
        focal = 0.5 * height / math.tan(
            math.radians(self.vertical_fov_degrees) / 2.0
        )
        center_x = (width - 1) / 2.0
        center_y = (height - 1) / 2.0
        yaw = math.radians(pose.yaw_degrees)
        cos_yaw = math.cos(yaw)
        sin_yaw = math.sin(yaw)

        dx = self.positions[:, 0] - pose.x
        dy = self.positions[:, 1] - pose.y
        dz = self.positions[:, 2] - pose.z

        camera_x = dx * cos_yaw - dz * sin_yaw
        depth = -dx * sin_yaw - dz * cos_yaw
        safe_depth = np.where(depth > MIN_DEPTH_M, depth, 1.0)
        u = center_x + focal * camera_x / safe_depth
        v = center_y - focal * dy / safe_depth
        return np.stack((u, v, depth), axis=1)

    def _splat_radii(
        self, projected: np.ndarray, width: int, height: int
    ) -> np.ndarray:
        """Per-vertex splat radius from the projected grid spacing."""
        count = projected.shape[0]
        fallback = max(1, round(SPLAT_RADIUS * height / HEIGHT))
        cap = max(1, round(MAX_SPLAT_RADIUS * height / HEIGHT))
        if self.grid is None or self.grid[0] * self.grid[1] != count:
            return np.full(count, min(cap, fallback), dtype=np.int32)

        grid_w, grid_h = self.grid
        if grid_w < 2 or grid_h < 2:
            return np.full(count, min(cap, fallback), dtype=np.int32)

        uv = projected[:, :2].reshape(grid_h, grid_w, 2)
        depth = projected[:, 2].reshape(grid_h, grid_w)
        visible = depth > MIN_DEPTH_M
        spacing = np.zeros((grid_h, grid_w), dtype=np.float32)
        valid = np.zeros((grid_h, grid_w), dtype=bool)
        pairs = (
            ((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
            ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
        )
        for first, second in pairs:
            step = np.linalg.norm(uv[second] - uv[first], axis=2)
            near = depth[first]
            far = depth[second]
            ratio = np.maximum(near, far) / np.maximum(
                np.minimum(near, far), 1e-6
            )
            ok = visible[first] & visible[second] & (ratio <= SPLAT_DEPTH_RATIO)
            step = np.where(ok, step, 0.0).astype(np.float32)
            spacing[first] = np.maximum(spacing[first], step)
            spacing[second] = np.maximum(spacing[second], step)
            valid[first] |= ok
            valid[second] |= ok

        # A square grid of spacing d leaves cell centres d/sqrt(2) from the
        # nearest vertex, so that radius closes the gaps without over-painting.
        smooth_radius = spacing * (SPLAT_COVERAGE / math.sqrt(2.0))
        radius = np.where(valid, smooth_radius, fallback)
        radii = np.clip(np.ceil(radius), 1, cap).astype(np.int32)
        return radii.reshape(-1)

    def hole_mask(
        self,
        pose: CameraPose,
        width: int = WIDTH,
        height: int = HEIGHT,
        *,
        latent_size: int = HOLE_LATENT_SIZE,
    ) -> np.ndarray:
        """Boolean latent-grid mask of pixels with no reliable geometry at ``pose``."""
        frame = self.render(pose, width, height)
        return latent_hole_mask(pixel_hole_mask(frame), latent_size=latent_size)

    def render(
        self,
        pose: CameraPose,
        width: int = WIDTH,
        height: int = HEIGHT,
    ) -> np.ndarray:
        """Render one RGB frame as an ``(height, width, 3)`` uint8 array."""
        projected = self.project(pose, width, height)
        depth = projected[:, 2]
        visible = depth > MIN_DEPTH_M
        radii = self._splat_radii(projected, width, height)

        # Far to near, so a near splat overwrites the far surface behind it.
        order = np.argsort(-depth, kind="stable")
        xs = np.rint(projected[order, 0]).astype(np.int32)
        ys = np.rint(projected[order, 1]).astype(np.int32)
        colors = self.colors[order]
        visible = visible[order]
        radii = radii[order]

        max_radius = int(radii[visible].max()) if visible.any() else 0
        frame = np.broadcast_to(_BACKGROUND, (height, width, 3)).copy()
        if max_radius == 0:
            return frame

        # Pad the canvas so every offset of a splat reaching into the frame
        # lands in bounds without a per-pixel check, then crop the margin off.
        pad = 2 * max_radius
        padded = np.broadcast_to(
            _BACKGROUND, (height + 2 * pad, width + 2 * pad, 3)
        ).copy()
        pixels = padded.reshape(-1, 3)
        stride = width + 2 * pad

        # Radii grow as surfaces approach, so ascending radius keeps the
        # far-to-near paint order between buckets.
        for radius in range(1, max_radius + 1):
            selected = (
                visible
                & (radii == radius)
                & (xs >= -radius)
                & (xs < width + radius)
                & (ys >= -radius)
                & (ys < height + radius)
            )
            if not selected.any():
                continue
            columns = xs[selected] + pad
            rows = ys[selected] + pad
            swatch = colors[selected]
            base = rows * stride + columns
            radius_sq = radius * radius
            for offset_y in range(-radius, radius + 1):
                span = math.isqrt(radius_sq - offset_y * offset_y)
                line = base + offset_y * stride
                for offset_x in range(-span, span + 1):
                    pixels[line + offset_x] = swatch

        return padded[pad : pad + height, pad : pad + width].copy()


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

    @property
    def camera_pose(self) -> CameraPose:
        return self._pose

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

        threading.Thread(
            target=self._run_refinement_worker,
            args=(job_key, rendered.copy(), action),
            daemon=True,
        ).start()
        return None

    def _run_refinement_worker(
        self,
        job_key: tuple[float, float, float, float, str],
        rendered: np.ndarray,
        action: str,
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
