"""Scene geometry, camera pose and CPU splat renderer.

Shared by the WebRTC video track and the headless Agent API. This module has no
FastAPI, aiortc, or browser imports, so headless callers can import the
authoritative Python renderer without a WebRTC stack.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .hole_mask import (
    HOLE_BACKGROUND,
    HOLE_LATENT_SIZE,
    latent_hole_mask,
    pixel_hole_mask,
)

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
