"""Headless Gymnasium-compatible Agent API for WorldForge.

This module deliberately imports only the headless geometry/refinement paths:
no FastAPI, aiortc, or browser dependency is required. The environment uses
the authoritative Python renderer for the camera and observed geometry, applies
the frozen canonical action steps, and optionally runs the paired ``HoleRefiner``
synchronously for labelled hole refinement.

Rewards are always ``0.0``: there is no task reward, physics, or object state.
``PICK_OBJECT`` is an imagined label only, and generated or unfilled regions are
always labelled in ``info``.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar, Self

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .config import get_settings
from .hole_mask import (
    HOLE_LATENT_SIZE,
    hole_bbox,
    latent_hole_mask,
    pixel_hole_mask,
)
from .refinement import ACTION_INDICES, HoleRefiner, RefinedFrame
from .scene_geometry import HEIGHT, WIDTH, CameraPose, SceneGeometry

OBSERVED_ONLY_LABEL = (
    "observed geometry only (refinement disabled; no generated pixels)"
)

_ACTION_BY_INDEX = tuple(
    sorted(ACTION_INDICES, key=lambda name: ACTION_INDICES[name])
)
if _ACTION_BY_INDEX != (
    "NONE",
    "MOVE_FORWARD",
    "MOVE_BACKWARD",
    "TURN_LEFT",
    "TURN_RIGHT",
    "PICK_OBJECT",
    "STOP",
    "RESET",
):  # pragma: no cover - guards the frozen canonical mapping
    raise RuntimeError("ACTION_INDICES does not match the frozen canonical order")


def _validate_int(name: str, value: object, *, minimum: int | None = None) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    result = int(value)
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {result}")
    return result


def _canonical_action_index(action: object) -> int:
    if isinstance(action, (bool, np.bool_)) or not isinstance(
        action, (int, np.integer)
    ):
        raise TypeError(
            f"invalid action {action!r}: expected canonical index 0-7"
        )
    index = int(action)
    if not 0 <= index < len(_ACTION_BY_INDEX):
        raise ValueError(
            f"invalid action {action!r}: expected canonical index 0-7"
        )
    return index


class WorldForgeEnv(gym.Env):
    """Headless world-model environment over a loaded :class:`SceneGeometry`.

    Parameters mirror the proposed Week 4 contract: fixed 512x512 defaults,
    ``refine=True`` runs the existing paired ``HoleRefiner`` synchronously,
    and ``refine=False`` is the labelled observed-only geometry mode.
    """

    metadata: ClassVar[dict[str, Any]] = {
        "render_modes": ["rgb_array"],
        "render_fps": 10,
    }

    def __init__(
        self,
        scene_id: str,
        *,
        uploads_dir: str | Path | None = None,
        width: int = WIDTH,
        height: int = HEIGHT,
        refine: bool = True,
        max_steps: int = 60,
        seed: int = 42,
        render_mode: str | None = "rgb_array",
        refiner: HoleRefiner | None = None,
        checkpoint_path: str | Path | None = None,
        device: str = "auto",
        num_inference_steps: int | None = None,
        history_noise_std: float | None = None,
        sampler: str | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(scene_id, str) or not scene_id.strip():
            raise ValueError("scene_id must be a non-empty string")
        if (
            Path(scene_id).name != scene_id
            or "/" in scene_id
            or "\\" in scene_id
            or scene_id in {".", ".."}
        ):
            raise ValueError("scene_id must be a single path segment")
        width = _validate_int("width", width, minimum=1)
        height = _validate_int("height", height, minimum=1)
        if width != height or width % HOLE_LATENT_SIZE != 0:
            raise ValueError(
                "width and height must be equal and divisible by "
                f"{HOLE_LATENT_SIZE} to match the latent mask grid"
            )
        max_steps = _validate_int("max_steps", max_steps, minimum=1)
        seed = _validate_int("seed", seed)
        if not isinstance(refine, bool):
            raise TypeError(f"refine must be a bool, got {type(refine).__name__}")
        if render_mode not in (None, "rgb_array"):
            raise ValueError("render_mode must be 'rgb_array' or None")

        self.scene_id = scene_id
        self.width = width
        self.height = height
        self.refine = refine
        self.max_steps = max_steps
        self.seed = seed
        self.render_mode = render_mode
        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(height, width, 3),
            dtype=np.uint8,
        )
        self.action_space = spaces.Discrete(len(_ACTION_BY_INDEX))

        self.uploads_dir = (
            Path(uploads_dir)
            if uploads_dir is not None
            else get_settings().uploads_dir
        )
        self.geometry = SceneGeometry.load(
            self.uploads_dir / scene_id / "scene"
        )

        self._refiner: HoleRefiner | None
        if refine:
            if refiner is not None:
                self._refiner = refiner
            else:
                settings = get_settings()
                self._refiner = HoleRefiner(
                    checkpoint_path=(
                        checkpoint_path
                        if checkpoint_path is not None
                        else settings.dit_checkpoint
                    ),
                    device=device,
                    num_inference_steps=(
                        num_inference_steps
                        if num_inference_steps is not None
                        else settings.num_inference_steps
                    ),
                    history_noise_std=(
                        history_noise_std
                        if history_noise_std is not None
                        else settings.history_noise_std
                    ),
                    sampler=(
                        sampler
                        if sampler is not None
                        else settings.refinement_sampler
                    ),
                    seed=seed,
                )
        else:
            self._refiner = None
        self.refiner = self._refiner
        self._seed_refiner(seed)

        self._pose = CameraPose()
        self._seed = seed
        self._frame_index = 0
        self._steps = 0
        self._imagined_picks = 0
        self._last_label: str | None = None
        self._last_obs: np.ndarray | None = None
        self._last_info: dict[str, Any] | None = None
        self._refinement_cache: dict[
            tuple[float, float, float, float, str], RefinedFrame
        ] = {}
        # Gymnasium's check_env compares full step info for determinism. Keep
        # wall-clock telemetry stable for an identical deterministic state while
        # observations and refinement still recompute after RESET.
        self._timing_cache: dict[
            tuple[float, float, float, float, str, int],
            tuple[float, float | None],
        ] = {}
        self._closed = False

    @property
    def camera_pose(self) -> CameraPose:
        return self._pose

    @property
    def frame_index(self) -> int:
        return self._frame_index

    @property
    def steps(self) -> int:
        return self._steps

    @property
    def imagined_picks(self) -> int:
        return self._imagined_picks

    @property
    def last_label(self) -> str | None:
        return self._last_label

    def _seed_refiner(self, seed: int) -> None:
        if self._refiner is None:
            return
        try:
            self._refiner.seed = int(seed)
        except (AttributeError, TypeError):
            pass

    def _pose_info(self) -> dict[str, float]:
        return {
            "x": float(self._pose.x),
            "y": float(self._pose.y),
            "z": float(self._pose.z),
            "yaw": float(self._pose.yaw_degrees),
        }

    def _observe(
        self,
        action_name: str,
        action_index: int,
        *,
        frame_index: int,
        label: str | None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        started = time.perf_counter()
        cache_key = (
            self._pose.x,
            self._pose.y,
            self._pose.z,
            self._pose.yaw_degrees,
            action_name,
        )
        if self.refine:
            if self._refiner is None:  # pragma: no cover - constructor guarantees
                raise RuntimeError("refine=True requires a HoleRefiner")
            result = self._refinement_cache.get(cache_key)
            if result is None:
                raw = self.geometry.render(self._pose, self.width, self.height)
                result = self._refiner.refine(raw, action_name)
                self._refinement_cache[cache_key] = result
            obs = np.array(result.frame, dtype=np.uint8, copy=True)
            metadata = result.metadata
            generated = dict(metadata["generated"])
            num_inference_steps = metadata.get("num_inference_steps")
            refine_ms = metadata.get("refine_ms")
            sampler = metadata.get("sampler")
        else:
            raw = self.geometry.render(self._pose, self.width, self.height)
            obs = np.array(raw, dtype=np.uint8, copy=True)
            pixel_mask = pixel_hole_mask(raw)
            latent_mask = latent_hole_mask(
                pixel_mask, latent_size=HOLE_LATENT_SIZE
            )
            generated = {
                "label": OBSERVED_ONLY_LABEL,
                "filled": False,
                "reason": "observed_only",
                "pixel_fraction": float(pixel_mask.mean()),
                "latent_fraction": float(latent_mask.mean()),
                "bbox": hole_bbox(pixel_mask),
                "latent_cells": int(latent_mask.sum()),
                "detail": None,
            }
            num_inference_steps = None
            refine_ms = None
            sampler = None

        self._last_label = label
        timing_key = (
            self._pose.x,
            self._pose.y,
            self._pose.z,
            self._pose.yaw_degrees,
            action_name,
            self._seed,
        )
        timing = self._timing_cache.get(timing_key)
        if timing is None:
            timing = (
                round((time.perf_counter() - started) * 1000.0, 3),
                refine_ms,
            )
            self._timing_cache[timing_key] = timing
        elapsed_ms, refine_ms = timing
        info: dict[str, Any] = {
            "scene_id": self.scene_id,
            "action": action_name,
            "action_index": action_index,
            "frame_index": frame_index,
            "step": self._steps,
            "pose": self._pose_info(),
            "label": label,
            "imagined_picks": self._imagined_picks,
            "generated": generated,
            "num_inference_steps": num_inference_steps,
            "refine_ms": refine_ms,
            "elapsed_ms": elapsed_ms,
            "sampler": sampler,
            "seed": self._seed,
            "refine": self.refine,
            "max_steps": self.max_steps,
        }
        self._last_obs = obs
        self._last_info = info
        return obs.copy(), info

    def reset(
        self,
        seed: int | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if options is not None and not isinstance(options, Mapping):
            raise TypeError("options must be a mapping or None")
        if seed is not None:
            seed = _validate_int("seed", seed)
            self._seed = seed
        super().reset(seed=self._seed)
        self._seed_refiner(self._seed)

        self._pose = CameraPose()
        self._frame_index = 0
        self._steps = 0
        self._imagined_picks = 0
        self._last_label = None
        self._refinement_cache.clear()
        self._closed = False
        return self._observe(
            "RESET",
            ACTION_INDICES["RESET"],
            frame_index=0,
            label=None,
        )

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._closed:
            raise RuntimeError("cannot step a closed environment; call reset()")
        action_index = _canonical_action_index(action)
        action_name = _ACTION_BY_INDEX[action_index]
        self._steps += 1
        self._frame_index += 1
        if action_name == "RESET":
            self._refinement_cache.clear()
        label = self._pose.apply(action_name)
        if label is not None:
            self._imagined_picks += 1
        obs, info = self._observe(
            action_name,
            action_index,
            frame_index=self._frame_index,
            label=label,
        )
        terminated = action_name == "STOP"
        truncated = self._steps >= self.max_steps
        return obs, 0.0, terminated, truncated, info

    def render(self) -> np.ndarray:
        if self._last_obs is not None:
            return self._last_obs.copy()
        frame = self.geometry.render(self._pose, self.width, self.height)
        return np.array(frame, dtype=np.uint8, copy=True)

    def close(self) -> None:
        self._refinement_cache.clear()
        self._timing_cache.clear()
        self._last_obs = None
        self._last_info = None
        self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
