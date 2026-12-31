"""Model-side headless refinement adapter for WorldForgeEnv and offline harnesses.

This thin adapter sits over ``backend.app.refinement.HoleRefiner``,
``models.dit.checkpoint.load_checkpoint``, and ``models.dit.refine.refine_latents``
without duplicating sampler loops, model forward passes, or mask pooling logic.

Contract & Pairing Rules:
    - Default ``num_inference_steps=8`` stays unchanged as the safe legacy DDIM fallback.
    - Official aligned-grid consistency student (``dit_hm3d_cd.pt``) uses
      ``num_inference_steps=4``, ``sampler="auto"`` (resolving to ``"consistency"``),
      and ``history_noise_std=0.0``.
    - Legacy teacher (``dit_hm3d.pt``) uses ``num_inference_steps=8`` and
      ``sampler="auto"`` (resolving to ``"ddim"``).
    - Mis-paired configurations (consistency student + ``steps=8``, legacy teacher +
      ``steps=4``) raise ``RefinementPairingError`` via ``HoleRefiner``.
    - Observed-only mode (``refine=False``) returns rendered geometry verbatim with
      ``OBSERVED_ONLY_LABEL``, ``generated_mask`` all ``False``, and never creates or
      invokes ``HoleRefiner`` or the DiT.
    - Absent checkpoint/model in ``refine=True`` mode returns a labelled
      ``model_unavailable`` fallback over the observed frame instead of crashing.

Determinism:
    - Fixed ``seed``, rendered frames, and canonical action sequences produce identical
      ``RefinedFrame.frame``, masks, and metadata when timing fields (``elapsed_ms``,
      ``refine_ms``) are excluded via :func:`stable_refinement_metadata`.
    - Remaining nondeterministic sources are explicitly wall-clock timings
      (``elapsed_ms``, ``refine_ms``) and non-deterministic CUDA kernels when callers
      run on GPU without ``torch.use_deterministic_algorithms(True)``.
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from backend.app.hole_mask import (
    HOLE_LATENT_SIZE,
    hole_bbox,
    latent_hole_mask,
    pixel_hole_mask,
)
from backend.app.refinement import (
    ACTION_INDICES,
    REFINEMENT_SAMPLER_MODES,
    HoleRefiner,
    RefinedFrame,
    _validate_sampler_step_pairing,
)
from models.dit.history_noise import (
    DEFAULT_HISTORY_NOISE_STD,
    validate_history_noise_std,
)

DEFAULT_HEADLESS_NUM_INFERENCE_STEPS = 8
OFFICIAL_STUDENT_NUM_INFERENCE_STEPS = 4
OBSERVED_ONLY_LABEL = (
    "observed geometry only (refinement disabled; no generated pixels)"
)
TIMING_METADATA_KEYS = frozenset({"elapsed_ms", "refine_ms"})

_ACTION_NAMES_BY_INDEX = tuple(
    sorted(ACTION_INDICES, key=lambda name: ACTION_INDICES[name])
)


def _validate_seed(seed: object) -> int:
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed must be an integer, got {seed!r}")
    return int(seed)


def _validate_steps(num_inference_steps: object) -> int:
    if isinstance(num_inference_steps, (bool, np.bool_)) or not isinstance(
        num_inference_steps, (int, np.integer)
    ):
        raise TypeError("num_inference_steps must be an integer")
    steps = int(num_inference_steps)
    if steps < 1:
        raise ValueError(f"num_inference_steps must be >= 1, got {steps}")
    return steps


def _resolve_action(action: str | int | np.integer) -> tuple[str, int]:
    if isinstance(action, str):
        if action not in ACTION_INDICES:
            raise ValueError(
                f"action must be one of {tuple(ACTION_INDICES)}, got {action!r}"
            )
        return action, ACTION_INDICES[action]
    if isinstance(action, (bool, np.bool_)) or not isinstance(
        action, (int, np.integer)
    ):
        raise TypeError(
            f"invalid action {action!r}: expected canonical name or index 0..7"
        )
    idx = int(action)
    if not 0 <= idx < len(_ACTION_NAMES_BY_INDEX):
        raise ValueError(f"invalid action {action!r}: expected canonical index 0..7")
    return _ACTION_NAMES_BY_INDEX[idx], idx


def stable_refinement_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of refinement metadata excluding nondeterministic timing fields."""
    return {
        key: value
        for key, value in metadata.items()
        if key not in TIMING_METADATA_KEYS
    }


@dataclass(frozen=True)
class HeadlessRefinementConfig:
    """Configuration snapshot for :class:`HeadlessRefinementAdapter`."""

    checkpoint_path: Path | None = None
    device: str = "auto"
    num_inference_steps: int = DEFAULT_HEADLESS_NUM_INFERENCE_STEPS
    history_noise_std: float = DEFAULT_HISTORY_NOISE_STD
    sampler: str = "auto"
    seed: int = 42
    refine: bool = True


class HeadlessRefinementAdapter:
    """Thin model-side headless refinement adapter compatible with ``WorldForgeEnv``.

    When ``refiner`` is supplied, its runtime configuration is authoritative so
    ``config`` and returned metadata match the active refiner. The adapter owns
    the episode seed and writes it to the refiner on init, reset, and each refine.
    """

    def __init__(
        self,
        *,
        checkpoint_path: str | Path | None = None,
        device: str = "auto",
        num_inference_steps: int = DEFAULT_HEADLESS_NUM_INFERENCE_STEPS,
        history_noise_std: float = DEFAULT_HISTORY_NOISE_STD,
        sampler: str = "auto",
        seed: int = 42,
        refine: bool = True,
        model: Any | None = None,
        vae: Any | None = None,
        refiner: HoleRefiner | None = None,
    ) -> None:
        if not isinstance(refine, bool):
            raise TypeError(f"refine must be a bool, got {type(refine).__name__}")
        validated_seed = _validate_seed(seed)
        if (model is None) != (vae is None):
            raise ValueError("model and vae must be provided together")

        active_refiner = refiner if refine and refiner is not None else None
        steps = _validate_steps(
            active_refiner.num_inference_steps
            if active_refiner is not None
            else num_inference_steps
        )
        noise_std = validate_history_noise_std(
            active_refiner.history_noise_std
            if active_refiner is not None
            else history_noise_std
        )
        resolved_sampler = (
            active_refiner.sampler if active_refiner is not None else sampler
        )
        if (
            not isinstance(resolved_sampler, str)
            or resolved_sampler not in REFINEMENT_SAMPLER_MODES
        ):
            raise ValueError(
                f"sampler must be one of {REFINEMENT_SAMPLER_MODES}, "
                f"got {resolved_sampler!r}"
            )
        if refine and resolved_sampler != "auto":
            _validate_sampler_step_pairing(resolved_sampler, steps)
        source_checkpoint = (
            active_refiner.checkpoint_path
            if active_refiner is not None
            else checkpoint_path
        )
        resolved_checkpoint = (
            Path(source_checkpoint) if source_checkpoint is not None else None
        )
        resolved_device = (
            active_refiner.device if active_refiner is not None else device
        )

        self.checkpoint_path = resolved_checkpoint
        self.device = resolved_device
        self.num_inference_steps = steps
        self.history_noise_std = noise_std
        self.sampler = resolved_sampler
        self._seed = validated_seed
        self.refine_enabled = refine

        self._refiner: HoleRefiner | None
        if not refine:
            self._refiner = None
        elif refiner is not None:
            self._refiner = refiner
            self._refiner.seed = validated_seed
        else:
            self._refiner = HoleRefiner(
                checkpoint_path=self.checkpoint_path,
                device=resolved_device,
                num_inference_steps=steps,
                history_noise_std=noise_std,
                sampler=resolved_sampler,
                seed=validated_seed,
                model=model,
                vae=vae,
            )

    @property
    def seed(self) -> int:
        return self._seed

    @seed.setter
    def seed(self, value: int) -> None:
        validated = _validate_seed(value)
        self._seed = validated
        if self._refiner is not None:
            self._refiner.seed = validated

    @property
    def config(self) -> HeadlessRefinementConfig:
        refiner = self._refiner if self.refine_enabled else None
        return HeadlessRefinementConfig(
            checkpoint_path=(
                refiner.checkpoint_path
                if refiner is not None
                else self.checkpoint_path
            ),
            device=refiner.device if refiner is not None else self.device,
            num_inference_steps=(
                refiner.num_inference_steps
                if refiner is not None
                else self.num_inference_steps
            ),
            history_noise_std=(
                refiner.history_noise_std
                if refiner is not None
                else self.history_noise_std
            ),
            sampler=refiner.sampler if refiner is not None else self.sampler,
            seed=self._seed,
            refine=self.refine_enabled,
        )

    def reset(self, *, seed: int | None = None) -> int:
        """Reset episode seed and synchronize the underlying refiner if active."""
        if seed is not None:
            self.seed = _validate_seed(seed)
        return self._seed

    def preload(self) -> None:
        """Load weights and validate checkpoint/step pairing when refinement is enabled."""
        if self._refiner is not None:
            self._refiner.preload()

    def _observed_only_frame(
        self,
        rendered_rgb: np.ndarray,
        action_name: str,
        action_index: int,
        *,
        pixel_mask: np.ndarray | None = None,
    ) -> RefinedFrame:
        if (
            not isinstance(rendered_rgb, np.ndarray)
            or rendered_rgb.ndim != 3
            or rendered_rgb.shape[2] != 3
        ):
            raise ValueError("rendered_rgb must be an [H, W, 3] numpy array")
        if rendered_rgb.dtype != np.dtype(np.uint8):
            raise TypeError(
                f"rendered_rgb must have dtype uint8, got {rendered_rgb.dtype}"
            )
        height, width = rendered_rgb.shape[:2]
        if pixel_mask is None:
            holes = pixel_hole_mask(rendered_rgb)
        else:
            if not isinstance(pixel_mask, np.ndarray):
                raise TypeError(
                    f"pixel_mask must be a numpy array, got {type(pixel_mask).__name__}"
                )
            if pixel_mask.dtype != np.dtype(bool):
                raise TypeError(
                    f"pixel_mask must have dtype bool, got {pixel_mask.dtype}"
                )
            if pixel_mask.ndim != 2 or pixel_mask.shape != (height, width):
                raise ValueError(
                    f"pixel_mask must have shape {(height, width)}, got {pixel_mask.shape}"
                )
            holes = pixel_mask.copy()

        started = time.perf_counter()
        latent_mask = latent_hole_mask(holes, latent_size=HOLE_LATENT_SIZE)
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
        metadata: dict[str, Any] = {
            "action": action_name,
            "action_index": action_index,
            "latent_grid": [HOLE_LATENT_SIZE, HOLE_LATENT_SIZE],
            "pixel_shape": [int(height), int(width)],
            "generated": {
                "label": OBSERVED_ONLY_LABEL,
                "filled": False,
                "reason": "observed_only",
                "pixel_fraction": float(holes.mean()),
                "latent_fraction": float(latent_mask.mean()),
                "bbox": hole_bbox(holes),
                "latent_cells": int(latent_mask.sum()),
                "detail": None,
            },
            "elapsed_ms": elapsed_ms,
            "refine_ms": None,
            "num_inference_steps": None,
            "sampler": None,
            "seed": self._seed,
            "history_noise_std": self.history_noise_std,
            "refine": False,
        }
        return RefinedFrame(
            frame=rendered_rgb.copy(),
            pixel_hole_mask=holes,
            latent_hole_mask=latent_mask,
            generated_mask=np.zeros_like(holes),
            metadata=metadata,
        )

    def refine(
        self,
        rendered_rgb: np.ndarray,
        action: str | int | np.integer,
        *,
        pixel_mask: np.ndarray | None = None,
    ) -> RefinedFrame:
        """Refine rendered holes synchronously or return observed geometry only."""
        action_name, action_index = _resolve_action(action)
        if not self.refine_enabled:
            return self._observed_only_frame(
                rendered_rgb,
                action_name,
                action_index,
                pixel_mask=pixel_mask,
            )
        if self._refiner is None:  # pragma: no cover - invariant from __init__
            raise RuntimeError("refine=True requires an active HoleRefiner")
        self._refiner.seed = self._seed
        result = self._refiner.refine(
            rendered_rgb, action_name, pixel_mask=pixel_mask
        )
        metadata = dict(result.metadata)
        metadata["history_noise_std"] = self._refiner.history_noise_std
        metadata["refine"] = True
        return RefinedFrame(
            frame=result.frame,
            pixel_hole_mask=result.pixel_hole_mask,
            latent_hole_mask=result.latent_hole_mask,
            generated_mask=result.generated_mask,
            metadata=metadata,
        )


HeadlessRefiner = HeadlessRefinementAdapter


def refine_action_sequence(
    adapter: HeadlessRefinementAdapter,
    sequence: Iterable[tuple[np.ndarray, str | int] | tuple[np.ndarray, str | int, np.ndarray | None]],
    *,
    seed: int | None = None,
) -> list[RefinedFrame]:
    """Run a fixed sequence of ``(rendered_rgb, action[, pixel_mask])`` headlessly."""
    if seed is not None:
        adapter.reset(seed=seed)
    outputs: list[RefinedFrame] = []
    for item in sequence:
        if len(item) == 2:
            frame, action = item
            mask = None
        elif len(item) == 3:
            frame, action, mask = item
        else:
            raise ValueError(
                f"sequence items must be (frame, action) or (frame, action, mask), got len={len(item)}"
            )
        outputs.append(adapter.refine(frame, action, pixel_mask=mask))
    return outputs
