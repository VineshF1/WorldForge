"""DiT refinement hook for unobserved renderer regions.

Renderer geometry controls the camera; the DiT refines unobserved hole pixels only.
The refinement context is the current observed renderer latent (repeated across the
context window) -- never previously generated hole pixels -- and generated fill is
output-only: it never mutates scene geometry or becomes the source of future camera
frames. RESET and new scenes clear refinement state so stale context is not reused.

The mask contract matches ``models.dit.refine``: ``True`` means an unobserved
hole on the ``16x16`` latent grid; pixel masks are max-pooled per latent cell.
The adapter encodes the rendered frame with the frozen SD VAE, asks Pavan's
``refine_latents`` to synthesize the hole conditioned on the action index, and
composites only hole pixels so observed pixels stay exactly as rendered.
Missing model modules, checkpoints, or VAE weights fall back to the observed
renderer frame with the unobserved region marked as unfilled, never a silently
faked fill.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .hole_mask import (
    HOLE_LATENT_SIZE,
    hole_bbox,
    latent_hole_mask,
    pixel_hole_mask,
)

ACTION_INDICES: dict[str, int] = {
    "NONE": 0,
    "MOVE_FORWARD": 1,
    "MOVE_BACKWARD": 2,
    "TURN_LEFT": 3,
    "TURN_RIGHT": 4,
    "PICK_OBJECT": 5,
    "STOP": 6,
    "RESET": 7,
}
REFINEMENT_SAMPLER_MODES = ("auto", "ddim", "consistency")
OBSERVED_CONTEXT_FRAMES = 4
REFINE_FRAME_SIZE = HOLE_LATENT_SIZE * 8
NO_HOLE_LABEL = "no generated region (mask empty; observed geometry preserved)"
MODEL_UNAVAILABLE_LABEL = "unobserved renderer region (model unavailable; not filled)"
PENDING_LABEL = "unobserved renderer region (refinement pending; observed geometry shown)"
REFINEMENT_FAILED_LABEL = "unobserved renderer region (refinement failed; not filled)"
_ENGINE_CACHE: dict[tuple[str, str], tuple[Any, Any]] = {}


class ModelUnavailableError(RuntimeError):
    """The DiT checkpoint, VAE, or model modules are not available."""


class RefinementPairingError(ValueError):
    """The resolved sampler and inference step count are not a selected pair."""


def _validate_sampler_step_pairing(sampler: str, num_inference_steps: int) -> None:
    """Reject unmeasured or quality-gate-failing sampler/step pairings."""
    if sampler == "consistency" and num_inference_steps != 4:
        raise RefinementPairingError(
            "mis-paired refinement config: the consistency student requires "
            f"num_inference_steps=4, got {num_inference_steps}"
        )
    if sampler == "ddim" and num_inference_steps == 4:
        raise RefinementPairingError(
            "mis-paired refinement config: the legacy DDIM teacher cannot use "
            "num_inference_steps=4 (fails the quality gate); use 8 steps"
        )


@dataclass(frozen=True)
class RefinedFrame:
    """Composited output frame, masks, and JSON-serializable generation metadata."""

    frame: np.ndarray
    pixel_hole_mask: np.ndarray
    latent_hole_mask: np.ndarray
    generated_mask: np.ndarray
    metadata: dict[str, Any]


def frame_metadata_message(metadata: dict[str, Any], frame_index: int) -> dict[str, Any]:
    """Wrap refinement metadata in the DataChannel frame message envelope."""
    return {"type": "frame", "frame_index": int(frame_index), **metadata}


def _resolve_device(device: str, torch_module: Any) -> str:
    """Resolve ``auto`` to ``cuda`` when a CUDA GPU is available, otherwise ``cpu``."""
    if device != "auto":
        return device
    cuda = getattr(torch_module, "cuda", None)
    is_available = getattr(cuda, "is_available", None)
    try:
        return "cuda" if callable(is_available) and is_available() else "cpu"
    except Exception:  # noqa: BLE001 - a failed GPU probe must fall back to CPU
        return "cpu"


def _load_refinement_api() -> dict[str, Any]:
    try:
        import torch

        from models.dit.checkpoint import load_checkpoint
        from models.dit.refine import decode_refined_frame, refine_latents
        from models.vae.sdvae import SDVAE
    except Exception as exc:
        raise ModelUnavailableError(
            f"DiT refinement modules are unavailable: {exc}"
        ) from exc
    return {
        "torch": torch,
        "load_checkpoint": load_checkpoint,
        "decode_refined_frame": decode_refined_frame,
        "refine_latents": refine_latents,
        "SDVAE": SDVAE,
    }


class HoleRefiner:
    """Lazily load Pavan's DiT/VAE and refine unobserved renderer pixels.

    ``device="auto"`` selects CUDA when available and falls back to CPU.
    """

    def __init__(
        self,
        *,
        checkpoint_path: str | Path | None = None,
        device: str = "auto",
        num_inference_steps: int = 8,
        history_noise_std: float = 0.0,
        sampler: str = "auto",
        seed: int = 42,
        model: Any | None = None,
        vae: Any | None = None,
    ) -> None:
        if isinstance(num_inference_steps, bool) or not isinstance(num_inference_steps, int):
            raise TypeError("num_inference_steps must be an integer")
        if num_inference_steps < 1:
            raise ValueError(f"num_inference_steps must be >= 1, got {num_inference_steps}")
        if isinstance(history_noise_std, bool) or not isinstance(
            history_noise_std, (int, float)
        ):
            raise TypeError("history_noise_std must be a number")
        history_noise_std = float(history_noise_std)
        if not math.isfinite(history_noise_std) or history_noise_std < 0.0:
            raise ValueError(
                f"history_noise_std must be finite and >= 0, got {history_noise_std}"
            )
        if not isinstance(sampler, str) or sampler not in REFINEMENT_SAMPLER_MODES:
            raise ValueError(
                f"sampler must be one of {REFINEMENT_SAMPLER_MODES}, got {sampler!r}"
            )
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed must be an integer")
        if (model is None) != (vae is None):
            raise ValueError("model and vae must be provided together")
        if not isinstance(device, str) or not device.strip():
            raise ValueError("device must be a non-empty string such as 'auto', 'cpu', or 'cuda'")

        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None
        self.device = device
        self.num_inference_steps = num_inference_steps
        self.history_noise_std = history_noise_std
        self.sampler = sampler
        self.seed = seed
        self._model = model
        self._vae = vae
        self._loaded: dict[str, Any] | None = None
        self._unavailable: str | None = None
        self._resolved_device: str | None = None

    @property
    def resolved_device(self) -> str | None:
        """Device actually selected for model/VAE loading, once resolved."""
        return self._resolved_device

    def _configured_sampler(self, model: Any | None = None) -> str | None:
        """Resolve the sampler without fabricating one before it is known.

        Explicit ``ddim``/``consistency`` selections are reported even while
        unloaded. ``auto`` stays ``None`` until a model is loaded or injected
        and its ``refinement_sampler`` metadata is available.
        """
        if self.sampler != "auto":
            return self.sampler
        candidate = model
        if candidate is None and self._loaded is not None:
            candidate = self._loaded.get("model")
        if candidate is None:
            candidate = self._model
        if candidate is None:
            return None
        value = getattr(candidate, "refinement_sampler", "ddim")
        return value if value in ("ddim", "consistency") else "ddim"

    def _ensure_loaded(self) -> dict[str, Any]:
        if self._loaded is not None:
            return self._loaded
        if self._unavailable is not None:
            raise ModelUnavailableError(self._unavailable)
        injected = self._model is not None and self._vae is not None
        if not injected:
            if self.checkpoint_path is None:
                self._unavailable = (
                    "no DiT checkpoint configured (set WORLDFORGE_DIT_CHECKPOINT)"
                )
                raise ModelUnavailableError(self._unavailable)
            if not self.checkpoint_path.is_file():
                self._unavailable = f"DiT checkpoint not found: {self.checkpoint_path}"
                raise ModelUnavailableError(self._unavailable)
        try:
            api = _load_refinement_api()
        except ModelUnavailableError as exc:
            self._unavailable = str(exc)
            raise
        except Exception as exc:
            self._unavailable = f"DiT refinement modules are unavailable: {exc}"
            raise ModelUnavailableError(self._unavailable) from exc
        try:
            if injected:
                model, vae = self._model, self._vae
            else:
                resolved_device = _resolve_device(self.device, api["torch"])
                self._resolved_device = resolved_device
                cache_key = (str(self.checkpoint_path.resolve()), resolved_device)
                cached = _ENGINE_CACHE.get(cache_key)
                if cached is not None:
                    model, vae = cached
                else:
                    try:
                        model, _meta = api["load_checkpoint"](
                            self.checkpoint_path, device=resolved_device
                        )
                        vae = api["SDVAE"](device=resolved_device)
                    except Exception as exc:
                        raise ModelUnavailableError(
                            f"failed to load DiT checkpoint or VAE: {exc}"
                        ) from exc
                    _ENGINE_CACHE[cache_key] = (model, vae)
            latent_size = getattr(getattr(model, "config", None), "latent_size", None)
            if latent_size is not None and latent_size != HOLE_LATENT_SIZE:
                raise ValueError(
                    f"DiT latent_size must be {HOLE_LATENT_SIZE}, got {latent_size}"
                )
            resolved_sampler = self._configured_sampler(model)
            if resolved_sampler is None:  # pragma: no cover - model is present
                raise RefinementPairingError(
                    "could not resolve refinement sampler from model metadata"
                )
            _validate_sampler_step_pairing(
                resolved_sampler, self.num_inference_steps
            )
        except ModelUnavailableError as exc:
            self._unavailable = str(exc)
            raise

        self._loaded = {**api, "model": model, "vae": vae}
        return self._loaded

    def preload(self) -> None:
        """Load the checkpoint and SD VAE once so the first turn does not pay for it."""
        self._ensure_loaded()

    def _metadata(
        self,
        action: str,
        action_index: int,
        pixel_mask: np.ndarray,
        latent_mask: np.ndarray,
        *,
        label: str,
        filled: bool,
        reason: str,
        detail: str | None,
        elapsed_ms: float,
        refine_ms: float | None = None,
        sampler: str | None = None,
    ) -> dict[str, Any]:
        return {
            "action": action,
            "action_index": action_index,
            "latent_grid": [HOLE_LATENT_SIZE, HOLE_LATENT_SIZE],
            "pixel_shape": [int(pixel_mask.shape[0]), int(pixel_mask.shape[1])],
            "generated": {
                "label": label,
                "filled": filled,
                "reason": reason,
                "pixel_fraction": float(pixel_mask.mean()),
                "latent_fraction": float(latent_mask.mean()),
                "bbox": hole_bbox(pixel_mask),
                "latent_cells": int(latent_mask.sum()),
                "detail": detail,
            },
            "elapsed_ms": round(elapsed_ms, 3),
            "refine_ms": None if refine_ms is None else round(refine_ms, 3),
            "num_inference_steps": self.num_inference_steps,
            "sampler": sampler if sampler is not None else self._configured_sampler(),
            "seed": self.seed,
        }

    def _prepare(
        self,
        rendered_rgb: np.ndarray,
        action: str,
        pixel_mask: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        if (
            not isinstance(rendered_rgb, np.ndarray)
            or rendered_rgb.ndim != 3
            or rendered_rgb.shape[2] != 3
        ):
            raise ValueError("rendered_rgb must be an [H, W, 3] numpy array")
        if rendered_rgb.dtype != np.dtype(np.uint8):
            raise TypeError(f"rendered_rgb must have dtype uint8, got {rendered_rgb.dtype}")
        if not isinstance(action, str) or action not in ACTION_INDICES:
            raise ValueError(
                f"action must be one of {tuple(ACTION_INDICES)}, got {action!r}"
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
                raise TypeError(f"pixel_mask must have dtype bool, got {pixel_mask.dtype}")
            if pixel_mask.ndim != 2:
                raise ValueError(
                    f"pixel_mask must be 2D, got shape {tuple(pixel_mask.shape)}"
                )
            if pixel_mask.shape != (height, width):
                raise ValueError(
                    f"pixel_mask shape {tuple(pixel_mask.shape)} does not match frame "
                    f"shape {(height, width)}"
                )
            holes = pixel_mask.copy()
        latent_mask = latent_hole_mask(holes, latent_size=HOLE_LATENT_SIZE)
        return holes, latent_mask, ACTION_INDICES[action]

    def _unfilled_result(
        self,
        rendered_rgb: np.ndarray,
        holes: np.ndarray,
        latent_mask: np.ndarray,
        action: str,
        action_index: int,
        started: float,
        *,
        label: str,
        reason: str,
        detail: str | None,
        generated: bool,
    ) -> RefinedFrame:
        metadata = self._metadata(
            action,
            action_index,
            holes,
            latent_mask,
            label=label,
            filled=False,
            reason=reason,
            detail=detail,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )
        return RefinedFrame(
            frame=rendered_rgb.copy(),
            pixel_hole_mask=holes,
            latent_hole_mask=latent_mask,
            generated_mask=holes.copy() if generated else np.zeros_like(holes),
            metadata=metadata,
        )

    def quick_result(
        self,
        rendered_rgb: np.ndarray,
        action: str,
        *,
        pixel_mask: np.ndarray | None = None,
    ) -> RefinedFrame:
        """Return mask-only metadata immediately; mark real work as ``refining``."""
        holes, latent_mask, action_index = self._prepare(rendered_rgb, action, pixel_mask)
        started = time.perf_counter()
        if not holes.any():
            return self._unfilled_result(
                rendered_rgb,
                holes,
                latent_mask,
                action,
                action_index,
                started,
                label=NO_HOLE_LABEL,
                reason="mask_empty",
                detail=None,
                generated=False,
            )
        if self._unavailable is not None:
            return self._unfilled_result(
                rendered_rgb,
                holes,
                latent_mask,
                action,
                action_index,
                started,
                label=MODEL_UNAVAILABLE_LABEL,
                reason="model_unavailable",
                detail=self._unavailable,
                generated=True,
            )
        injected = self._model is not None and self._vae is not None
        if not injected and self._loaded is None:
            if self.checkpoint_path is None:
                return self._unfilled_result(
                    rendered_rgb,
                    holes,
                    latent_mask,
                    action,
                    action_index,
                    started,
                    label=MODEL_UNAVAILABLE_LABEL,
                    reason="model_unavailable",
                    detail="no DiT checkpoint configured (set WORLDFORGE_DIT_CHECKPOINT)",
                    generated=True,
                )
            if not self.checkpoint_path.is_file():
                return self._unfilled_result(
                    rendered_rgb,
                    holes,
                    latent_mask,
                    action,
                    action_index,
                    started,
                    label=MODEL_UNAVAILABLE_LABEL,
                    reason="model_unavailable",
                    detail=f"DiT checkpoint not found: {self.checkpoint_path}",
                    generated=True,
                )
        return self._unfilled_result(
            rendered_rgb,
            holes,
            latent_mask,
            action,
            action_index,
            started,
            label=PENDING_LABEL,
            reason="refining",
            detail=None,
            generated=True,
        )

    def failure_result(
        self,
        rendered_rgb: np.ndarray,
        action: str,
        detail: str,
        *,
        pixel_mask: np.ndarray | None = None,
    ) -> RefinedFrame:
        """Observed-frame fallback for an unexpected refinement error."""
        holes, latent_mask, action_index = self._prepare(rendered_rgb, action, pixel_mask)
        started = time.perf_counter()
        return self._unfilled_result(
            rendered_rgb,
            holes,
            latent_mask,
            action,
            action_index,
            started,
            label=REFINEMENT_FAILED_LABEL,
            reason="refinement_failed",
            detail=detail,
            generated=True,
        )

    def refine(
        self,
        rendered_rgb: np.ndarray,
        action: str,
        *,
        pixel_mask: np.ndarray | None = None,
    ) -> RefinedFrame:
        """Refine rendered holes for ``action`` and return the composited frame."""
        holes, latent_mask, action_index = self._prepare(rendered_rgb, action, pixel_mask)
        height, width = rendered_rgb.shape[:2]
        started = time.perf_counter()

        if not holes.any():
            return self._unfilled_result(
                rendered_rgb,
                holes,
                latent_mask,
                action,
                action_index,
                started,
                label=NO_HOLE_LABEL,
                reason="mask_empty",
                detail=None,
                generated=False,
            )

        try:
            api = self._ensure_loaded()
        except ModelUnavailableError as exc:
            return self._unfilled_result(
                rendered_rgb,
                holes,
                latent_mask,
                action,
                action_index,
                started,
                label=MODEL_UNAVAILABLE_LABEL,
                reason="model_unavailable",
                detail=str(exc),
                generated=True,
            )

        torch = api["torch"]
        model = api["model"]
        vae = api["vae"]
        with torch.no_grad():
            resized = Image.fromarray(rendered_rgb).resize(
                (REFINE_FRAME_SIZE, REFINE_FRAME_SIZE), Image.Resampling.BILINEAR
            )
            pixels = np.asarray(resized, dtype=np.float32) / 127.5 - 1.0
            frame_tensor = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0)
            observed_latent = vae.encode(frame_tensor)[0]
            context = observed_latent.unsqueeze(0).expand(
                OBSERVED_CONTEXT_FRAMES, -1, -1, -1
            )
            latent_tensor = torch.from_numpy(np.ascontiguousarray(latent_mask))
            refine_result = api["refine_latents"](
                model,
                context,
                action_index,
                latent_tensor,
                observed_latent=observed_latent,
                renderer_metadata={
                    "source": "backend.app.refinement",
                    "action": action,
                    "action_index": action_index,
                    "pixel_shape": [height, width],
                    "latent_grid": [HOLE_LATENT_SIZE, HOLE_LATENT_SIZE],
                },
                num_inference_steps=self.num_inference_steps,
                seed=self.seed,
                history_noise_std=self.history_noise_std,
                sampler=None if self.sampler == "auto" else self.sampler,
            )
            decoded = api["decode_refined_frame"](
                refine_result["refined_latent"], vae, hole_mask=latent_tensor
            )
            refined = decoded["frame"].detach().cpu().clamp(-1.0, 1.0)
            refined_rgb = (
                ((refined + 1.0) * 127.5)
                .round()
                .to(torch.uint8)
                .permute(1, 2, 0)
                .numpy()
            )
        refined_image = Image.fromarray(refined_rgb).resize(
            (width, height), Image.Resampling.BILINEAR
        )
        refined_pixels = np.asarray(refined_image, dtype=np.uint8)

        # Preserve every observed pixel verbatim; only renderer holes take DiT output.
        composed = rendered_rgb.copy()
        composed[holes] = refined_pixels[holes]

        label = str(
            refine_result.get("generated_label")
            or decoded.get("generated_label")
            or "generated (DiT hole refinement)"
        )
        refine_ms = float(refine_result.get("elapsed_ms", 0.0))
        refine_meta = refine_result.get("renderer_metadata")
        sampler_used = (
            refine_meta.get("sampler")
            if isinstance(refine_meta, dict)
            else None
        ) or self._configured_sampler(model)
        metadata = self._metadata(
            action,
            action_index,
            holes,
            latent_mask,
            label=label,
            filled=True,
            reason="refined",
            detail=None,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            refine_ms=refine_ms,
            sampler=str(sampler_used),
        )
        return RefinedFrame(
            frame=composed,
            pixel_hole_mask=holes,
            latent_hole_mask=latent_mask,
            generated_mask=holes.copy(),
            metadata=metadata,
        )
