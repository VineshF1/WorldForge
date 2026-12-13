"""Atomic, validated NPZ I/O for WorldForge Week 1 SD VAE latents."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

REQUIRED_KEYS = (
    "latents",
    "actions",
    "frame_indices",
    "latent_scale",
    "vae_model",
    "source_episode",
)
SD_VAE_LATENT_CHANNELS = 4


def _validate_array_field(
    name: str,
    value: Any,
    *,
    expected_dtype: np.dtype[Any],
    expected_ndim: int,
) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray, got {type(value).__name__}")
    if value.dtype != expected_dtype:
        raise ValueError(f"{name} must have dtype {expected_dtype}, got {value.dtype}")
    if value.ndim != expected_ndim:
        raise ValueError(f"{name} must be {expected_ndim}D, got {value.ndim}D with shape {value.shape}")
    return value


def _coerce_latent_scale(value: Any) -> np.ndarray:
    if isinstance(value, bool):
        raise TypeError("latent_scale must be a float32 scalar, got bool")
    if isinstance(value, np.ndarray):
        if value.ndim != 0:
            raise ValueError(f"latent_scale must be scalar (0D), got shape {value.shape}")
        if value.dtype != np.float32:
            raise ValueError(f"latent_scale array must have dtype float32, got {value.dtype}")
        scale = value
    elif isinstance(value, (int, float, np.integer, np.floating)):
        try:
            numeric = float(value)
        except OverflowError as exc:
            raise ValueError(f"latent_scale must fit in float32, got {value}") from exc
        if not np.isfinite(numeric) or abs(numeric) > float(np.finfo(np.float32).max):
            raise ValueError(f"latent_scale must be finite and fit in float32, got {value}")
        scale = np.asarray(numeric, dtype=np.float32)
    else:
        raise TypeError(f"latent_scale must be a float32 scalar, got {type(value).__name__}")

    if not np.isfinite(scale):
        raise ValueError(f"latent_scale must be finite, got {scale.item()}")
    return scale


def _coerce_scalar_str(name: str, value: Any) -> str:
    if isinstance(value, np.ndarray):
        if value.ndim != 0 or not np.issubdtype(value.dtype, np.str_):
            raise ValueError(
                f"{name} must be a scalar string, got ndarray(dtype={value.dtype}, shape={value.shape})"
            )
        text = str(value.item())
    elif isinstance(value, str):
        text = value
    else:
        raise TypeError(f"{name} must be a string, got {type(value).__name__}")

    if not text.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return text


def _validate_payload(
    latents: Any,
    actions: Any,
    frame_indices: Any,
    latent_scale: Any,
    vae_model: Any,
    source_episode: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, str]:
    latents_arr = _validate_array_field(
        "latents",
        latents,
        expected_dtype=np.dtype(np.float32),
        expected_ndim=4,
    )
    if latents_arr.shape[0] <= 0 or latents_arr.shape[2] <= 0 or latents_arr.shape[3] <= 0:
        raise ValueError(f"latents must have positive T, H, W dimensions, got {latents_arr.shape}")
    if latents_arr.shape[1] != SD_VAE_LATENT_CHANNELS:
        raise ValueError(
            f"latents must have {SD_VAE_LATENT_CHANNELS} channels, got {latents_arr.shape[1]}"
        )
    if not np.isfinite(latents_arr).all():
        raise ValueError("latents must not contain NaN or Inf values")

    actions_arr = _validate_array_field(
        "actions",
        actions,
        expected_dtype=np.dtype(np.int64),
        expected_ndim=1,
    )
    frame_indices_arr = _validate_array_field(
        "frame_indices",
        frame_indices,
        expected_dtype=np.dtype(np.int64),
        expected_ndim=1,
    )

    if not (latents_arr.shape[0] == actions_arr.shape[0] == frame_indices_arr.shape[0]):
        raise ValueError(
            "Length mismatch: "
            f"latents.shape[0]={latents_arr.shape[0]}, "
            f"actions.shape[0]={actions_arr.shape[0]}, "
            f"frame_indices.shape[0]={frame_indices_arr.shape[0]}"
        )
    if not np.array_equal(frame_indices_arr, np.arange(latents_arr.shape[0], dtype=np.int64)):
        raise ValueError("frame_indices must be 0..T-1")
    if np.any((actions_arr < 0) | (actions_arr > 7)):
        raise ValueError("actions must be canonical indices in 0..7")

    scale_arr = _coerce_latent_scale(latent_scale)
    vae_model_str = _coerce_scalar_str("vae_model", vae_model)
    source_episode_str = _coerce_scalar_str("source_episode", source_episode)

    return (
        latents_arr,
        actions_arr,
        frame_indices_arr,
        scale_arr,
        vae_model_str,
        source_episode_str,
    )


def save_latents(
    path: str | Path,
    latents: np.ndarray,
    actions: np.ndarray,
    frame_indices: np.ndarray,
    latent_scale: float | np.float32 | np.ndarray,
    vae_model: str,
    source_episode: str,
) -> Path:
    """Validate and atomically save episode latents and metadata to an `.npz` file."""
    (
        latents_arr,
        actions_arr,
        frame_indices_arr,
        scale_arr,
        vae_model_str,
        source_episode_str,
    ) = _validate_payload(
        latents,
        actions,
        frame_indices,
        latent_scale,
        vae_model,
        source_episode,
    )

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".tmp.npz")

    try:
        with open(tmp_path, "wb") as fh:
            np.savez(
                fh,
                latents=latents_arr,
                actions=actions_arr,
                frame_indices=frame_indices_arr,
                latent_scale=scale_arr,
                vae_model=np.asarray(vae_model_str, dtype=np.str_),
                source_episode=np.asarray(source_episode_str, dtype=np.str_),
            )
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    return target


def load_latents(path: str | Path) -> dict[str, Any]:
    """Load an episode `.npz` latent file and validate all contract keys, dtypes, and shapes."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Latent file not found: {target}")

    with np.load(target, allow_pickle=False) as archive:
        missing = [key for key in REQUIRED_KEYS if key not in archive.files]
        if missing:
            raise ValueError(f"Latent file {target} is missing required keys: {missing}")

        (
            latents_arr,
            actions_arr,
            frame_indices_arr,
            scale_arr,
            vae_model_str,
            source_episode_str,
        ) = _validate_payload(
            archive["latents"],
            archive["actions"],
            archive["frame_indices"],
            archive["latent_scale"],
            archive["vae_model"],
            archive["source_episode"],
        )

    return {
        "latents": latents_arr,
        "actions": actions_arr,
        "frame_indices": frame_indices_arr,
        "latent_scale": np.float32(scale_arr.item()),
        "vae_model": vae_model_str,
        "source_episode": source_episode_str,
    }
