"""Shared validation and seeded Gaussian augmentation for DiT context history."""

from __future__ import annotations

import math

import torch

DEFAULT_HISTORY_NOISE_STD = 0.0


def validate_history_noise_std(history_noise_std: float) -> float:
    """Validate that ``history_noise_std`` is a finite non-negative float (rejects bool/NaN/Inf)."""
    if isinstance(history_noise_std, bool):
        raise TypeError("history_noise_std must be a finite non-negative float, got bool")
    if not isinstance(history_noise_std, (int, float)):
        raise TypeError(
            "history_noise_std must be a finite non-negative float, "
            f"got {type(history_noise_std).__name__}"
        )
    value = float(history_noise_std)
    if not math.isfinite(value):
        raise ValueError(f"history_noise_std must be finite, got {history_noise_std!r}")
    if value < 0.0:
        raise ValueError(f"history_noise_std must be >= 0.0, got {value}")
    return value


def apply_history_noise(
    context: torch.Tensor,
    history_noise_std: float,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Add seeded Gaussian noise ``N(0, history_noise_std^2)`` to context history.

    When ``history_noise_std == 0.0``, ``context`` is returned untouched without
    advancing ``generator``, preserving Week 2 behavior and RNG sequences exactly.
    """
    std = validate_history_noise_std(history_noise_std)
    if std == 0.0:
        return context
    noise = torch.randn(context.shape, generator=generator, dtype=context.dtype).to(context.device)
    return context + std * noise
