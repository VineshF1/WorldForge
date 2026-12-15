"""PyTorch context-window loader for contract latent episodes.

This module consumes only the ``.npz`` latents from ``contracts.md`` section 5
(``latents``, ``actions``, ``frame_indices``, ``latent_scale``, ``vae_model``,
``source_episode``); it never reads PNG frames.

Training sample for context length ``N=4`` (``contracts.md`` section 5)::

    context = latents[t-N+1 : t+1]     # [N, 4, h, w]
    action  = actions[t+1]             # int
    target  = latents[t+1]             # [4, h, w]
    for t in range(N-1, T-1)

Each sample therefore ends its context at frame ``t`` and predicts frame
``t + 1``, conditioned on the action that produced it.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from models.vae.latent_io import load_latents

DEFAULT_CONTEXT = 4


class EpisodeLatents:
    """One episode's latent arrays, validated against the frozen contract."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        payload = load_latents(self.path)
        self.latents: np.ndarray = payload["latents"]
        self.actions: np.ndarray = payload["actions"]
        self.frame_indices: np.ndarray = payload["frame_indices"]
        self.latent_scale: np.float32 = payload["latent_scale"]
        self.vae_model: str = payload["vae_model"]
        self.episode_id: str = payload["source_episode"]

    def __len__(self) -> int:
        return int(self.latents.shape[0])

    @property
    def num_frames(self) -> int:
        """Number of latent frames ``T``."""
        return len(self)

    @property
    def latent_shape(self) -> tuple[int, int, int]:
        """Per-frame latent shape ``(channels, height, width)``."""
        _, channels, height, width = self.latents.shape
        return (channels, height, width)


class ContextWindowDataset(Dataset):
    """Context windows over one or more latent episodes.

    ``episodes`` accepts ``EpisodeLatents`` objects or paths to ``.npz`` files.
    Episodes with fewer than ``context + 1`` latent frames cannot produce a
    sample and are skipped with a ``UserWarning``.
    """

    def __init__(
        self,
        episodes: Iterable[EpisodeLatents | str | Path],
        context: int = DEFAULT_CONTEXT,
    ) -> None:
        if isinstance(context, bool) or not isinstance(context, int):
            raise TypeError("context must be an integer")
        if context < 1:
            raise ValueError(f"context must be at least 1, got {context}")

        self.context = context
        self.episodes: list[EpisodeLatents] = []
        self._index: list[tuple[int, int]] = []

        for episode in episodes:
            if not isinstance(episode, EpisodeLatents):
                episode = EpisodeLatents(episode)

            frame_count = len(episode)
            if frame_count < context + 1:
                warnings.warn(
                    f"episode {episode.episode_id!r} has {frame_count} latent "
                    f"frame(s); context={context} needs at least "
                    f"{context + 1}: skipping",
                    UserWarning,
                    stacklevel=2,
                )
                continue

            episode_index = len(self.episodes)
            self.episodes.append(episode)
            for t in range(context - 1, frame_count - 1):
                self._index.append((episode_index, t))

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, index: int) -> dict[str, object]:
        episode_index, t = self._index[index]
        episode = self.episodes[episode_index]
        start = t - self.context + 1
        action = int(episode.actions[t + 1])

        return {
            "context": torch.from_numpy(episode.latents[start : t + 1]),
            "action": torch.tensor(action, dtype=torch.int64),
            "target": torch.from_numpy(episode.latents[t + 1]),
            "episode_id": episode.episode_id,
            "t": t,
        }


def collate_fn(batch: list[dict[str, object]]) -> dict[str, object]:
    """Stack tensors and keep ``episode_id`` and ``t`` as plain lists."""
    if not batch:
        raise ValueError("cannot collate an empty batch")

    contexts = [sample["context"] for sample in batch]
    actions = [sample["action"] for sample in batch]
    targets = [sample["target"] for sample in batch]
    return {
        "context": torch.stack(contexts),
        "action": torch.stack(actions),
        "target": torch.stack(targets),
        "episode_id": [sample["episode_id"] for sample in batch],
        "t": [sample["t"] for sample in batch],
    }
