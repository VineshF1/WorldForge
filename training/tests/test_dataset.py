"""Tests for the context-window latent loader."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from torch.utils.data import DataLoader

from training.dataset import (
    ContextWindowDataset,
    EpisodeLatents,
    collate_fn,
)

FRAMES = 10
CHANNELS = 4
HEIGHT = 8
WIDTH = 8
CONTEXT = 4
ACTIONS = np.array([7, 0, 1, 2, 3, 4, 5, 6, 0, 1], dtype=np.int64)


def write_latents(
    path: Path,
    *,
    frames: int = FRAMES,
    episode_id: str | None = None,
) -> np.ndarray:
    """Write a contract-shaped latent file and return its ``latents`` array."""
    rng = np.random.default_rng(seed=0)
    latents = rng.standard_normal(
        (frames, CHANNELS, HEIGHT, WIDTH)
    ).astype(np.float32)
    np.savez(
        path,
        latents=latents,
        actions=ACTIONS[:frames].copy(),
        frame_indices=np.arange(frames, dtype=np.int64),
        latent_scale=np.float32(0.18215),
        vae_model=np.asarray("sd-vae-ft-mse", dtype=np.str_),
        source_episode=np.asarray(episode_id or path.stem, dtype=np.str_),
    )
    return latents


def test_episode_metadata(tmp_path: Path) -> None:
    latents = write_latents(tmp_path / "ep_0001.npz")

    episode = EpisodeLatents(tmp_path / "ep_0001.npz")

    assert len(episode) == FRAMES
    assert episode.num_frames == FRAMES
    assert episode.latent_shape == (CHANNELS, HEIGHT, WIDTH)
    assert episode.episode_id == "ep_0001"
    assert episode.vae_model == "sd-vae-ft-mse"
    assert float(episode.latent_scale) == pytest.approx(0.18215, rel=1e-6)
    assert episode.frame_indices.tolist() == list(range(FRAMES))
    assert np.array_equal(episode.latents, latents)


def test_length_and_t_values(tmp_path: Path) -> None:
    write_latents(tmp_path / "ep_0001.npz")

    dataset = ContextWindowDataset([tmp_path / "ep_0001.npz"])

    assert dataset.context == CONTEXT
    assert len(dataset) == FRAMES - CONTEXT
    assert [dataset[index]["t"] for index in range(len(dataset))] == list(
        range(CONTEXT - 1, FRAMES - 1)
    )


def test_sample_shapes_and_alignment(tmp_path: Path) -> None:
    latents = write_latents(tmp_path / "ep_0001.npz")

    dataset = ContextWindowDataset([tmp_path / "ep_0001.npz"])

    for index in range(len(dataset)):
        sample = dataset[index]
        t = sample["t"]

        assert sample["context"].shape == (
            CONTEXT,
            CHANNELS,
            HEIGHT,
            WIDTH,
        )
        assert sample["target"].shape == (CHANNELS, HEIGHT, WIDTH)
        assert sample["context"].dtype == torch.float32
        assert sample["target"].dtype == torch.float32
        assert sample["action"].dtype == torch.int64
        assert sample["action"].ndim == 0
        assert sample["action"].item() == int(ACTIONS[t + 1])
        assert sample["episode_id"] == "ep_0001"

        assert t == index + CONTEXT - 1
        assert torch.equal(
            sample["context"],
            torch.from_numpy(latents[t - CONTEXT + 1 : t + 1]),
        )
        assert torch.equal(
            sample["target"],
            torch.from_numpy(latents[t + 1]),
        )


def test_action_alignment_uses_next_frame_action(tmp_path: Path) -> None:
    write_latents(tmp_path / "ep_0001.npz")

    dataset = ContextWindowDataset([tmp_path / "ep_0001.npz"], context=CONTEXT)
    sample = dataset[0]

    assert sample["t"] == CONTEXT - 1
    assert sample["action"].item() == int(ACTIONS[CONTEXT])
    assert sample["action"].item() != int(ACTIONS[sample["t"]])


def test_multiple_episodes_and_dataloader_collate(tmp_path: Path) -> None:
    write_latents(tmp_path / "ep_0001.npz")
    write_latents(tmp_path / "ep_0002.npz")

    dataset = ContextWindowDataset(
        [tmp_path / "ep_0001.npz", tmp_path / "ep_0002.npz"]
    )
    assert len(dataset) == 2 * (FRAMES - CONTEXT)

    loader = DataLoader(
        dataset,
        batch_size=4,
        collate_fn=collate_fn,
    )
    batch = next(iter(loader))

    assert batch["context"].shape == (
        4,
        CONTEXT,
        CHANNELS,
        HEIGHT,
        WIDTH,
    )
    assert batch["action"].shape == (4,)
    assert batch["target"].shape == (4, CHANNELS, HEIGHT, WIDTH)
    assert batch["context"].dtype == torch.float32
    assert batch["action"].dtype == torch.int64
    assert batch["target"].dtype == torch.float32
    assert batch["episode_id"] == ["ep_0001", "ep_0001", "ep_0001", "ep_0001"]
    assert batch["t"] == [CONTEXT - 1, CONTEXT, CONTEXT + 1, CONTEXT + 2]


def test_collate_keeps_ids_and_t_as_lists(tmp_path: Path) -> None:
    write_latents(tmp_path / "ep_0001.npz")
    write_latents(tmp_path / "ep_0002.npz")

    dataset = ContextWindowDataset(
        [tmp_path / "ep_0001.npz", tmp_path / "ep_0002.npz"]
    )
    batch = collate_fn([dataset[0], dataset[-1]])

    assert batch["context"].shape == (
        2,
        CONTEXT,
        CHANNELS,
        HEIGHT,
        WIDTH,
    )
    assert batch["action"].shape == (2,)
    assert batch["target"].shape == (2, CHANNELS, HEIGHT, WIDTH)
    assert isinstance(batch["episode_id"], list)
    assert isinstance(batch["t"], list)
    assert batch["episode_id"] == ["ep_0001", "ep_0002"]
    assert batch["t"] == [CONTEXT - 1, FRAMES - 2]


def test_collate_rejects_empty_batch() -> None:
    with pytest.raises(ValueError, match="empty batch"):
        collate_fn([])


def test_short_episode_is_skipped_with_warning(tmp_path: Path) -> None:
    write_latents(tmp_path / "ep_short.npz", frames=CONTEXT)

    with pytest.warns(UserWarning, match="ep_short.*skipping"):
        dataset = ContextWindowDataset([tmp_path / "ep_short.npz"])

    assert len(dataset) == 0
    assert dataset.episodes == []


def test_minimum_episode_length_yields_one_sample(tmp_path: Path) -> None:
    latents = write_latents(tmp_path / "ep_min.npz", frames=CONTEXT + 1)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        dataset = ContextWindowDataset([tmp_path / "ep_min.npz"])

    assert len(dataset) == 1
    sample = dataset[0]
    assert sample["t"] == CONTEXT - 1
    assert sample["action"].item() == int(ACTIONS[CONTEXT])
    assert torch.equal(
        sample["context"],
        torch.from_numpy(latents[: CONTEXT]),
    )
    assert torch.equal(
        sample["target"],
        torch.from_numpy(latents[CONTEXT]),
    )


def test_context_must_be_positive(tmp_path: Path) -> None:
    write_latents(tmp_path / "ep_0001.npz")

    with pytest.raises(ValueError, match="context must be at least 1"):
        ContextWindowDataset([tmp_path / "ep_0001.npz"], context=0)

    with pytest.raises(ValueError, match="context must be at least 1"):
        ContextWindowDataset([tmp_path / "ep_0001.npz"], context=-2)


def test_context_must_be_integer(tmp_path: Path) -> None:
    write_latents(tmp_path / "ep_0001.npz")

    with pytest.raises(TypeError, match="context must be an integer"):
        ContextWindowDataset([tmp_path / "ep_0001.npz"], context=4.0)


def test_missing_contract_key_raises(tmp_path: Path) -> None:
    path = tmp_path / "bad.npz"
    np.savez(
        path,
        latents=np.zeros(
            (FRAMES, CHANNELS, HEIGHT, WIDTH), dtype=np.float32
        ),
        actions=np.zeros(FRAMES, dtype=np.int64),
        frame_indices=np.arange(FRAMES, dtype=np.int64),
        latent_scale=np.float32(0.18215),
        vae_model=np.asarray("sd-vae-ft-mse", dtype=np.str_),
    )

    with pytest.raises(ValueError, match="missing required keys"):
        EpisodeLatents(path)


def test_wrong_action_dtype_raises(tmp_path: Path) -> None:
    path = tmp_path / "bad.npz"
    np.savez(
        path,
        latents=np.zeros(
            (FRAMES, CHANNELS, HEIGHT, WIDTH), dtype=np.float32
        ),
        actions=np.zeros(FRAMES, dtype=np.float32),
        frame_indices=np.arange(FRAMES, dtype=np.int64),
        latent_scale=np.float32(0.18215),
        vae_model=np.asarray("sd-vae-ft-mse", dtype=np.str_),
        source_episode=np.asarray("ep_bad", dtype=np.str_),
    )

    with pytest.raises(ValueError, match="actions must have dtype int64"):
        EpisodeLatents(path)
