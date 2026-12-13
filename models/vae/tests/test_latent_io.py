"""Unit tests for models.vae.latent_io."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from models.vae.latent_io import REQUIRED_KEYS, load_latents, save_latents


def _make_sample(num_frames: int = 6) -> dict[str, object]:
    rng = np.random.default_rng(42)
    return {
        "latents": rng.standard_normal((num_frames, 4, 16, 16), dtype=np.float32),
        "actions": np.arange(num_frames, dtype=np.int64) % 8,
        "frame_indices": np.arange(num_frames, dtype=np.int64),
        "latent_scale": 0.18215,
        "vae_model": "stabilityai/sd-vae-ft-mse",
        "source_episode": "ep_0001",
    }


def test_round_trip_synthetic_latents(tmp_path: Path) -> None:
    sample = _make_sample(num_frames=6)
    out_path = tmp_path / "ep_0001.npz"

    saved_path = save_latents(
        out_path,
        sample["latents"],
        sample["actions"],
        sample["frame_indices"],
        sample["latent_scale"],
        sample["vae_model"],
        sample["source_episode"],
    )

    assert saved_path == out_path
    assert out_path.is_file()
    assert not out_path.with_suffix(".tmp.npz").exists()

    loaded = load_latents(out_path)
    assert set(loaded.keys()) == set(REQUIRED_KEYS)

    assert loaded["latents"].shape == (6, 4, 16, 16)
    assert loaded["latents"].dtype == np.float32
    assert np.array_equal(loaded["latents"], sample["latents"])

    assert loaded["actions"].shape == (6,)
    assert loaded["actions"].dtype == np.int64
    assert np.array_equal(loaded["actions"], sample["actions"])

    assert loaded["frame_indices"].shape == (6,)
    assert loaded["frame_indices"].dtype == np.int64
    assert np.array_equal(loaded["frame_indices"], sample["frame_indices"])

    assert loaded["latent_scale"].dtype == np.float32
    assert loaded["latent_scale"].shape == ()
    assert np.isclose(loaded["latent_scale"], np.float32(0.18215))

    assert loaded["vae_model"] == "stabilityai/sd-vae-ft-mse"
    assert loaded["source_episode"] == "ep_0001"


def test_mismatched_action_length_raises(tmp_path: Path) -> None:
    sample = _make_sample(num_frames=6)
    out_path = tmp_path / "mismatch.npz"
    bad_actions = np.zeros((5,), dtype=np.int64)

    with pytest.raises(ValueError, match="Length mismatch"):
        save_latents(
            out_path,
            sample["latents"],
            bad_actions,
            sample["frame_indices"],
            sample["latent_scale"],
            sample["vae_model"],
            sample["source_episode"],
        )

    assert not out_path.exists()
    assert not out_path.with_suffix(".tmp.npz").exists()


@pytest.mark.parametrize("bad_dtype", [np.float64, np.float16, np.int32])
def test_non_float32_latents_rejected(tmp_path: Path, bad_dtype: type[np.generic]) -> None:
    sample = _make_sample(num_frames=4)
    out_path = tmp_path / "bad_dtype.npz"
    bad_latents = sample["latents"].astype(bad_dtype)

    with pytest.raises(ValueError, match="float32"):
        save_latents(
            out_path,
            bad_latents,
            sample["actions"],
            sample["frame_indices"],
            sample["latent_scale"],
            sample["vae_model"],
            sample["source_episode"],
        )


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_nan_and_inf_latents_rejected(tmp_path: Path, bad_value: float) -> None:
    sample = _make_sample(num_frames=4)
    out_path = tmp_path / "non_finite.npz"
    bad_latents = sample["latents"].copy()
    bad_latents[0, 0, 0, 0] = bad_value

    with pytest.raises(ValueError, match="NaN or Inf"):
        save_latents(
            out_path,
            bad_latents,
            sample["actions"],
            sample["frame_indices"],
            sample["latent_scale"],
            sample["vae_model"],
            sample["source_episode"],
        )


def test_load_latents_validates_corrupt_archive(tmp_path: Path) -> None:
    sample = _make_sample(num_frames=4)
    missing_key_path = tmp_path / "missing_key.npz"
    np.savez(
        missing_key_path,
        latents=sample["latents"],
        actions=sample["actions"],
        frame_indices=sample["frame_indices"],
    )

    with pytest.raises(ValueError, match="missing required keys"):
        load_latents(missing_key_path)

    bad_len_path = tmp_path / "bad_len.npz"
    np.savez(
        bad_len_path,
        latents=sample["latents"],
        actions=np.zeros((2,), dtype=np.int64),
        frame_indices=sample["frame_indices"],
        latent_scale=np.float32(0.18215),
        vae_model=np.asarray("stabilityai/sd-vae-ft-mse", dtype=np.str_),
        source_episode=np.asarray("ep_0001", dtype=np.str_),
    )

    with pytest.raises(ValueError, match="Length mismatch"):
        load_latents(bad_len_path)


def test_mismatched_frame_indices_length_raises(tmp_path: Path) -> None:
    sample = _make_sample(num_frames=6)
    out_path = tmp_path / "mismatch_frames.npz"
    bad_frames = np.arange(4, dtype=np.int64)

    with pytest.raises(ValueError, match="Length mismatch"):
        save_latents(
            out_path,
            sample["latents"],
            sample["actions"],
            bad_frames,
            sample["latent_scale"],
            sample["vae_model"],
            sample["source_episode"],
        )

    assert not out_path.exists()
    assert not out_path.with_suffix(".tmp.npz").exists()


@pytest.mark.parametrize("bad_scale", [True, False])
def test_bool_latent_scale_rejected(tmp_path: Path, bad_scale: bool) -> None:
    sample = _make_sample(num_frames=4)
    out_path = tmp_path / "bool_scale.npz"

    with pytest.raises(TypeError, match="float32 scalar"):
        save_latents(
            out_path,
            sample["latents"],
            sample["actions"],
            sample["frame_indices"],
            bad_scale,  # type: ignore[arg-type]
            sample["vae_model"],
            sample["source_episode"],
        )


@pytest.mark.parametrize("bad_scale", [np.nan, np.inf, -np.inf, 1e40])
def test_non_finite_or_overflow_latent_scale_rejected(tmp_path: Path, bad_scale: float) -> None:
    sample = _make_sample(num_frames=4)
    out_path = tmp_path / "bad_scale.npz"

    with pytest.raises(ValueError, match="finite"):
        save_latents(
            out_path,
            sample["latents"],
            sample["actions"],
            sample["frame_indices"],
            bad_scale,
            sample["vae_model"],
            sample["source_episode"],
        )


def test_wrong_channels_and_empty_metadata_rejected(tmp_path: Path) -> None:
    sample = _make_sample(num_frames=4)
    out_path = tmp_path / "bad_shape.npz"
    wrong_channels = np.zeros((4, 3, 16, 16), dtype=np.float32)

    with pytest.raises(ValueError, match="4 channels"):
        save_latents(
            out_path,
            wrong_channels,
            sample["actions"],
            sample["frame_indices"],
            sample["latent_scale"],
            sample["vae_model"],
            sample["source_episode"],
        )

    with pytest.raises(ValueError, match="non-empty"):
        save_latents(
            out_path,
            sample["latents"],
            sample["actions"],
            sample["frame_indices"],
            sample["latent_scale"],
            "   ",
            sample["source_episode"],
        )


def test_failed_overwrite_preserves_existing_file(tmp_path: Path) -> None:
    sample = _make_sample(num_frames=4)
    out_path = tmp_path / "ep_0001.npz"

    save_latents(
        out_path,
        sample["latents"],
        sample["actions"],
        sample["frame_indices"],
        sample["latent_scale"],
        sample["vae_model"],
        sample["source_episode"],
    )

    bad_latents = sample["latents"].copy()
    bad_latents[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        save_latents(
            out_path,
            bad_latents,
            sample["actions"],
            sample["frame_indices"],
            sample["latent_scale"],
            sample["vae_model"],
            sample["source_episode"],
        )

    loaded = load_latents(out_path)
    assert np.array_equal(loaded["latents"], sample["latents"])
    assert not out_path.with_suffix(".tmp.npz").exists()


def test_load_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_latents(tmp_path / "does_not_exist.npz")


def test_out_of_range_frame_indices_raises(tmp_path: Path) -> None:
    sample = _make_sample(num_frames=6)
    out_path = tmp_path / "bad_frame_indices.npz"
    bad_frames = np.array([99, 98, 97, 96, 95, 94], dtype=np.int64)

    with pytest.raises(ValueError, match="frame_indices must be 0..T-1"):
        save_latents(
            out_path,
            sample["latents"],
            sample["actions"],
            bad_frames,
            sample["latent_scale"],
            sample["vae_model"],
            sample["source_episode"],
        )

    np.savez(
        out_path,
        latents=sample["latents"],
        actions=sample["actions"],
        frame_indices=bad_frames,
        latent_scale=np.float32(0.18215),
        vae_model=np.asarray("stabilityai/sd-vae-ft-mse", dtype=np.str_),
        source_episode=np.asarray("ep_0001", dtype=np.str_),
    )
    with pytest.raises(ValueError, match="frame_indices must be 0..T-1"):
        load_latents(out_path)


@pytest.mark.parametrize("bad_action", [-1, 8, 99])
def test_out_of_range_actions_raises(tmp_path: Path, bad_action: int) -> None:
    sample = _make_sample(num_frames=4)
    out_path = tmp_path / "bad_actions.npz"
    bad_actions = np.array([0, 1, bad_action, 2], dtype=np.int64)

    with pytest.raises(ValueError, match="actions must be canonical indices in 0..7"):
        save_latents(
            out_path,
            sample["latents"],
            bad_actions,
            sample["frame_indices"],
            sample["latent_scale"],
            sample["vae_model"],
            sample["source_episode"],
        )

    np.savez(
        out_path,
        latents=sample["latents"],
        actions=bad_actions,
        frame_indices=sample["frame_indices"],
        latent_scale=np.float32(0.18215),
        vae_model=np.asarray("stabilityai/sd-vae-ft-mse", dtype=np.str_),
        source_episode=np.asarray("ep_0001", dtype=np.str_),
    )
    with pytest.raises(ValueError, match="actions must be canonical indices in 0..7"):
        load_latents(out_path)
