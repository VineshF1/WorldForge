"""Unit tests for models.vae.encode_dataset."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from models.vae.encode_dataset import encode_episodes
from models.vae.encode_dataset import main as encode_main
from models.vae.latent_io import REQUIRED_KEYS, load_latents


class _FakeVAE:
    """Deterministic fake VAE that downsamples frames spatially by 8 into 4 channels."""

    def __init__(self, model_id: str = "fake/sd-vae", latent_scale: float = 0.18215) -> None:
        self.model_id = model_id
        self.latent_scale = latent_scale
        self.batch_sizes: list[int] = []

    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        self.batch_sizes.append(frames.shape[0])
        b, _c, h, w = frames.shape
        out_h, out_w = h // 8, w // 8
        # Average pool RGB to 1 channel, then repeat deterministically across 4 latent channels.
        pooled = torch.nn.functional.avg_pool2d(frames[:, :1], kernel_size=8, stride=8)
        base = pooled.repeat(1, 4, 1, 1)
        assert base.shape == (b, 4, out_h, out_w)
        return (base * self.latent_scale).to(torch.float32)


def _write_episode_fixture(
    root: Path,
    ep_id: str,
    action_names: list[str],
    image_size: tuple[int, int] = (64, 64),
) -> dict[str, object]:
    ep_dir = root / ep_id
    frames_dir = ep_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    actions_entries = []
    for idx, name in enumerate(action_names):
        rgb = np.full((image_size[1], image_size[0], 3), (idx * 37) % 255, dtype=np.uint8)
        Image.fromarray(rgb).save(frames_dir / f"{idx:06d}.png")
        actions_entries.append({"frame": idx, "action": name})

    (ep_dir / "actions.json").write_text(
        json.dumps({"episode_id": ep_id, "fps": 10, "actions": actions_entries}, indent=2),
        encoding="utf-8",
    )
    return {
        "id": ep_id,
        "dir": ep_id,
        "num_frames": len(action_names),
        "num_actions": len(action_names),
    }


def _write_manifest(
    path: Path,
    episodes: list[dict[str, object]],
    action_space: list[str] | None = None,
) -> None:
    manifest = {
        "version": "1.0",
        "source": {"env_id": "AI2-THOR/FloorPlan10", "policy": "random", "seed": 0},
        "fps": 10,
        "frame_size": [128, 128],
        "action_space": action_space
        or [
            "NONE",
            "MOVE_FORWARD",
            "MOVE_BACKWARD",
            "TURN_LEFT",
            "TURN_RIGHT",
            "PICK_OBJECT",
            "STOP",
            "RESET",
        ],
        "episodes": episodes,
    }
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def test_encode_episodes_roundtrip_and_contract(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    out_dir = tmp_path / "latents"
    manifest_path = tmp_path / "manifest.json"

    ep1 = _write_episode_fixture(
        raw_root,
        "ep_0001",
        ["RESET", "NONE", "MOVE_FORWARD", "TURN_LEFT", "PICK_OBJECT"],
        image_size=(64, 64),
    )
    ep2 = _write_episode_fixture(
        raw_root,
        "ep_0002",
        ["RESET", "TURN_RIGHT", "MOVE_BACKWARD"],
    )
    _write_manifest(manifest_path, [ep1, ep2])

    fake_vae = _FakeVAE()
    results = encode_episodes(
        manifest_path,
        raw_root,
        out_dir,
        batch_size=2,
        limit=1,
        frame_size=(128, 128),
        vae=fake_vae,
    )

    assert len(results) == 1
    assert results[0]["status"] == "encoded"
    assert fake_vae.batch_sizes == [2, 2, 1]

    npz_path = out_dir / "ep_0001.npz"
    assert npz_path.is_file()
    assert not npz_path.with_suffix(".tmp.npz").exists()
    assert not (out_dir / "ep_0002.npz").exists()

    loaded = load_latents(npz_path)
    assert set(loaded.keys()) == set(REQUIRED_KEYS)
    assert loaded["latents"].shape == (5, 4, 16, 16)
    assert loaded["latents"].dtype == np.float32
    assert np.array_equal(loaded["actions"], np.array([7, 0, 1, 3, 5], dtype=np.int64))
    assert np.array_equal(loaded["frame_indices"], np.array([0, 1, 2, 3, 4], dtype=np.int64))
    assert np.isclose(loaded["latent_scale"], np.float32(0.18215))
    assert loaded["vae_model"] == "fake/sd-vae"
    assert loaded["source_episode"] == "ep_0001"


def test_encode_episodes_skip_unless_overwrite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_root = tmp_path / "raw"
    out_dir = tmp_path / "latents"
    manifest_path = tmp_path / "manifest.json"

    ep1 = _write_episode_fixture(raw_root, "ep_0001", ["RESET", "NONE", "MOVE_FORWARD"])
    _write_manifest(
        manifest_path,
        [ep1],
        action_space=[
            "NONE",
            "MOVE_FORWARD",
            "MOVE_BACKWARD",
            "TURN_LEFT",
            "TURN_RIGHT",
            "PICK_OBJECT",
            "STOP",
            "RESET",
        ],
    )

    fake_vae = _FakeVAE()
    monkeypatch.setattr("models.vae.encode_dataset.SDVAE", lambda **_kwargs: fake_vae)

    assert (
        encode_main(
            [
                "--manifest",
                str(manifest_path),
                "--root",
                str(raw_root),
                "--out",
                str(out_dir),
                "--batch-size",
                "2",
                "--frame-size",
                "128",
            ]
        )
        == 0
    )
    assert fake_vae.batch_sizes == [2, 1]

    # Second run without --overwrite skips without calling vae.encode again.
    skipped = encode_episodes(manifest_path, raw_root, out_dir, overwrite=False, vae=fake_vae)
    assert skipped[0]["status"] == "skipped"
    assert fake_vae.batch_sizes == [2, 1]

    # With --overwrite it re-encodes.
    overwritten = encode_episodes(manifest_path, raw_root, out_dir, overwrite=True, vae=fake_vae)
    assert overwritten[0]["status"] == "encoded"
    assert fake_vae.batch_sizes == [2, 1, 3]


def test_encode_episodes_rejects_reordered_action_space(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    out_dir = tmp_path / "latents"
    manifest_path = tmp_path / "manifest.json"

    ep1 = _write_episode_fixture(raw_root, "ep_0001", ["RESET", "NONE"])
    _write_manifest(
        manifest_path,
        [ep1],
        action_space=[
            "NONE",
            "TURN_LEFT",
            "MOVE_FORWARD",
            "MOVE_BACKWARD",
            "TURN_RIGHT",
            "PICK_OBJECT",
            "STOP",
            "RESET",
        ],
    )

    with pytest.raises(ValueError, match="action_space order mismatch"):
        encode_episodes(manifest_path, raw_root, out_dir, vae=_FakeVAE())
