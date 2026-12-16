"""Tests for the documentation sample grid."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from dataset.manifest import ACTION_SPACE
from dataset.sample_grid import (
    COLUMNS,
    GAP,
    LABEL_HEIGHT,
    MAX_GRID_BYTES,
    TILE_SIZE,
    TILES,
    build_grid,
    main,
    select_frames,
)

FPS = 10
ENV_ID = "AI2-THOR/FloorPlan_Train1_1"


def frame_color(index: int) -> tuple[int, int, int]:
    return (10 + index * 7, 40, 60)


def write_episode(root: Path, directory: str, frames: int) -> dict:
    episode_dir = root / directory
    frames_dir = episode_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    for index in range(frames):
        Image.new("RGB", (32, 32), frame_color(index)).save(
            frames_dir / f"{index:06d}.png"
        )

    names = ["RESET"] + ["NONE"] * (frames - 1)
    payload = {
        "episode_id": directory,
        "fps": FPS,
        "actions": [
            {"frame": index, "action": name} for index, name in enumerate(names)
        ],
    }
    (episode_dir / "actions.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "id": directory,
        "dir": directory,
        "num_frames": frames,
        "num_actions": frames,
        "actions_sha256": "0" * 64,
    }


def make_manifest(episodes: list[dict]) -> dict:
    return {
        "version": "1.0",
        "source": {"env_id": ENV_ID, "policy": "random", "seed": 0},
        "fps": FPS,
        "frame_size": [128, 128],
        "action_space": list(ACTION_SPACE),
        "episodes": episodes,
    }


def test_select_frames_is_even_and_inclusive() -> None:
    indices = select_frames(60)

    assert len(indices) == TILES
    assert indices[0] == 0
    assert indices[-1] == 59
    assert indices == sorted(indices)
    assert len(set(indices)) == TILES
    assert all(0 <= index < 60 for index in indices)

    assert select_frames(TILES) == list(range(TILES))


def test_select_frames_rejects_short_episode() -> None:
    with pytest.raises(ValueError, match="needs at least"):
        select_frames(TILES - 1)

    with pytest.raises(ValueError, match="at least 1"):
        select_frames(60, count=0)


def test_build_grid_draws_sixteen_tiles_under_budget(tmp_path: Path) -> None:
    episode = write_episode(tmp_path, "ep_0001", 20)
    out_path = tmp_path / "docs" / "sample_grid.png"

    summary = build_grid(make_manifest([episode]), tmp_path, out_path)

    expected_width = COLUMNS * TILE_SIZE + (COLUMNS + 1) * GAP
    expected_height = COLUMNS * (TILE_SIZE + LABEL_HEIGHT) + (COLUMNS + 1) * GAP
    assert summary["episode_id"] == "ep_0001"
    assert summary["width"] == expected_width
    assert summary["height"] == expected_height
    assert summary["frames"] == select_frames(20)

    assert out_path.is_file()
    assert summary["bytes"] == out_path.stat().st_size
    assert summary["bytes"] < MAX_GRID_BYTES

    with Image.open(out_path) as image:
        assert image.size == (expected_width, expected_height)
        assert image.mode == "RGB"
        rgb = image.convert("RGB")
        sampled = set()
        for position, frame_index in enumerate(summary["frames"]):
            row, column = divmod(position, COLUMNS)
            x = GAP + column * (TILE_SIZE + GAP) + TILE_SIZE // 2
            y = (
                GAP
                + row * (TILE_SIZE + LABEL_HEIGHT + GAP)
                + TILE_SIZE // 2
            )
            pixel = rgb.getpixel((x, y))
            assert pixel == frame_color(frame_index)
            sampled.add(pixel)
        assert len(sampled) == TILES


def test_build_grid_skips_episode_that_is_too_short(tmp_path: Path) -> None:
    short = write_episode(tmp_path, "ep_0001", 5)
    long = write_episode(tmp_path, "ep_0002", 20)

    summary = build_grid(
        make_manifest([short, long]), tmp_path, tmp_path / "grid.png"
    )

    assert summary["episode_id"] == "ep_0002"
    assert len(summary["frames"]) == TILES


def test_build_grid_requires_a_long_enough_episode(tmp_path: Path) -> None:
    episode = write_episode(tmp_path, "ep_0001", 5)

    with pytest.raises(ValueError, match="no episode has at least"):
        build_grid(make_manifest([episode]), tmp_path, tmp_path / "grid.png")


def test_build_grid_rejects_action_count_mismatch(tmp_path: Path) -> None:
    episode = write_episode(tmp_path, "ep_0001", 20)
    actions_path = tmp_path / "ep_0001" / "actions.json"
    payload = json.loads(actions_path.read_text(encoding="utf-8"))
    payload["actions"] = payload["actions"][:19]
    actions_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="actions.json has 19"):
        build_grid(make_manifest([episode]), tmp_path, tmp_path / "grid.png")


def test_main_writes_the_grid(tmp_path: Path) -> None:
    episode = write_episode(tmp_path, "ep_0001", 20)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(make_manifest([episode])), encoding="utf-8"
    )
    out_path = tmp_path / "out" / "sample_grid.png"

    exit_code = main(
        [
            "--manifest",
            str(manifest_path),
            "--root",
            str(tmp_path),
            "--out",
            str(out_path),
        ]
    )

    assert exit_code == 0
    assert out_path.is_file()
    assert out_path.stat().st_size < MAX_GRID_BYTES


def test_main_reports_missing_manifest(tmp_path: Path) -> None:
    exit_code = main(
        [
            "--manifest",
            str(tmp_path / "missing.json"),
            "--root",
            str(tmp_path),
            "--out",
            str(tmp_path / "grid.png"),
        ]
    )

    assert exit_code == 2
    assert not (tmp_path / "grid.png").exists()
