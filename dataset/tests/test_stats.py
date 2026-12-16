"""Tests for dataset statistics."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dataset.manifest import ACTION_SPACE
from dataset.stats import (
    STATS_VERSION,
    compute_stats,
    load_manifest,
    main,
    render_markdown,
    write_docs_file,
    write_stats_file,
)

FPS = 10
ENV_ID = "AI2-THOR/FloorPlan_Train1_1"
RESET = "RESET"


def action_list(count: int, names: list[str]) -> list[dict]:
    assert len(names) == count
    return [{"frame": index, "action": name} for index, name in enumerate(names)]


def write_episode(
    root: Path,
    directory: str,
    names: list[str],
    *,
    num_frames: int | None = None,
    num_actions: int | None = None,
    episode_id: str | None = None,
) -> dict:
    episode_dir = root / directory
    episode_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "episode_id": episode_id or directory,
        "fps": FPS,
        "actions": action_list(len(names), names),
    }
    (episode_dir / "actions.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "id": episode_id or directory,
        "dir": directory,
        "num_frames": len(names) if num_frames is None else num_frames,
        "num_actions": len(names) if num_actions is None else num_actions,
        "actions_sha256": "0" * 64,
    }


def make_manifest(
    episodes: list[dict],
    *,
    fps: int = FPS,
    action_space: list[str] | None = None,
) -> dict:
    return {
        "version": "1.0",
        "source": {"env_id": ENV_ID, "policy": "random", "seed": 0},
        "fps": fps,
        "frame_size": [128, 128],
        "action_space": list(ACTION_SPACE) if action_space is None else action_space,
        "episodes": episodes,
    }


def sample_dataset(tmp_path: Path) -> tuple[dict, Path]:
    episodes = [
        write_episode(
            tmp_path,
            "ep_0001",
            ["RESET", "NONE", "MOVE_FORWARD", "TURN_LEFT"],
        ),
        write_episode(
            tmp_path,
            "ep_0002",
            ["RESET", "NONE", "NONE", "TURN_RIGHT", "PICK_OBJECT", "MOVE_BACKWARD"],
        ),
        write_episode(
            tmp_path,
            "ep_0003",
            ["RESET", "TURN_LEFT", "TURN_RIGHT", "NONE", "MOVE_FORWARD"],
        ),
    ]
    return make_manifest(episodes), tmp_path


def test_compute_stats_counts_and_histogram(tmp_path: Path) -> None:
    manifest, root = sample_dataset(tmp_path)

    stats = compute_stats(
        manifest, root, manifest_path="dataset/manifest.json"
    )

    assert stats["version"] == STATS_VERSION
    assert stats["manifest"] == "dataset/manifest.json"
    assert stats["episodes"] == 3
    assert stats["total_frames"] == 15
    assert stats["total_actions"] == 15
    assert stats["total_duration_s"] == pytest.approx(1.5)
    assert stats["frames_per_episode"] == {"min": 4, "mean": 5.0, "max": 6}
    assert stats["fps"] == FPS
    assert stats["frame_size"] == [128, 128]
    assert stats["source"] == {"env_id": ENV_ID, "policy": "random", "seed": 0}

    assert stats["action_space"] == list(ACTION_SPACE)
    assert list(stats["action_counts"]) == list(ACTION_SPACE)
    assert stats["action_counts"] == {
        "NONE": 4,
        "MOVE_FORWARD": 2,
        "MOVE_BACKWARD": 1,
        "TURN_LEFT": 2,
        "TURN_RIGHT": 2,
        "PICK_OBJECT": 1,
        "STOP": 0,
        "RESET": 3,
    }
    assert sum(stats["action_counts"].values()) == stats["total_actions"]

    assert stats["action_share"]["NONE"] == pytest.approx(4 / 15, abs=1e-6)
    assert stats["action_share"]["STOP"] == 0.0
    assert sum(stats["action_share"].values()) == pytest.approx(1.0, abs=1e-6)


def test_write_stats_and_markdown_are_deterministic(tmp_path: Path) -> None:
    manifest, root = sample_dataset(tmp_path)
    stats = compute_stats(manifest, root, manifest_path="dataset/manifest.json")
    command = (
        "python -m dataset.stats --manifest dataset/manifest.json "
        "--root dataset/raw"
    )
    stats_path = tmp_path / "stats.json"
    docs_path = tmp_path / "STATS.md"

    write_stats_file(stats, stats_path)
    write_docs_file(stats, docs_path, command)
    first_stats = stats_path.read_text(encoding="utf-8")
    first_docs = docs_path.read_text(encoding="utf-8")

    write_stats_file(stats, stats_path)
    write_docs_file(stats, docs_path, command)
    assert stats_path.read_text(encoding="utf-8") == first_stats
    assert docs_path.read_text(encoding="utf-8") == first_docs

    assert json.loads(first_stats) == stats
    assert command in first_docs
    assert "| 0 | `NONE` | 4 | 26.67% |" in first_docs
    assert "| | **Total** | 15 | 100.00% |" in first_docs
    assert "| Frames per episode (mean) | 5.00 |" in first_docs

    markdown = render_markdown(stats, command)
    assert markdown == first_docs


def test_main_writes_both_files(tmp_path: Path) -> None:
    manifest, root = sample_dataset(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    stats_path = tmp_path / "out" / "stats.json"
    docs_path = tmp_path / "out" / "STATS.md"

    exit_code = main(
        [
            "--manifest",
            str(manifest_path),
            "--root",
            str(root),
            "--stats-out",
            str(stats_path),
            "--docs-out",
            str(docs_path),
        ]
    )

    assert exit_code == 0
    assert stats_path.is_file()
    assert docs_path.is_file()
    assert json.loads(stats_path.read_text(encoding="utf-8"))["episodes"] == 3


def test_main_reports_missing_manifest(tmp_path: Path) -> None:
    exit_code = main(
        [
            "--manifest",
            str(tmp_path / "missing.json"),
            "--root",
            str(tmp_path),
            "--stats-out",
            str(tmp_path / "stats.json"),
            "--docs-out",
            str(tmp_path / "STATS.md"),
        ]
    )
    assert exit_code == 2
    assert not (tmp_path / "stats.json").exists()


def test_load_manifest_rejects_bad_json(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text("not json", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid manifest JSON"):
        load_manifest(path)


def test_rejects_frame_and_action_count_mismatch(tmp_path: Path) -> None:
    episode = write_episode(
        tmp_path,
        "ep_0001",
        ["RESET", "NONE", "MOVE_FORWARD"],
        num_frames=4,
    )
    with pytest.raises(ValueError, match="num_frames=4"):
        compute_stats(make_manifest([episode]), tmp_path)


def test_rejects_action_count_field_mismatch(tmp_path: Path) -> None:
    episode = write_episode(
        tmp_path,
        "ep_0001",
        ["RESET", "NONE", "MOVE_FORWARD"],
        num_actions=2,
    )
    with pytest.raises(ValueError, match="num_actions=2"):
        compute_stats(make_manifest([episode]), tmp_path)


def test_rejects_unknown_action(tmp_path: Path) -> None:
    episode = write_episode(tmp_path, "ep_0001", ["RESET", "FLY"])
    with pytest.raises(ValueError, match="not canonical"):
        compute_stats(make_manifest([episode]), tmp_path)


def test_rejects_unsafe_episode_dir(tmp_path: Path) -> None:
    episode = {
        "id": "ep_0001",
        "dir": "../escape",
        "num_frames": 2,
        "num_actions": 2,
        "actions_sha256": "0" * 64,
    }
    with pytest.raises(ValueError, match="single relative directory name"):
        compute_stats(make_manifest([episode]), tmp_path)


def test_rejects_missing_actions_file(tmp_path: Path) -> None:
    episode = {
        "id": "ep_0001",
        "dir": "ep_0001",
        "num_frames": 2,
        "num_actions": 2,
        "actions_sha256": "0" * 64,
    }
    with pytest.raises(OSError, match="cannot read"):
        compute_stats(make_manifest([episode]), tmp_path)


def test_rejects_empty_episodes(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="non-empty list"):
        compute_stats(make_manifest([]), tmp_path)


def test_rejects_invalid_fps(tmp_path: Path) -> None:
    manifest, root = sample_dataset(tmp_path)
    manifest["fps"] = 0
    with pytest.raises(ValueError, match="fps"):
        compute_stats(manifest, root)


def test_rejects_non_canonical_action_space(tmp_path: Path) -> None:
    manifest, root = sample_dataset(tmp_path)
    manifest["action_space"] = ["NOOP", *ACTION_SPACE[1:]]
    with pytest.raises(ValueError, match="frozen canonical actions"):
        compute_stats(manifest, root)
