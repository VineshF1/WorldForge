"""Tests for manifest building and validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dataset.build_manifest import main as build_main
from dataset.manifest import (
    ACTION_SPACE,
    MANIFEST_VERSION,
    build_manifest,
    sha256_file,
)
from dataset.validate import main as validate_main
from dataset.validate import validate_manifest

ENV_ID = "AI2-THOR/FloorPlan_Train1_1"
FPS = 10
FRAME_SIZE = (4, 3)


def action_list(count: int) -> list[dict]:
    actions = [{"frame": 0, "action": "RESET"}]
    for index in range(1, count):
        actions.append({"frame": index, "action": "NONE"})
    return actions


def make_episode(
    root: Path,
    episode_id: str = "ep_0001",
    *,
    actions: list[dict] | None = None,
    frame_indices: list[int] | None = None,
    dir_name: str | None = None,
    fps: int = FPS,
) -> Path:
    directory = root / (dir_name or episode_id)
    frames_dir = directory / "frames"
    frames_dir.mkdir(parents=True)

    if actions is None:
        actions = action_list(3)
    if frame_indices is None:
        frame_indices = list(range(len(actions)))
    for index in frame_indices:
        (frames_dir / f"{index:06d}.png").write_bytes(b"")

    payload = {"episode_id": episode_id, "fps": fps, "actions": actions}
    (directory / "actions.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    return directory


def test_build_manifest_matches_contract(tmp_path: Path) -> None:
    directory = make_episode(tmp_path)

    manifest = build_manifest(tmp_path, ENV_ID, FPS, FRAME_SIZE)

    assert manifest == {
        "version": MANIFEST_VERSION,
        "source": {"env_id": ENV_ID, "policy": "random", "seed": 0},
        "fps": FPS,
        "frame_size": [4, 3],
        "action_space": list(ACTION_SPACE),
        "episodes": [
            {
                "id": "ep_0001",
                "dir": "ep_0001",
                "num_frames": 3,
                "num_actions": 3,
                "actions_sha256": sha256_file(
                    directory / "actions.json"
                ),
            }
        ],
    }
    assert validate_manifest(manifest, tmp_path) == []


def test_build_ignores_non_episode_directories(tmp_path: Path) -> None:
    make_episode(tmp_path)
    smoke = tmp_path / "_smoke"
    smoke.mkdir()
    (smoke / "screen.png").write_bytes(b"")

    manifest = build_manifest(tmp_path, ENV_ID, FPS, FRAME_SIZE)

    assert [episode["id"] for episode in manifest["episodes"]] == ["ep_0001"]


def test_validate_reports_missing_frame(tmp_path: Path) -> None:
    make_episode(
        tmp_path,
        actions=action_list(4),
        frame_indices=[0, 1, 3],
    )
    manifest = build_manifest(tmp_path, ENV_ID, FPS, FRAME_SIZE)

    errors = validate_manifest(manifest, tmp_path)

    assert any("frame files are not contiguous" in error for error in errors)
    assert any(
        "'000003.png'" in error and "'000002.png'" in error
        for error in errors
    )
    assert any(
        "num_frames=3, num_actions=4, actual PNGs=3" in error
        for error in errors
    )


def test_validate_reports_wrong_action_count(tmp_path: Path) -> None:
    make_episode(
        tmp_path,
        actions=action_list(4),
        frame_indices=[0, 1, 2, 3, 4],
    )
    manifest = build_manifest(tmp_path, ENV_ID, FPS, FRAME_SIZE)

    errors = validate_manifest(manifest, tmp_path)

    assert any(
        "num_frames=5, num_actions=4, actual PNGs=5" in error
        for error in errors
    )


def test_build_rejects_unknown_action(tmp_path: Path) -> None:
    make_episode(
        tmp_path,
        actions=[
            {"frame": 0, "action": "RESET"},
            {"frame": 1, "action": "JUMP"},
        ],
    )

    with pytest.raises(ValueError, match="is unknown"):
        build_manifest(tmp_path, ENV_ID, FPS, FRAME_SIZE)


def test_validate_reports_unknown_action(tmp_path: Path) -> None:
    directory = make_episode(tmp_path)
    manifest = build_manifest(tmp_path, ENV_ID, FPS, FRAME_SIZE)
    actions_path = directory / "actions.json"
    payload = json.loads(actions_path.read_text(encoding="utf-8"))
    payload["actions"][1]["action"] = "JUMP"
    actions_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    manifest["episodes"][0]["actions_sha256"] = sha256_file(actions_path)

    errors = validate_manifest(manifest, tmp_path)

    assert any(
        "actions[1].action is unknown: 'JUMP'" in error for error in errors
    )


def test_build_rejects_non_integer_action_frame(tmp_path: Path) -> None:
    make_episode(
        tmp_path,
        actions=[
            {"frame": 0, "action": "RESET"},
            {"frame": 1.0, "action": "NONE"},
        ],
        frame_indices=[0, 1],
    )

    with pytest.raises(ValueError, match=r"actions\[1\]\.frame must be 1"):
        build_manifest(tmp_path, ENV_ID, FPS, FRAME_SIZE)


def test_build_rejects_non_integer_actions_fps(tmp_path: Path) -> None:
    make_episode(tmp_path, fps=10.0)

    with pytest.raises(ValueError, match="actions.json fps is 10.0"):
        build_manifest(tmp_path, ENV_ID, FPS, FRAME_SIZE)


def test_validate_reports_non_integer_actions_fps(tmp_path: Path) -> None:
    directory = make_episode(tmp_path)
    manifest = build_manifest(tmp_path, ENV_ID, FPS, FRAME_SIZE)
    actions_path = directory / "actions.json"
    payload = json.loads(actions_path.read_text(encoding="utf-8"))
    payload["fps"] = 10.0
    actions_path.write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    manifest["episodes"][0]["actions_sha256"] = sha256_file(actions_path)

    errors = validate_manifest(manifest, tmp_path)

    assert any(
        "actions.json fps is 10.0, manifest fps is 10" in error
        for error in errors
    )


def test_extra_action_fields_are_tolerated(tmp_path: Path) -> None:
    make_episode(
        tmp_path,
        actions=[
            {"frame": 0, "action": "RESET", "t": 0.0},
            {"frame": 1, "action": "NONE", "t": 0.1},
            {"frame": 2, "action": "TURN_LEFT", "t": 0.2},
        ],
        frame_indices=[0, 1, 2],
    )

    manifest = build_manifest(tmp_path, ENV_ID, FPS, FRAME_SIZE)

    assert validate_manifest(manifest, tmp_path) == []


def test_validate_reports_duplicate_episode_id(tmp_path: Path) -> None:
    make_episode(tmp_path, "ep_0001", dir_name="ep_0001")
    make_episode(tmp_path, "ep_0001", dir_name="ep_0002")
    manifest = build_manifest(tmp_path, ENV_ID, FPS, FRAME_SIZE)

    errors = validate_manifest(manifest, tmp_path)

    assert any("duplicate episode id 'ep_0001'" in error for error in errors)


def test_cli_round_trip(tmp_path: Path) -> None:
    make_episode(tmp_path / "raw")
    manifest_path = tmp_path / "manifest.json"

    assert (
        build_main(
            [
                "--root",
                str(tmp_path / "raw"),
                "--out",
                str(manifest_path),
                "--env-id",
                ENV_ID,
                "--fps",
                str(FPS),
                "--frame-size",
                "4",
                "3",
            ]
        )
        == 0
    )
    assert manifest_path.is_file()
    assert (
        validate_main(
            [
                "--manifest",
                str(manifest_path),
                "--root",
                str(tmp_path / "raw"),
            ]
        )
        == 0
    )
