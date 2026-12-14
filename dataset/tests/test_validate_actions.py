"""Tests for action/frame alignment validation."""

from __future__ import annotations

import json
from pathlib import Path

from dataset.validate_actions import main, validate_actions

FIXTURE_ROOT = Path(__file__).parent / "fixtures"


def fixture_manifest(*names: str) -> dict:
    return {"episodes": [{"id": name, "dir": name} for name in names]}


def validate_fixture(name: str) -> dict:
    report = validate_actions(fixture_manifest(name), FIXTURE_ROOT)
    return report["episodes"][0]


def make_episode(
    root: Path,
    actions: list[dict],
    frame_indices: list[int],
) -> Path:
    episode_dir = root / "ep_test"
    frames_dir = episode_dir / "frames"
    frames_dir.mkdir(parents=True)
    for index in frame_indices:
        (frames_dir / f"{index:06d}.png").write_bytes(b"")
    payload = {"episode_id": "ep_test", "fps": 10, "actions": actions}
    (episode_dir / "actions.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    return episode_dir


def validate_test_episode(
    tmp_path: Path,
    actions: list[dict],
    frame_indices: list[int],
) -> dict:
    make_episode(tmp_path, actions, frame_indices)
    report = validate_actions(
        {"episodes": [{"id": "ep_test", "dir": "ep_test"}]},
        tmp_path,
    )
    return report["episodes"][0]


def test_valid_fixture_has_no_errors() -> None:
    episode = validate_fixture("valid")

    assert episode["status"] == "valid"
    assert episode["num_actions"] == 3
    assert episode["num_frames"] == 3
    assert episode["errors"] == []


def test_missing_frame_reports_exact_errors() -> None:
    episode = validate_fixture("missing_frame")

    assert episode["status"] == "invalid"
    assert episode["errors"] == [
        {
            "code": "ACTION_COUNT_MISMATCH",
            "message": "actions=4, frames=3",
        },
        {
            "code": "MISSING_FRAME_FILE",
            "message": "frame 2 references missing PNG '000002.png'",
        },
    ]


def test_wrong_action_count_reports_exact_errors() -> None:
    episode = validate_fixture("wrong_action_count")

    assert episode["status"] == "invalid"
    assert episode["errors"] == [
        {
            "code": "ACTION_COUNT_MISMATCH",
            "message": "actions=3, frames=4",
        },
        {
            "code": "ORPHAN_FRAME_FILE",
            "message": "frame file '000003.png' has no action",
        },
    ]


def test_summary_counts_all_fixtures() -> None:
    report = validate_actions(
        fixture_manifest("valid", "missing_frame", "wrong_action_count"),
        FIXTURE_ROOT,
    )

    assert report["summary"] == {
        "status": "invalid",
        "episodes": 3,
        "valid": 1,
        "invalid": 2,
        "error_count": 4,
    }
    assert [episode["status"] for episode in report["episodes"]] == [
        "valid",
        "invalid",
        "invalid",
    ]


def test_cli_writes_report(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.json"
    report_path = tmp_path / "report.json"
    manifest_path.write_text(
        json.dumps(fixture_manifest("valid", "missing_frame")),
        encoding="utf-8",
    )

    exit_code = main(
        [
            "--manifest",
            str(manifest_path),
            "--root",
            str(FIXTURE_ROOT),
            "--report",
            str(report_path),
        ]
    )

    assert exit_code == 1
    assert report_path.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["manifest"] == manifest_path.as_posix()
    assert report["summary"]["valid"] == 1
    assert report["summary"]["invalid"] == 1
    assert report["summary"]["error_count"] == 2
    assert not (tmp_path / "report.json.tmp").exists()


def test_first_action_must_be_reset(tmp_path: Path) -> None:
    episode = validate_test_episode(
        tmp_path,
        actions=[{"frame": 0, "action": "MOVE_FORWARD"}],
        frame_indices=[0],
    )

    assert episode["errors"] == [
        {
            "code": "FIRST_ACTION_NOT_RESET",
            "message": "actions[0].action must be 'RESET', got 'MOVE_FORWARD'",
        }
    ]


def test_unknown_action_reports_exact_error(tmp_path: Path) -> None:
    episode = validate_test_episode(
        tmp_path,
        actions=[
            {"frame": 0, "action": "RESET"},
            {"frame": 1, "action": "JUMP"},
        ],
        frame_indices=[0, 1],
    )

    assert episode["errors"] == [
        {
            "code": "UNKNOWN_ACTION",
            "message": "actions[1].action is unknown: 'JUMP'",
        }
    ]


def test_frame_indices_must_be_contiguous_and_increasing(
    tmp_path: Path,
) -> None:
    episode = validate_test_episode(
        tmp_path,
        actions=[
            {"frame": 0, "action": "RESET"},
            {"frame": 2, "action": "NOOP"},
            {"frame": 1, "action": "TURN_LEFT"},
        ],
        frame_indices=[0, 1, 2],
    )

    assert episode["errors"] == [
        {
            "code": "FRAME_INDEX_NOT_CONTIGUOUS",
            "message": "actions[1].frame must be 1, got 2",
        },
        {
            "code": "FRAME_INDEX_NOT_CONTIGUOUS",
            "message": "actions[2].frame must be 2, got 1",
        },
        {
            "code": "FRAME_INDEX_NOT_INCREASING",
            "message": "actions[2].frame 1 must be greater than 2",
        },
    ]
