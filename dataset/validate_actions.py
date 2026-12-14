"""Validate action/frame alignment for the recorded dataset.

Every episode must have one action and one PNG per frame. This tool reports
misalignment instead of repairing it: it never deletes frames or rewrites
``actions.json``.

    python -m dataset.validate_actions --manifest dataset/manifest.json \
        --root dataset/raw \
        --report dataset/processed/alignment_report.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from dataset.manifest import ACTION_SPACE

REPORT_VERSION = "1.0"


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_safe_dir_name(value: str) -> bool:
    if not value or value in {".", ".."}:
        return False
    path = Path(value)
    return not path.is_absolute() and path.name == value


def _error(code: str, message: str) -> dict:
    return {"code": code, "message": message}


def _frame_name(index: int) -> str:
    return f"{index:06d}.png"


def _frame_index(name: str) -> int | None:
    if not name.endswith(".png"):
        return None
    stem = name[:-4]
    if not stem.isdigit():
        return None
    index = int(stem)
    return index if name == _frame_name(index) else None


def validate_episode(episode_id: str, episode_dir: Path) -> dict:
    """Check one episode directory and return its report entry."""
    errors: list[dict] = []
    frames_dir = episode_dir / "frames"

    frame_files: list[str] = []
    if not frames_dir.is_dir():
        errors.append(_error("FRAMES_DIR_MISSING", "frames directory not found"))
    else:
        frame_files = sorted(
            path.name for path in frames_dir.glob("*.png") if path.is_file()
        )
    frame_names = set(frame_files)

    actions: list | None = None
    actions_path = episode_dir / "actions.json"
    if not actions_path.is_file():
        errors.append(_error("ACTIONS_JSON_MISSING", "actions.json not found"))
    else:
        try:
            payload = json.loads(actions_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            errors.append(
                _error(
                    "ACTIONS_JSON_INVALID",
                    f"invalid actions.json: {error.msg}",
                )
            )
        else:
            if not isinstance(payload, dict):
                errors.append(
                    _error(
                        "ACTIONS_PAYLOAD_INVALID",
                        "actions.json must contain an object",
                    )
                )
            else:
                raw_actions = payload.get("actions")
                if not isinstance(raw_actions, list):
                    errors.append(
                        _error(
                            "ACTIONS_PAYLOAD_INVALID",
                            "actions must be a list",
                        )
                    )
                else:
                    actions = raw_actions

    num_actions = len(actions) if actions is not None else 0

    if actions is not None and len(actions) != len(frame_files):
        errors.append(
            _error(
                "ACTION_COUNT_MISMATCH",
                f"actions={len(actions)}, frames={len(frame_files)}",
            )
        )

    referenced: set[int] = set()
    if actions is not None and not actions:
        errors.append(_error("EMPTY_ACTIONS", "actions list is empty"))
    elif actions is not None:
        first = actions[0]
        if isinstance(first, dict):
            first_frame = first.get("frame")
            if not _is_int(first_frame) or first_frame != 0:
                errors.append(
                    _error(
                        "FIRST_FRAME_NOT_ZERO",
                        f"actions[0].frame must be 0, got {first_frame!r}",
                    )
                )
            if first.get("action") != "RESET":
                errors.append(
                    _error(
                        "FIRST_ACTION_NOT_RESET",
                        "actions[0].action must be 'RESET', "
                        f"got {first.get('action')!r}",
                    )
                )

        previous: int | None = None
        for index, entry in enumerate(actions):
            if not isinstance(entry, dict):
                errors.append(
                    _error(
                        "ACTION_ENTRY_INVALID",
                        f"actions[{index}] must be an object",
                    )
                )
                continue

            frame = entry.get("frame")
            if not _is_int(frame):
                errors.append(
                    _error(
                        "FRAME_INDEX_INVALID",
                        f"actions[{index}].frame must be an integer, "
                        f"got {frame!r}",
                    )
                )
            else:
                if frame != index:
                    errors.append(
                        _error(
                            "FRAME_INDEX_NOT_CONTIGUOUS",
                            f"actions[{index}].frame must be {index}, "
                            f"got {frame}",
                        )
                    )
                if previous is not None and frame <= previous:
                    errors.append(
                        _error(
                            "FRAME_INDEX_NOT_INCREASING",
                            f"actions[{index}].frame {frame} must be "
                            f"greater than {previous}",
                        )
                    )
                previous = frame
                referenced.add(frame)

                name = _frame_name(frame)
                if name not in frame_names:
                    errors.append(
                        _error(
                            "MISSING_FRAME_FILE",
                            f"frame {frame} references missing PNG '{name}'",
                        )
                    )

            action = entry.get("action")
            if not isinstance(action, str) or action not in ACTION_SPACE:
                errors.append(
                    _error(
                        "UNKNOWN_ACTION",
                        f"actions[{index}].action is unknown: {action!r}",
                    )
                )

    for name in frame_files:
        index = _frame_index(name)
        if index is None:
            errors.append(
                _error(
                    "FRAME_NAME_INVALID",
                    f"frame file '{name}' is not a 6-digit PNG name",
                )
            )
        elif index not in referenced:
            errors.append(
                _error(
                    "ORPHAN_FRAME_FILE",
                    f"frame file '{name}' has no action",
                )
            )

    return {
        "id": episode_id,
        "dir": episode_dir.name,
        "status": "invalid" if errors else "valid",
        "num_actions": num_actions,
        "num_frames": len(frame_files),
        "errors": errors,
    }


def validate_actions(
    manifest: dict,
    root: Path,
    manifest_path: str = "",
) -> dict:
    """Return the alignment report for every episode in ``manifest``."""
    if not isinstance(manifest, dict):
        raise TypeError("manifest must be a JSON object")

    entries = manifest.get("episodes")
    if not isinstance(entries, list):
        raise TypeError("manifest episodes must be a list")
    if not entries:
        raise ValueError("manifest episodes must not be empty")

    root = Path(root)
    episodes = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            episodes.append(
                {
                    "id": "",
                    "dir": "",
                    "status": "invalid",
                    "num_actions": 0,
                    "num_frames": 0,
                    "errors": [
                        _error(
                            "MANIFEST_EPISODE_INVALID",
                            f"episodes[{index}] must be an object",
                        )
                    ],
                }
            )
            continue

        manifest_errors: list[dict] = []
        episode_id = entry.get("id")
        if not isinstance(episode_id, str) or not episode_id:
            episode_id = ""
            manifest_errors.append(
                _error(
                    "MANIFEST_EPISODE_INVALID",
                    f"episodes[{index}].id must be a non-empty string",
                )
            )

        directory = entry.get("dir")
        if not isinstance(directory, str) or not _is_safe_dir_name(directory):
            directory = ""
            manifest_errors.append(
                _error(
                    "MANIFEST_EPISODE_INVALID",
                    f"episodes[{index}].dir must be a single relative "
                    "directory name",
                )
            )

        if manifest_errors:
            episodes.append(
                {
                    "id": episode_id,
                    "dir": directory,
                    "status": "invalid",
                    "num_actions": 0,
                    "num_frames": 0,
                    "errors": manifest_errors,
                }
            )
            continue

        episodes.append(validate_episode(episode_id, root / directory))

    valid = sum(1 for episode in episodes if episode["status"] == "valid")
    invalid = len(episodes) - valid
    error_count = sum(len(episode["errors"]) for episode in episodes)
    summary = {
        "status": "valid" if invalid == 0 else "invalid",
        "episodes": len(episodes),
        "valid": valid,
        "invalid": invalid,
        "error_count": error_count,
    }

    return {
        "version": REPORT_VERSION,
        "manifest": manifest_path,
        "root": root.as_posix(),
        "summary": summary,
        "episodes": episodes,
    }


def write_report(report: dict, path: Path) -> None:
    """Write the report atomically so a failed run leaves no partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Report action/frame misalignment in recorded episodes."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("dataset/manifest.json"),
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("dataset/raw"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("dataset/processed/alignment_report.json"),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    except OSError as error:
        print(f"{args.manifest}: cannot read manifest: {error}", file=sys.stderr)
        return 2
    except json.JSONDecodeError as error:
        print(f"{args.manifest}: invalid JSON: {error}", file=sys.stderr)
        return 2

    try:
        report = validate_actions(
            manifest,
            args.root,
            manifest_path=args.manifest.as_posix(),
        )
    except (TypeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2

    write_report(report, args.report)

    for episode in report["episodes"]:
        label = episode["id"] or episode["dir"] or "<unknown>"
        print(
            f"{label}: {episode['status']} "
            f"({episode['num_actions']} actions, "
            f"{episode['num_frames']} frames)"
        )
        for error in episode["errors"]:
            print(f"  {error['code']}: {error['message']}")

    summary = report["summary"]
    prefix = "OK" if summary["status"] == "valid" else "FAILED"
    print(
        f"{prefix}: {summary['valid']}/{summary['episodes']} episode(s) "
        f"aligned, {summary['error_count']} error(s)"
    )
    print(f"Report: {args.report.as_posix()}")
    return 0 if summary["status"] == "valid" else 1


if __name__ == "__main__":
    raise SystemExit(main())
