"""Validate ``dataset/manifest.json`` against the frozen Week 1 contract.

The validator is read-only. It checks the manifest fields and then audits each
episode directory under ``--root``: frame/action counts, contiguous PNG names,
the ``actions.json`` SHA256, the RESET label at frame 0, and the canonical
action names.

    python -m dataset.validate --manifest dataset/manifest.json --root dataset/raw
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dataset.manifest import (
    ACTION_SPACE,
    MANIFEST_VERSION,
    SOURCE_POLICY,
    sha256_file,
)


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_safe_dir_name(value: str) -> bool:
    if not value or value in {".", ".."}:
        return False
    path = Path(value)
    return not path.is_absolute() and path.name == value


def _validate_episode(
    episode,
    index: int,
    root: Path,
    manifest_fps,
    seen_ids: set[str],
) -> list[str]:
    errors: list[str] = []
    if not isinstance(episode, dict):
        return [f"episodes[{index}] must be an object"]

    episode_id = episode.get("id")
    if isinstance(episode_id, str) and episode_id:
        label = f"episode '{episode_id}'"
        if episode_id in seen_ids:
            errors.append(f"duplicate episode id '{episode_id}'")
        seen_ids.add(episode_id)
    else:
        label = f"episodes[{index}]"
        errors.append(f"{label}: id must be a non-empty string")
        episode_id = None

    directory = episode.get("dir")
    if not isinstance(directory, str) or not _is_safe_dir_name(directory):
        errors.append(f"{label}: dir must be a single relative directory name")
        directory = None

    num_frames = episode.get("num_frames")
    if not _is_int(num_frames) or num_frames < 0:
        errors.append(f"{label}: num_frames must be a non-negative integer")

    num_actions = episode.get("num_actions")
    if not _is_int(num_actions) or num_actions < 0:
        errors.append(f"{label}: num_actions must be a non-negative integer")

    declared_sha = episode.get("actions_sha256")
    if not isinstance(declared_sha, str):
        errors.append(f"{label}: actions_sha256 must be a string")

    if directory is None:
        return errors

    episode_dir = root / directory
    if not episode_dir.is_dir():
        errors.append(f"{label}: episode directory not found: {episode_dir}")
        return errors

    frames_dir = episode_dir / "frames"
    if not frames_dir.is_dir():
        errors.append(f"{label}: frames directory not found: {frames_dir}")
        actual_frames: list[str] = []
    else:
        actual_frames = sorted(
            path.name for path in frames_dir.glob("*.png") if path.is_file()
        )
        for position, name in enumerate(actual_frames):
            expected_name = f"{position:06d}.png"
            if name != expected_name:
                errors.append(
                    f"{label}: frame files are not contiguous from "
                    f"000000.png: found {name!r} at position {position}, "
                    f"expected {expected_name!r}"
                )
                break

    if (
        _is_int(num_frames)
        and _is_int(num_actions)
        and not (num_frames == num_actions == len(actual_frames))
    ):
        errors.append(
            f"{label}: num_frames={num_frames}, "
            f"num_actions={num_actions}, "
            f"actual PNGs={len(actual_frames)}"
        )

    actions_path = episode_dir / "actions.json"
    if not actions_path.is_file():
        errors.append(f"{label}: actions.json not found")
        return errors

    if isinstance(declared_sha, str):
        actual_sha = sha256_file(actions_path)
        if actual_sha != declared_sha:
            errors.append(
                f"{label}: actions_sha256 mismatch: "
                f"manifest {declared_sha!r}, file {actual_sha!r}"
            )

    try:
        payload = json.loads(actions_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        errors.append(f"{label}: invalid actions.json: {error}")
        return errors

    if not isinstance(payload, dict):
        errors.append(f"{label}: actions.json must contain an object")
        return errors

    if episode_id is not None and payload.get("episode_id") != episode_id:
        errors.append(
            f"{label}: actions.json episode_id is "
            f"{payload.get('episode_id')!r}"
        )

    if not _is_int(payload.get("fps")) or payload.get("fps") != manifest_fps:
        errors.append(
            f"{label}: actions.json fps is {payload.get('fps')!r}, "
            f"manifest fps is {manifest_fps!r}"
        )

    actions = payload.get("actions")
    if not isinstance(actions, list):
        errors.append(f"{label}: actions must be a list")
        return errors

    if _is_int(num_actions) and len(actions) != num_actions:
        errors.append(
            f"{label}: num_actions={num_actions}, "
            f"actions.json has {len(actions)} action(s)"
        )

    if not actions:
        errors.append(f"{label}: actions list is empty")
        return errors

    first = actions[0]
    if (
        not isinstance(first, dict)
        or not _is_int(first.get("frame"))
        or first.get("frame") != 0
        or first.get("action") != "RESET"
    ):
        errors.append(f"{label}: actions[0] must be RESET, got {actions[0]!r}")

    for position, entry in enumerate(actions):
        if not isinstance(entry, dict):
            errors.append(f"{label}: actions[{position}] must be an object")
            continue
        frame = entry.get("frame")
        if not _is_int(frame) or frame != position:
            errors.append(
                f"{label}: actions[{position}].frame must be {position}, "
                f"got {frame!r}"
            )
        action = entry.get("action")
        if action not in ACTION_SPACE:
            errors.append(
                f"{label}: actions[{position}].action is unknown: {action!r}"
            )
        elif action == "STOP":
            errors.append(
                f"{label}: actions[{position}].action STOP must not be recorded"
            )

    return errors


def validate_manifest(manifest: dict, root: Path) -> list[str]:
    """Return every contract violation found in ``manifest`` and ``root``."""
    if not isinstance(manifest, dict):
        return ["manifest must be a JSON object"]

    errors: list[str] = []

    if manifest.get("version") != MANIFEST_VERSION:
        errors.append(
            f"version must be {MANIFEST_VERSION!r}, "
            f"got {manifest.get('version')!r}"
        )

    source = manifest.get("source")
    if not isinstance(source, dict):
        errors.append("source must be an object")
    else:
        env_id = source.get("env_id")
        if not isinstance(env_id, str) or not env_id.strip():
            errors.append("source.env_id must be a non-empty string")
        if source.get("policy") != SOURCE_POLICY:
            errors.append(
                f"source.policy must be {SOURCE_POLICY!r}, "
                f"got {source.get('policy')!r}"
            )
        seed = source.get("seed")
        if not _is_int(seed) or seed < 0:
            errors.append("source.seed must be a non-negative integer")

    fps = manifest.get("fps")
    if not _is_int(fps) or fps < 1:
        errors.append("fps must be a positive integer")

    frame_size = manifest.get("frame_size")
    if (
        not isinstance(frame_size, (list, tuple))
        or len(frame_size) != 2
        or not all(_is_int(value) and value > 0 for value in frame_size)
    ):
        errors.append(
            "frame_size must be [width, height] with positive integers"
        )

    action_space = manifest.get("action_space")
    if action_space != list(ACTION_SPACE):
        errors.append(
            "action_space must equal the frozen canonical actions "
            f"{list(ACTION_SPACE)}"
        )

    episodes = manifest.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        errors.append("episodes must be a non-empty list")
        return errors

    root = Path(root)
    if not root.is_dir():
        errors.append(f"dataset root does not exist: {root}")
        return errors

    seen_ids: set[str] = set()
    for index, episode in enumerate(episodes):
        errors.extend(
            _validate_episode(episode, index, root, fps, seen_ids)
        )
    return errors


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate dataset/manifest.json against recorded episodes."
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
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    except OSError as error:
        print(f"{args.manifest}: cannot read manifest: {error}", file=sys.stderr)
        return 1
    except json.JSONDecodeError as error:
        print(f"{args.manifest}: invalid JSON: {error}", file=sys.stderr)
        return 1

    errors = validate_manifest(payload, args.root)
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        print(f"FAILED: {len(errors)} error(s)", file=sys.stderr)
        return 1

    episodes = payload["episodes"]
    frames = sum(episode["num_frames"] for episode in episodes)
    print(
        f"OK: {len(episodes)} episode(s), {frames} frame(s), "
        f"manifest {args.manifest}, root {args.root}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
