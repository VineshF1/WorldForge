"""Dataset statistics computed from the manifest and episode action logs.

Frame counts come from ``dataset/manifest.json`` (the contract index) and action
labels come from each episode's ``actions.json``. Nothing is hard-coded: every
number in ``dataset/processed/stats.json`` is read from those files.

    python -m dataset.stats --manifest dataset/manifest.json --root dataset/raw

Writes ``dataset/processed/stats.json`` and ``docs/dataset/STATS.md``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from dataset.manifest import ACTION_SPACE

STATS_VERSION = "1.0"


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_safe_dir_name(value: Any) -> bool:
    if not isinstance(value, str) or not value or value in {".", ".."}:
        return False
    path = Path(value)
    return not path.is_absolute() and path.name == value


def load_manifest(path: Path) -> dict:
    """Read a manifest file and return its JSON object."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise OSError(f"cannot read manifest {path}: {error}") from error

    try:
        payload = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid manifest JSON in {path}: {error}") from error

    if not isinstance(payload, dict):
        raise TypeError(f"manifest {path} must be a JSON object")
    return payload


def _validate_action_space(manifest: dict) -> list[str]:
    action_space = manifest.get("action_space")
    if not isinstance(action_space, list) or not action_space:
        raise ValueError("manifest action_space must be a non-empty list")
    if not all(isinstance(name, str) for name in action_space):
        raise ValueError("manifest action_space must contain strings only")
    if len(set(action_space)) != len(action_space):
        raise ValueError(f"manifest action_space has duplicates: {action_space!r}")
    if list(action_space) != list(ACTION_SPACE):
        raise ValueError(
            "manifest action_space must equal the frozen canonical actions "
            f"{list(ACTION_SPACE)}, got {action_space!r}"
        )
    return list(action_space)


def _episode_actions(
    episode: dict, index: int, root: Path, action_space: list[str]
) -> list[str]:
    label = f"episodes[{index}]"
    episode_id = episode.get("id")
    if not isinstance(episode_id, str) or not episode_id:
        raise ValueError(f"{label}: id must be a non-empty string")
    label = f"episode {episode_id!r}"

    directory = episode.get("dir")
    if not _is_safe_dir_name(directory):
        raise ValueError(f"{label}: dir must be a single relative directory name")

    num_frames = episode.get("num_frames")
    if not _is_int(num_frames) or num_frames < 0:
        raise ValueError(f"{label}: num_frames must be a non-negative integer")
    num_actions = episode.get("num_actions")
    if not _is_int(num_actions) or num_actions < 0:
        raise ValueError(f"{label}: num_actions must be a non-negative integer")

    actions_path = root / directory / "actions.json"
    try:
        payload = json.loads(actions_path.read_text(encoding="utf-8"))
    except OSError as error:
        raise OSError(f"{label}: cannot read {actions_path}: {error}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"{label}: invalid actions.json: {error}") from error

    if not isinstance(payload, dict):
        raise TypeError(f"{label}: actions.json must contain an object")
    entries = payload.get("actions")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{label}: actions must be a non-empty list")
    if not (num_frames == num_actions == len(entries)):
        raise ValueError(
            f"{label}: num_frames={num_frames}, num_actions={num_actions}, "
            f"actions.json entries={len(entries)}"
        )

    labels: list[str] = []
    for position, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise TypeError(f"{label}: actions[{position}] must be an object")
        name = entry.get("action")
        if name not in action_space:
            raise ValueError(
                f"{label}: actions[{position}].action is not canonical: {name!r}"
            )
        labels.append(name)
    return labels


def compute_stats(
    manifest: dict,
    root: Path,
    manifest_path: str = "",
) -> dict[str, Any]:
    """Return the dataset statistics for ``manifest`` and ``root``."""
    if not isinstance(manifest, dict):
        raise TypeError("manifest must be a JSON object")

    action_space = _validate_action_space(manifest)

    fps = manifest.get("fps")
    if not _is_int(fps) or fps < 1:
        raise ValueError("manifest fps must be a positive integer")

    frame_size = manifest.get("frame_size")
    if (
        not isinstance(frame_size, (list, tuple))
        or len(frame_size) != 2
        or not all(_is_int(value) and value > 0 for value in frame_size)
    ):
        raise ValueError("manifest frame_size must be [width, height] with positive integers")

    source = manifest.get("source")
    if not isinstance(source, dict):
        raise TypeError("manifest source must be an object")
    env_id = source.get("env_id")
    if not isinstance(env_id, str) or not env_id.strip():
        raise ValueError("manifest source.env_id must be a non-empty string")
    policy = source.get("policy")
    if not isinstance(policy, str) or not policy.strip():
        raise ValueError("manifest source.policy must be a non-empty string")
    seed = source.get("seed")
    if not _is_int(seed) or seed < 0:
        raise ValueError("manifest source.seed must be a non-negative integer")

    episodes = manifest.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError("manifest episodes must be a non-empty list")

    root = Path(root)
    counts = {name: 0 for name in action_space}
    frame_counts: list[int] = []

    for index, episode in enumerate(episodes):
        if not isinstance(episode, dict):
            raise TypeError(f"episodes[{index}] must be an object")
        labels = _episode_actions(episode, index, root, action_space)
        for name in labels:
            counts[name] += 1
        frame_counts.append(episode["num_frames"])

    total_frames = sum(frame_counts)
    total_actions = sum(counts.values())
    if total_actions != total_frames:
        raise ValueError(
            f"total actions {total_actions} != total frames {total_frames}"
        )

    return {
        "version": STATS_VERSION,
        "manifest": Path(manifest_path).as_posix() if manifest_path else "",
        "root": root.as_posix(),
        "source": {
            "env_id": env_id,
            "policy": policy,
            "seed": seed,
        },
        "fps": fps,
        "frame_size": [frame_size[0], frame_size[1]],
        "episodes": len(frame_counts),
        "total_frames": total_frames,
        "total_actions": total_actions,
        "total_duration_s": total_frames / fps,
        "frames_per_episode": {
            "min": min(frame_counts),
            "mean": total_frames / len(frame_counts),
            "max": max(frame_counts),
        },
        "action_space": action_space,
        "action_counts": counts,
        "action_share": {
            name: round(count / total_actions, 6) if total_actions else 0.0
            for name, count in counts.items()
        },
    }


def _write_text_atomic(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    except BaseException:
        if temporary.exists():
            temporary.unlink()
        raise


def write_stats_file(stats: dict[str, Any], path: Path) -> None:
    """Write ``stats.json`` atomically with a stable key order."""
    _write_text_atomic(path, json.dumps(stats, indent=2) + "\n")


def render_markdown(stats: dict[str, Any], command: str) -> str:
    """Render the dataset card from computed statistics."""
    source = stats["source"]
    per_episode = stats["frames_per_episode"]

    lines = [
        "# Dataset statistics",
        "",
        "Generated by the command below. Do not edit this file by hand; re-run",
        "the command after the dataset changes.",
        "",
        "```bash",
        command,
        "```",
        "",
        "Frame counts come from `dataset/manifest.json`; action labels come from",
        "each episode's `actions.json`. No numbers are hard-coded.",
        "",
        "## Source",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Environment | `{source['env_id']}` |",
        f"| Policy | `{source['policy']}` |",
        f"| Seed | {source['seed']} |",
        f"| FPS | {stats['fps']} |",
        f"| Frame size | {stats['frame_size'][0]}x{stats['frame_size'][1]} |",
        "",
        "## Overview",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Episodes | {stats['episodes']} |",
        f"| Total frames | {stats['total_frames']} |",
        f"| Total actions | {stats['total_actions']} |",
        (
            f"| Total duration | {stats['total_duration_s']:.2f} s "
            f"({stats['total_frames']} frames / {stats['fps']} fps) |"
        ),
        f"| Frames per episode (min) | {per_episode['min']} |",
        f"| Frames per episode (mean) | {per_episode['mean']:.2f} |",
        f"| Frames per episode (max) | {per_episode['max']} |",
        "",
        "## Action distribution",
        "",
        "| Index | Action | Count | Share |",
        "|---:|---|---:|---:|",
    ]

    for index, name in enumerate(stats["action_space"]):
        lines.append(
            f"| {index} | `{name}` | {stats['action_counts'][name]} | "
            f"{stats['action_share'][name] * 100:.2f}% |"
        )
    lines.append(f"| | **Total** | {stats['total_actions']} | 100.00% |")
    lines.extend(
        [
            "",
            "`RESET` labels frame 0 of every episode, so its count equals the",
            "episode count; it is not a sampled step. `STOP` is a live-session",
            "control and is never recorded, so its count is zero.",
            "",
            "## Sample grid",
            "",
            "`sample_grid.png` shows 16 evenly spaced frames from one episode:",
            "",
            "```bash",
            (
                "python -m dataset.sample_grid --manifest dataset/manifest.json "
                "--root dataset/raw"
            ),
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def write_docs_file(stats: dict[str, Any], path: Path, command: str) -> None:
    """Write ``STATS.md`` atomically from the same numbers as ``stats.json``."""
    _write_text_atomic(path, render_markdown(stats, command))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute dataset statistics from the manifest and action logs."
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
        "--stats-out",
        type=Path,
        default=Path("dataset/processed/stats.json"),
    )
    parser.add_argument(
        "--docs-out",
        type=Path,
        default=Path("docs/dataset/STATS.md"),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        manifest = load_manifest(args.manifest)
        stats = compute_stats(
            manifest, args.root, manifest_path=args.manifest.as_posix()
        )
    except (OSError, TypeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2

    command = (
        "python -m dataset.stats "
        f"--manifest {args.manifest.as_posix()} "
        f"--root {args.root.as_posix()}"
    )
    write_stats_file(stats, args.stats_out)
    write_docs_file(stats, args.docs_out, command)

    print(
        f"OK: {stats['episodes']} episode(s), {stats['total_frames']} frame(s), "
        f"{stats['total_duration_s']:.2f} s"
    )
    print(f"Wrote {args.stats_out.as_posix()}")
    print(f"Wrote {args.docs_out.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
