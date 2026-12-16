"""Render a 4x4 sample grid from one recorded episode.

The grid is a documentation asset, not a dataset artifact: it is written to
``docs/dataset/sample_grid.png`` and must stay under 500 KB.

    python -m dataset.sample_grid --manifest dataset/manifest.json --root dataset/raw
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

COLUMNS = 4
TILES = COLUMNS * COLUMNS
TILE_SIZE = 128
GAP = 6
LABEL_HEIGHT = 18
BACKGROUND = (12, 13, 14)
LABEL_COLOR = (236, 236, 235)
MAX_GRID_BYTES = 500 * 1024


def _font() -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=11)
    except TypeError:  # Pillow < 10.1 has no sized default font
        return ImageFont.load_default()


def select_frames(total: int, count: int = TILES) -> list[int]:
    """Return ``count`` evenly spaced frame indices, including first and last."""
    if count < 1:
        raise ValueError(f"count must be at least 1, got {count}")
    if total < count:
        raise ValueError(
            f"episode has {total} frame(s); a {count}-tile grid needs at least {count}"
        )
    if count == 1:
        return [0]

    indices = [round(index * (total - 1) / (count - 1)) for index in range(count)]
    if len(set(indices)) != count:
        raise ValueError(
            f"cannot pick {count} distinct frames from {total}: {indices}"
        )
    return indices


def _load_action_labels(actions_path: Path) -> list[str]:
    try:
        payload = json.loads(actions_path.read_text(encoding="utf-8"))
    except OSError as error:
        raise OSError(f"cannot read {actions_path}: {error}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid actions.json in {actions_path}: {error}") from error

    if not isinstance(payload, dict):
        raise TypeError(f"{actions_path}: actions.json must contain an object")
    entries = payload.get("actions")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{actions_path}: actions must be a non-empty list")

    labels: list[str] = []
    for position, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise TypeError(f"{actions_path}: actions[{position}] must be an object")
        name = entry.get("action")
        if not isinstance(name, str) or not name:
            raise ValueError(
                f"{actions_path}: actions[{position}].action must be a string"
            )
        labels.append(name)
    return labels


def _pick_episode(
    manifest: dict, root: Path
) -> tuple[dict[str, Any], list[int], list[str]]:
    episodes = manifest.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError("manifest episodes must be a non-empty list")

    root = Path(root)
    for index, episode in enumerate(episodes):
        if not isinstance(episode, dict):
            raise TypeError(f"episodes[{index}] must be an object")

        num_frames = episode.get("num_frames")
        if not isinstance(num_frames, int) or isinstance(num_frames, bool):
            raise TypeError(f"episodes[{index}].num_frames must be an integer")
        if num_frames < TILES:
            continue

        directory = episode.get("dir")
        if not isinstance(directory, str) or not directory:
            raise ValueError(f"episodes[{index}].dir must be a non-empty string")

        episode_dir = root / directory
        frames_dir = episode_dir / "frames"
        indices = select_frames(num_frames)
        missing = [
            index
            for index in indices
            if not (frames_dir / f"{index:06d}.png").is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"episode {episode.get('id')!r}: missing frame file(s) "
                f"{', '.join(f'{index:06d}.png' for index in missing)}"
            )

        labels = _load_action_labels(episode_dir / "actions.json")
        if len(labels) != num_frames:
            raise ValueError(
                f"episode {episode.get('id')!r}: manifest num_frames={num_frames}, "
                f"actions.json has {len(labels)} entrie(s)"
            )

        return episode, indices, labels
    raise ValueError(f"no episode has at least {TILES} frames for a {COLUMNS}x{COLUMNS} grid")


def build_grid(
    manifest: dict,
    root: Path,
    out_path: Path,
    *,
    tile_size: int = TILE_SIZE,
) -> dict[str, Any]:
    """Render the grid and return a summary of what was drawn."""
    if tile_size < 1:
        raise ValueError(f"tile_size must be positive, got {tile_size}")

    episode, indices, labels = _pick_episode(manifest, root)
    episode_dir = Path(root) / episode["dir"]
    frames_dir = episode_dir / "frames"
    font = _font()

    cell_height = tile_size + LABEL_HEIGHT
    width = COLUMNS * tile_size + (COLUMNS + 1) * GAP
    height = COLUMNS * cell_height + (COLUMNS + 1) * GAP
    canvas = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(canvas)

    for position, frame_index in enumerate(indices):
        row, column = divmod(position, COLUMNS)
        left = GAP + column * (tile_size + GAP)
        top = GAP + row * (cell_height + GAP)

        with Image.open(frames_dir / f"{frame_index:06d}.png") as image:
            tile = image.convert("RGB").resize(
                (tile_size, tile_size), Image.Resampling.LANCZOS
            )
        canvas.paste(tile, (left, top))

        label = f"{frame_index:03d} {labels[frame_index]}"
        draw.text(
            (left + 2, top + tile_size + 2),
            label,
            fill=LABEL_COLOR,
            font=font,
        )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = out_path.with_name(out_path.name + ".tmp")
    try:
        canvas.save(temporary, format="PNG", optimize=True)
        size_bytes = temporary.stat().st_size
        if size_bytes > MAX_GRID_BYTES:
            raise ValueError(
                f"grid is {size_bytes} bytes, over the {MAX_GRID_BYTES}-byte budget; "
                "reduce --tile-size"
            )
        os.replace(temporary, out_path)
    except BaseException:
        if temporary.exists():
            temporary.unlink()
        raise

    return {
        "episode_id": episode.get("id"),
        "frames": indices,
        "width": width,
        "height": height,
        "bytes": size_bytes,
        "path": out_path,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render a 4x4 sample grid from one recorded episode."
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
        "--out",
        type=Path,
        default=Path("docs/dataset/sample_grid.png"),
    )
    parser.add_argument("--tile-size", type=int, default=TILE_SIZE)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        payload = json.loads(args.manifest.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise TypeError(f"manifest {args.manifest} must be a JSON object")
        summary = build_grid(
            payload,
            args.root,
            args.out,
            tile_size=args.tile_size,
        )
    except (OSError, TypeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2

    print(
        f"OK: {summary['episode_id']}: {len(summary['frames'])} frame(s) "
        f"from {summary['frames'][0]:03d} to {summary['frames'][-1]:03d}"
    )
    print(
        f"Wrote {summary['path'].as_posix()}: "
        f"{summary['width']}x{summary['height']}, "
        f"{summary['bytes'] / 1024:.1f} KiB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
