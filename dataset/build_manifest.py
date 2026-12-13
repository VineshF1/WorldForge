"""Build ``dataset/manifest.json`` from recorded episodes.

    python -m dataset.build_manifest --root dataset/raw \
        --out dataset/manifest.json \
        --env-id AI2-THOR/FloorPlan_Train1_1 --fps 10 --frame-size 128 128
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dataset.manifest import build_manifest, write_manifest

DEFAULT_ENV_ID = "AI2-THOR/FloorPlan_Train1_1"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build the Week 1 dataset manifest."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("dataset/raw"),
        help="directory containing episode directories",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("dataset/manifest.json"),
        help="manifest path to write",
    )
    parser.add_argument("--env-id", default=DEFAULT_ENV_ID)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument(
        "--frame-size",
        type=int,
        nargs=2,
        default=(128, 128),
        metavar=("WIDTH", "HEIGHT"),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    width, height = args.frame_size

    try:
        manifest = build_manifest(
            root=args.root,
            env_id=args.env_id,
            fps=args.fps,
            frame_size=(width, height),
        )
    except (OSError, TypeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    write_manifest(manifest, args.out)
    frames = sum(episode["num_frames"] for episode in manifest["episodes"])
    print(
        f"Wrote {args.out}: {len(manifest['episodes'])} episode(s), "
        f"{frames} frame(s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
