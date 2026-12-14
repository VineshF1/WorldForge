"""Record action-labelled AI2-THOR episodes in the Week 1 contract layout.

Each episode is written as::

    <out>/ep_0001/frames/000000.png ... 000059.png
    <out>/ep_0001/actions.json

``actions[0]`` is always ``RESET`` and produced frame 0 from the fixed start
pose. Every later action produced the frame with the same index. There is no
engine done flag; an episode ends after ``--steps`` frames. ``STOP`` is a
frontend control and is never recorded.

Determinism comes from the fixed pose plus a seeded ``random.Random``. AI2-THOR
does not accept a seed. The default scene is the RoboTHOR apartment
``FloorPlan_Train1_1``; the start pose is an open room found by probing its
reachable positions, with pickupables in view, so a 60-step random episode does
not sit against a wall and picks are not all invisible no-ops.

Run from the repository root (headless Linux needs Xvfb; on Windows use the
Linux Docker image in ``dataset/docker/ai2thor.Dockerfile``)::

    python -m dataset.record_episodes --scene FloorPlan_Train1_1 \
        --episodes 2 --steps 60 --fps 10 --out dataset/raw --seed 0
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from pathlib import Path

import numpy as np
import yaml

CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "ai2thor.yaml"

# Canonical actions sampled during an episode. RESET and STOP are never
# sampled: RESET only labels frame 0, STOP is a frontend control.
CANONICAL_ACTIONS = (
    "NONE",
    "MOVE_FORWARD",
    "MOVE_BACKWARD",
    "TURN_LEFT",
    "TURN_RIGHT",
    "PICK_OBJECT",
)

DEFAULT_SCENE = "FloorPlan_Train1_1"

# Open room pose in FloorPlan_Train1_1, found by probing reachable positions
# for open space plus visible pickupables. yaw=270 faces the table, keeps
# forward/backward movement open, and puts several pickupables in reach so
# PICK_OBJECT can actually succeed instead of being an invisible no-op.
START_POSITION = {"x": 3.0, "y": 0.9009993076324463, "z": -2.25}
START_ROTATION = {"x": 0.0, "y": 270.0, "z": 0.0}

POSITION_TOLERANCE = 1e-3
YAW_TOLERANCE = 0.5


def load_action_map() -> dict[str, str]:
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)["action_map"]


ACTION_MAP = load_action_map()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Record action-labelled AI2-THOR episodes."
    )
    parser.add_argument("--scene", default=DEFAULT_SCENE)
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--out", type=Path, default=Path("dataset/raw"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--frame-size",
        type=int,
        nargs=2,
        default=(128, 128),
        metavar=("WIDTH", "HEIGHT"),
    )
    parser.add_argument("--grid-size", type=float, default=0.25)
    parser.add_argument("--rotate-degrees", type=float, default=30.0)
    return parser


def yaw_delta(first: float, second: float) -> float:
    return abs((first - second + 180.0) % 360.0 - 180.0)


def pose_matches(event) -> bool:
    agent = event.metadata.get("agent", {})
    position = agent.get("position", {})
    rotation = agent.get("rotation", {})
    if not position or not rotation:
        return False
    return (
        abs(position["x"] - START_POSITION["x"]) <= POSITION_TOLERANCE
        and abs(position["y"] - START_POSITION["y"]) <= POSITION_TOLERANCE
        and abs(position["z"] - START_POSITION["z"]) <= POSITION_TOLERANCE
        and yaw_delta(rotation["y"], START_ROTATION["y"]) <= YAW_TOLERANCE
    )


def create_controller(
    scene: str,
    width: int,
    height: int,
    grid_size: float,
    controller_class,
):
    """Start a controller at the fixed pose, teleporting if needed."""
    kwargs = {
        "scene": scene,
        "width": width,
        "height": height,
        "gridSize": grid_size,
        "snapToGrid": True,
    }
    controller = None
    try:
        try:
            # AI2-THOR accepts extra initialization kwargs but currently
            # ignores position/rotation, so the pose is verified below.
            controller = controller_class(
                **kwargs,
                position=dict(START_POSITION),
                rotation=dict(START_ROTATION),
            )
        except TypeError:
            controller = controller_class(**kwargs)

        event = controller.last_event
        if not pose_matches(event):
            event = controller.step(
                action="Teleport",
                position=dict(START_POSITION),
                rotation=dict(START_ROTATION),
            )
        if not event.metadata.get("lastActionSuccess", False):
            raise RuntimeError(
                "Teleport to fixed start pose failed: "
                f"{event.metadata.get('errorMessage', 'unknown error')}"
            )
        if not pose_matches(event):
            raise RuntimeError("controller is not at the fixed start pose")
        return controller, event
    except Exception:
        if controller is not None:
            try:
                controller.stop()
            except Exception as error:  # noqa: BLE001 - preserve original error
                print(f"Failed to stop controller after setup failure: {error!r}")
        raise


def find_pick_target(event):
    """Return a real objectId for PickupObject.

    Prefer the nearest visible pickupable, then the nearest visible object. If
    the camera currently sees nothing, fall back to the nearest object so a
    real objectId is still passed; AI2-THOR turns that into a failed no-op and
    the frame is unchanged.
    """
    agent = event.metadata["agent"]["position"]

    def distance(obj) -> float:
        position = obj["position"]
        return (position["x"] - agent["x"]) ** 2 + (
            position["z"] - agent["z"]
        ) ** 2

    objects = event.metadata.get("objects", [])
    visible = [obj for obj in objects if obj.get("visible")]
    visible_pickupables = [obj for obj in visible if obj.get("pickupable")]
    if visible_pickupables:
        return min(visible_pickupables, key=distance)
    if visible:
        return min(visible, key=distance)
    if objects:
        return min(objects, key=distance)
    return None


def step_kwargs(
    canonical: str,
    event,
    grid_size: float,
    rotate_degrees: float,
) -> dict:
    if canonical in ("MOVE_FORWARD", "MOVE_BACKWARD"):
        return {"moveMagnitude": grid_size}
    if canonical in ("TURN_LEFT", "TURN_RIGHT"):
        return {"degrees": rotate_degrees}
    if canonical == "PICK_OBJECT":
        target = find_pick_target(event)
        if target is None:
            raise RuntimeError("PICK_OBJECT sampled but no object exists")
        return {"objectId": target["objectId"]}
    return {}


def validate_frame(frame, width: int, height: int, context: str) -> None:
    if not hasattr(frame, "shape") or tuple(frame.shape) != (height, width, 3):
        raise RuntimeError(
            f"{context}: expected frame shape {(height, width, 3)}, "
            f"got {getattr(frame, 'shape', None)}"
        )
    if frame.dtype != np.uint8:
        raise RuntimeError(f"{context}: expected uint8 frame, got {frame.dtype}")


def save_frame(frame, path: Path, width: int, height: int) -> None:
    from PIL import Image

    validate_frame(frame, width, height, path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frame).save(path)


def write_actions(path: Path, payload: dict) -> None:
    """Write actions.json atomically via actions.json.tmp + rename."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def record_episode(
    *,
    index: int,
    scene: str,
    steps: int,
    fps: int,
    out: Path,
    seed: int,
    width: int,
    height: int,
    grid_size: float,
    rotate_degrees: float,
    controller_factory,
) -> dict:
    episode_id = f"ep_{index + 1:04d}"
    episode_dir = out / episode_id
    frames_dir = episode_dir / "frames"

    controller = None
    try:
        # Start the engine before touching an existing recording: a failed
        # startup must not destroy the previous valid episode.
        controller, event = create_controller(
            scene=scene,
            width=width,
            height=height,
            grid_size=grid_size,
            controller_class=controller_factory,
        )

        # Replace the previous recording so a shorter rerun cannot leave stale
        # frames behind and make the frame/action counts disagree.
        if episode_dir.exists():
            shutil.rmtree(episode_dir)
        frames_dir.mkdir(parents=True)
        save_frame(event.frame, frames_dir / "000000.png", width, height)
        actions = [{"frame": 0, "action": "RESET"}]

        # Offset by episode so a multi-episode run explores different
        # trajectories while a single episode stays reproducible from --seed.
        rng = random.Random(seed + index)
        for step in range(1, steps):
            canonical = rng.choice(CANONICAL_ACTIONS)
            event = controller.step(
                action=ACTION_MAP[canonical],
                **step_kwargs(canonical, event, grid_size, rotate_degrees),
            )
            save_frame(
                event.frame,
                frames_dir / f"{step:06d}.png",
                width,
                height,
            )
            actions.append({"frame": step, "action": canonical})

        expected = [f"{step:06d}.png" for step in range(len(actions))]
        actual = sorted(path.name for path in frames_dir.glob("*.png"))
        if actual != expected:
            raise RuntimeError(
                f"{episode_id}: frame files are not contiguous: {actual[:3]}..."
            )

        write_actions(
            episode_dir / "actions.json",
            {"episode_id": episode_id, "fps": fps, "actions": actions},
        )

        histogram = {action: 0 for action in CANONICAL_ACTIONS}
        for entry in actions[1:]:
            histogram[entry["action"]] += 1
        return {
            "episode_id": episode_id,
            "frames": len(actions),
            "actions": len(actions),
            "histogram": histogram,
        }
    finally:
        if controller is not None:
            try:
                controller.stop()
            except Exception as error:  # noqa: BLE001 - best-effort cleanup
                print(f"Failed to stop {episode_id} controller: {error!r}")


def record_episodes(
    *,
    scene: str,
    episodes: int,
    steps: int,
    fps: int,
    out: Path,
    seed: int,
    frame_size: tuple[int, int],
    grid_size: float,
    rotate_degrees: float,
    controller_factory,
) -> list[dict]:
    width, height = frame_size
    out.mkdir(parents=True, exist_ok=True)
    summaries = []
    for index in range(episodes):
        summary = record_episode(
            index=index,
            scene=scene,
            steps=steps,
            fps=fps,
            out=out,
            seed=seed,
            width=width,
            height=height,
            grid_size=grid_size,
            rotate_degrees=rotate_degrees,
            controller_factory=controller_factory,
        )
        summaries.append(summary)
        print(
            f"{summary['episode_id']}: frames={summary['frames']} "
            f"actions={summary['actions']} histogram={summary['histogram']}"
        )
    return summaries


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.episodes < 1:
        raise SystemExit("--episodes must be at least 1")
    if args.steps < 1:
        raise SystemExit("--steps must be at least 1")
    if args.fps < 1:
        raise SystemExit("--fps must be at least 1")
    width, height = args.frame_size
    if width < 1 or height < 1:
        raise SystemExit("--frame-size values must be positive")
    if args.grid_size <= 0:
        raise SystemExit("--grid-size must be positive")
    if args.rotate_degrees <= 0:
        raise SystemExit("--rotate-degrees must be positive")

    # Imported here so tests can import the recorder without the Unity build.
    from ai2thor.controller import Controller

    record_episodes(
        scene=args.scene,
        episodes=args.episodes,
        steps=args.steps,
        fps=args.fps,
        out=args.out,
        seed=args.seed,
        frame_size=(width, height),
        grid_size=args.grid_size,
        rotate_degrees=args.rotate_degrees,
        controller_factory=Controller,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
