"""Smoke-test the AI2-THOR build and the frozen action mapping.

Run from the repository root on Linux/macOS (headless Linux needs Xvfb):

    xvfb-run -a python scripts/check_ai2thor.py

On Windows, start Xvfb inside the Linux container described in
``dataset/docker/ai2thor.Dockerfile`` (see ``docs/decisions/0001-dataset.md``
for the verified command).

The script loads the small iTHOR smoke scene first so a broken Unity build is
caught before paying the cost of a RoboTHOR apartment. It then loads the
training scene, runs the five mapped actions from the deterministic reset
pose, and saves one frame per scene to ``dataset/raw/_smoke/`` (gitignored).
"""

from __future__ import annotations

from pathlib import Path

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "dataset" / "configs" / "ai2thor.yaml"
SMOKE_DIR = ROOT / "dataset" / "raw" / "_smoke"

# Canonical actions exercised in order, using the names from the contract.
SMOKE_ACTIONS = ["NOOP", "MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT", "PICK_OBJECT"]


def load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def controller_kwargs(config: dict) -> dict:
    width, height = config["frame_size"]
    return {
        "width": width,
        "height": height,
        "gridSize": config["grid_size"],
        "snapToGrid": True,
    }


def action_kwargs(config: dict, canonical: str) -> dict:
    if canonical in ("MOVE_FORWARD", "MOVE_BACKWARD"):
        return {"moveMagnitude": config["grid_size"]}
    if canonical in ("TURN_LEFT", "TURN_RIGHT"):
        return {"degrees": config["rotate_degrees"]}
    return {}


def describe_pose(event) -> dict:
    agent = event.metadata["agent"]
    return {
        "position": agent["position"],
        "rotation": agent["rotation"],
        "cameraHorizon": agent["cameraHorizon"],
    }


def find_pickable(event):
    """Return the nearest visible pickupable object, else the nearest one."""
    agent = event.metadata["agent"]["position"]

    def distance(obj) -> float:
        position = obj["position"]
        return (position["x"] - agent["x"]) ** 2 + (
            position["z"] - agent["z"]
        ) ** 2

    candidates = [
        obj for obj in event.metadata.get("objects", []) if obj.get("pickupable")
    ]
    if not candidates:
        return None
    visible = [obj for obj in candidates if obj.get("visible")]
    return min(visible or candidates, key=distance)


def save_frame(event, name: str) -> Path:
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    path = SMOKE_DIR / f"{name}.png"
    Image.fromarray(event.frame).save(path)
    return path


def main() -> int:
    config = load_config()
    kwargs = controller_kwargs(config)

    # Imported here so linting and ``--help`` do not need the Unity build.
    from ai2thor.controller import Controller

    smoke = None
    training = None
    try:
        # 1. Smoke scene first: proves the Unity build launches.
        print(f"Loading smoke scene {config['smoke_scene']} ...")
        smoke = Controller(scene=config["smoke_scene"], **kwargs)
        smoke_event = smoke.last_event
        print(
            f"Smoke frame shape: {smoke_event.frame.shape} "
            f"dtype={smoke_event.frame.dtype}"
        )
        smoke_path = save_frame(smoke_event, f"smoke_{config['smoke_scene']}")
        print(f"Saved smoke frame: {smoke_path}")

        # 2. Training scene. If the apartment will not load, record the
        #    downgrade to the smoke scene instead of faking 3D data.
        scene = config["scene"]
        print(f"Loading training scene {scene} ...")
        try:
            training = Controller(scene=scene, **kwargs)
        except Exception as error:  # noqa: BLE001 - surface the engine error
            print(f"Training scene failed to load: {error!r}")
            scene = config["smoke_scene"]
            print(f"Downgrading training recording to {scene}.")
            training = Controller(scene=scene, **kwargs)

        event = training.reset()
        scene_name = event.metadata.get("sceneName", scene)
        print(f"Training scene name: {scene_name}")
        try:
            robothor_scenes = training.robothor_scenes()
            print(f"RoboTHOR scenes available: {len(robothor_scenes)}")
        except Exception as error:  # noqa: BLE001 - report, do not hide
            print(f"robothor_scenes() unavailable: {error!r}")

        start_pose = describe_pose(event)
        print(f"Fixed start pose: {start_pose}")
        training_path = save_frame(event, f"train_{scene_name}")
        print(f"Saved training frame: {training_path}")

        # 3. Run the five mapped actions from the fixed start pose.
        action_map = config["action_map"]
        all_succeeded = True
        for canonical in SMOKE_ACTIONS:
            engine_action = action_map[canonical]
            extra = action_kwargs(config, canonical)
            note = ""
            if canonical == "PICK_OBJECT":
                target = find_pickable(event)
                if target is None:
                    print("PICK_OBJECT -> PickupObject: no pickupable object found")
                    all_succeeded = False
                    continue
                extra = {"objectId": target["objectId"]}
                note = f" object={target['objectType']} id={target['objectId']}"

            event = training.step(action=engine_action, **extra)
            success = bool(event.metadata.get("lastActionSuccess"))
            all_succeeded = all_succeeded and success
            error = event.metadata.get("errorMessage", "")
            print(
                f"{canonical} -> {engine_action}{note}: "
                f"frame={event.frame.shape} dtype={event.frame.dtype} "
                f"success={success} position={event.metadata['agent']['position']}"
                + (f" error={error!r}" if error else "")
            )

        return 0 if all_succeeded else 1
    finally:
        # 4. Stop both controllers, even if a step failed.
        for name, controller in (("training", training), ("smoke", smoke)):
            if controller is not None:
                try:
                    controller.stop()
                    print(f"Stopped {name} controller.")
                except Exception as error:  # noqa: BLE001 - best-effort cleanup
                    print(f"Failed to stop {name} controller: {error!r}")


if __name__ == "__main__":
    raise SystemExit(main())
