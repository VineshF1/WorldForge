"""Validate the frozen dataset configurations."""

from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def load_config(name: str) -> dict:
    with (CONFIG_DIR / name).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def test_ai2thor_source_fields() -> None:
    config = load_config("ai2thor.yaml")
    assert config["env_id"] == "AI2-THOR/FloorPlan_Train1_1"
    assert config["scene"] == "FloorPlan_Train1_1"
    assert config["smoke_scene"] == "FloorPlan10"


def test_ai2thor_recording_fields() -> None:
    config = load_config("ai2thor.yaml")
    assert config["fps"] == 10
    assert config["frame_size"] == [128, 128]
    assert config["grid_size"] == 0.25
    assert config["rotate_degrees"] == 30


def test_ai2thor_action_map_is_complete() -> None:
    config = load_config("ai2thor.yaml")
    assert config["action_map"] == {
        "NOOP": "Pass",
        "MOVE_FORWARD": "MoveAhead",
        "MOVE_BACKWARD": "MoveBack",
        "TURN_LEFT": "RotateLeft",
        "TURN_RIGHT": "RotateRight",
        "PICK_OBJECT": "PickupObject",
        "STOP": "end_episode",
        "RESET": "controller.reset()",
    }


def test_vizdoom_fallback_mapping() -> None:
    config = load_config("vizdoom.yaml")
    assert config["env_id"] == "ViZDoom/deadly_corridor"
    assert config["scenario"] == "deadly_corridor"
    assert config["fps"] == 10
    assert config["frame_size"] == [128, 128]
    assert config["action_map"] == {
        "NOOP": [],
        "MOVE_FORWARD": ["MOVE_FORWARD"],
        "MOVE_BACKWARD": ["MOVE_BACKWARD"],
        "TURN_LEFT": ["TURN_LEFT"],
        "TURN_RIGHT": ["TURN_RIGHT"],
        "PICK_OBJECT": ["USE"],
        "STOP": "end_episode",
        "RESET": "new_episode",
    }
