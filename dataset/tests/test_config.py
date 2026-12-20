"""Validate the frozen dataset configurations."""

from pathlib import Path

import yaml

from dataset.manifest import ACTION_SPACE

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
CARD_PATH = (
    Path(__file__).resolve().parents[2] / "docs" / "dataset" / "DATASET_CARD.md"
)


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
        "NONE": "Pass",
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
        "NONE": [],
        "MOVE_FORWARD": ["MOVE_FORWARD"],
        "MOVE_BACKWARD": ["MOVE_BACKWARD"],
        "TURN_LEFT": ["TURN_LEFT"],
        "TURN_RIGHT": ["TURN_RIGHT"],
        "PICK_OBJECT": ["USE"],
        "STOP": "end_episode",
        "RESET": "new_episode",
    }


def test_hm3d_source_and_recording_fields() -> None:
    config = load_config("habitat_hm3d.yaml")
    assert config["env_id"] == "habitat/hm3d-minival"
    assert config["simulator"] == "habitat-sim"
    assert config["split"] == "minival"
    assert "scene_dataset_config" not in config
    assert config["smoke_scene"] == "00800-TEEsavR23oF"
    assert config["fps"] == 10
    assert config["frame_size"] == [128, 128]
    assert config["observations"] == ["rgb", "depth"]


def test_hm3d_scene_list() -> None:
    config = load_config("habitat_hm3d.yaml")
    scenes = config["scenes"]
    assert len(scenes) == 10
    assert len(set(scenes)) == len(scenes)
    assert config["smoke_scene"] in scenes
    assert all(scene[:5].isdigit() and "-" in scene for scene in scenes)


def test_hm3d_supported_actions_match_mapping() -> None:
    config = load_config("habitat_hm3d.yaml")
    assert config["action_map"] == {
        "NONE": "no_step",
        "MOVE_FORWARD": "move_forward",
        "MOVE_BACKWARD": "move_backward",
        "TURN_LEFT": "turn_left",
        "TURN_RIGHT": "turn_right",
        "RESET": "env.reset()",
    }
    assert config["supported_actions"] == [
        "NONE",
        "MOVE_FORWARD",
        "MOVE_BACKWARD",
        "TURN_LEFT",
        "TURN_RIGHT",
    ]
    assert set(config["supported_actions"]) == set(config["action_map"]) - {
        "RESET"
    }
    assert set(config["supported_actions"]) <= set(ACTION_SPACE)


def test_hm3d_custom_actions_are_never_masked_or_fabricated() -> None:
    config = load_config("habitat_hm3d.yaml")
    masked = config["masked_actions"]
    assert masked == []
    assert "MOVE_BACKWARD" not in masked
    assert "PICK_OBJECT" not in masked
    assert "MOVE_BACKWARD" in config["supported_actions"]
    assert "PICK_OBJECT" not in config["supported_actions"]
    assert config["pick_source"] == "AI2-THOR"
    assert config["action_parameters"] == {
        "forward_step_m": 0.25,
        "backward_step_m": -0.25,
        "turn_angle_deg": 30,
    }


def test_hm3d_dataset_card_declares_supported_actions() -> None:
    config = load_config("habitat_hm3d.yaml")
    card = CARD_PATH.read_text(encoding="utf-8")
    assert "## Week 2 HM3D dataset" in card
    week2 = card.split("## Week 2 HM3D dataset", 1)[1]
    assert "`habitat/hm3d-minival`" in week2
    for action in config["supported_actions"]:
        assert f"`{action}`" in week2
    assert "`PICK_OBJECT`" in week2
    assert "AI2-THOR is the pick source" in week2
    assert "masked `MOVE_BACKWARD`" not in week2
    assert "masks `MOVE_BACKWARD`" not in week2
    assert "masks `PICK_OBJECT`" not in week2
    assert "| masked |" not in week2
