"""Tests for the episode recorder, using a synthetic AI2-THOR controller."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from dataset.record_episodes import (
    CANONICAL_ACTIONS,
    START_POSITION,
    START_ROTATION,
    find_pick_target,
    record_episodes,
)

DEFAULT_POSITION = {"x": 3.0, "y": 0.9009993076324463, "z": -1.5}
DEFAULT_ROTATION = {"x": 0.0, "y": 270.0, "z": 0.0}

PICKUP_OBJECT = {
    "objectId": "Apple|+00.00|+00.75|+00.00",
    "objectType": "Apple",
    "pickupable": True,
    "visible": True,
    "position": {"x": 0.0, "y": 0.75, "z": 0.0},
}


class FakeEvent:
    def __init__(self, frame, position, rotation, objects=None):
        self.frame = frame
        self.metadata = {
            "lastActionSuccess": True,
            "errorMessage": "",
            "agent": {
                "position": dict(position),
                "rotation": dict(rotation),
                "cameraHorizon": 0.0,
            },
            "objects": [
                dict(obj)
                for obj in (
                    [PICKUP_OBJECT] if objects is None else objects
                )
            ],
        }


class FakeController:
    """Minimal controller: ignores constructor pose, requires one Teleport."""

    def __init__(self, **kwargs):
        self.kwargs = dict(kwargs)
        self.width = kwargs.get("width", 128)
        self.height = kwargs.get("height", 128)
        self.calls = []
        self.teleported = False
        self.stopped = False
        self._step = 0
        self._position = dict(DEFAULT_POSITION)
        self._rotation = dict(DEFAULT_ROTATION)
        self.last_event = self._event()

    def _frame(self):
        return np.full(
            (self.height, self.width, 3),
            self._step % 256,
            dtype=np.uint8,
        )

    def _event(self):
        return FakeEvent(self._frame(), self._position, self._rotation)

    def step(self, action=None, **kwargs):
        self.calls.append((action, kwargs))
        if action == "Teleport":
            self.teleported = True
            self._position = dict(kwargs["position"])
            self._rotation = dict(kwargs["rotation"])
        else:
            if action == "PickupObject":
                assert "objectId" in kwargs
            self._step += 1
        self.last_event = self._event()
        return self.last_event

    def stop(self):
        self.stopped = True


def make_factory():
    instances = []

    def factory(**kwargs):
        controller = FakeController(**kwargs)
        instances.append(controller)
        return controller

    return factory, instances


def record(tmp_path: Path, *, seed: int = 7, episodes: int = 2, steps: int = 10):
    factory, instances = make_factory()
    summaries = record_episodes(
        scene="FloorPlan_Train1_1",
        episodes=episodes,
        steps=steps,
        fps=10,
        out=tmp_path / "raw",
        seed=seed,
        frame_size=(12, 8),
        grid_size=0.25,
        rotate_degrees=30.0,
        controller_factory=factory,
    )
    return summaries, instances, tmp_path / "raw"


def test_recorder_layout(tmp_path: Path) -> None:
    summaries, instances, out = record(tmp_path)

    assert [summary["episode_id"] for summary in summaries] == [
        "ep_0001",
        "ep_0002",
    ]
    assert len(instances) == 2
    assert all(controller.teleported for controller in instances)
    assert all(controller.stopped for controller in instances)
    for controller in instances:
        assert controller.kwargs["scene"] == "FloorPlan_Train1_1"
        assert controller.kwargs["width"] == 12
        assert controller.kwargs["height"] == 8
        assert controller.kwargs["gridSize"] == 0.25
        assert controller.kwargs["snapToGrid"] is True

    for index in range(1, 3):
        episode_id = f"ep_{index:04d}"
        episode_dir = out / episode_id
        payload = json.loads(
            (episode_dir / "actions.json").read_text(encoding="utf-8")
        )

        assert set(payload) == {"episode_id", "fps", "actions"}
        assert payload["episode_id"] == episode_id
        assert payload["fps"] == 10
        assert payload["actions"][0] == {"frame": 0, "action": "RESET"}
        assert [entry["frame"] for entry in payload["actions"]] == list(
            range(10)
        )
        assert all(
            entry["action"] in CANONICAL_ACTIONS
            for entry in payload["actions"][1:]
        )

        frame_names = sorted(
            path.name for path in (episode_dir / "frames").glob("*.png")
        )
        assert frame_names == [f"{step:06d}.png" for step in range(10)]
        assert len(frame_names) == len(payload["actions"])
        assert not (episode_dir / "actions.json.tmp").exists()

        for name in frame_names:
            with Image.open(episode_dir / "frames" / name) as image:
                assert image.size == (12, 8)


def test_seeded_sampling_is_deterministic(tmp_path: Path) -> None:
    runs = []
    for name in ("first", "second"):
        _, _, out = record(tmp_path / name, seed=123, episodes=1, steps=30)
        payload = json.loads(
            (out / "ep_0001" / "actions.json").read_text(encoding="utf-8")
        )
        runs.append(payload["actions"])

    assert runs[0] == runs[1]


def test_sampler_covers_all_canonical_actions(tmp_path: Path) -> None:
    _, _, out = record(tmp_path, seed=0, episodes=1, steps=60)
    payload = json.loads(
        (out / "ep_0001" / "actions.json").read_text(encoding="utf-8")
    )
    used = {entry["action"] for entry in payload["actions"][1:]}

    assert used == set(CANONICAL_ACTIONS)


def test_action_kwargs_match_contract(tmp_path: Path) -> None:
    _, instances, out = record(tmp_path, seed=0, episodes=1, steps=60)
    payload = json.loads(
        (out / "ep_0001" / "actions.json").read_text(encoding="utf-8")
    )
    actions = payload["actions"]
    controller = instances[0]

    teleport_action, teleport_kwargs = controller.calls[0]
    assert teleport_action == "Teleport"
    assert teleport_kwargs["position"] == START_POSITION
    assert teleport_kwargs["rotation"] == START_ROTATION

    engine_calls = controller.calls[1:]
    assert len(engine_calls) == len(actions) - 1

    expected = {
        "NONE": "Pass",
        "MOVE_FORWARD": "MoveAhead",
        "MOVE_BACKWARD": "MoveBack",
        "TURN_LEFT": "RotateLeft",
        "TURN_RIGHT": "RotateRight",
        "PICK_OBJECT": "PickupObject",
    }
    for entry, (engine_action, kwargs) in zip(actions[1:], engine_calls):
        canonical = entry["action"]
        assert engine_action == expected[canonical]
        assert canonical not in {"RESET", "STOP"}
        if canonical in ("MOVE_FORWARD", "MOVE_BACKWARD"):
            assert kwargs == {"moveMagnitude": 0.25}
        elif canonical in ("TURN_LEFT", "TURN_RIGHT"):
            assert kwargs == {"degrees": 30.0}
        elif canonical == "PICK_OBJECT":
            assert set(kwargs) == {"objectId"}
            assert isinstance(kwargs["objectId"], str)
            assert kwargs["objectId"]
        else:
            assert kwargs == {}


def make_object(
    object_id: str,
    *,
    pickupable: bool,
    visible: bool,
    x: float,
    z: float,
) -> dict:
    return {
        "objectId": object_id,
        "objectType": object_id,
        "pickupable": pickupable,
        "visible": visible,
        "position": {"x": x, "y": 0.75, "z": z},
    }


def make_event(objects: list[dict]) -> FakeEvent:
    return FakeEvent(
        np.zeros((8, 12, 3), dtype=np.uint8),
        DEFAULT_POSITION,
        DEFAULT_ROTATION,
        objects=objects,
    )


def test_find_pick_target_prefers_visible_pickupable() -> None:
    invisible_pickupable = make_object(
        "invisible-pickupable",
        pickupable=True,
        visible=False,
        x=3.0,
        z=-1.4,
    )
    visible_pickupable = make_object(
        "visible-pickupable",
        pickupable=True,
        visible=True,
        x=3.5,
        z=-1.5,
    )
    visible_table = make_object(
        "visible-table",
        pickupable=False,
        visible=True,
        x=3.0,
        z=-1.45,
    )

    event = make_event([invisible_pickupable, visible_pickupable, visible_table])
    assert find_pick_target(event)["objectId"] == "visible-pickupable"

    event = make_event([invisible_pickupable, visible_table])
    assert find_pick_target(event)["objectId"] == "visible-table"

    event = make_event([invisible_pickupable])
    assert find_pick_target(event)["objectId"] == "invisible-pickupable"

    assert find_pick_target(make_event([])) is None


def test_failed_startup_preserves_previous_episode(tmp_path: Path) -> None:
    out = tmp_path / "raw"
    previous = out / "ep_0001" / "actions.json"
    previous.parent.mkdir(parents=True)
    previous.write_text('{"episode_id": "previous"}', encoding="utf-8")

    def failing_factory(**kwargs):
        raise RuntimeError("engine failed to start")

    with pytest.raises(RuntimeError, match="engine failed to start"):
        record_episodes(
            scene="FloorPlan_Train1_1",
            episodes=1,
            steps=2,
            fps=10,
            out=out,
            seed=0,
            frame_size=(12, 8),
            grid_size=0.25,
            rotate_degrees=30.0,
            controller_factory=failing_factory,
        )

    assert json.loads(previous.read_text(encoding="utf-8")) == {
        "episode_id": "previous"
    }


class FailingController(FakeController):
    def step(self, action=None, **kwargs):
        if action not in (None, "Teleport"):
            raise RuntimeError("simulated engine failure")
        return super().step(action, **kwargs)


def test_stop_called_when_step_fails(tmp_path: Path) -> None:
    instances = []

    def factory(**kwargs):
        controller = FailingController(**kwargs)
        instances.append(controller)
        return controller

    with pytest.raises(RuntimeError, match="simulated engine failure"):
        record_episodes(
            scene="FloorPlan_Train1_1",
            episodes=1,
            steps=2,
            fps=10,
            out=tmp_path / "raw",
            seed=0,
            frame_size=(12, 8),
            grid_size=0.25,
            rotate_degrees=30.0,
            controller_factory=factory,
        )

    assert len(instances) == 1
    assert instances[0].stopped is True
