"""Tests for the episode recorder, using a synthetic AI2-THOR controller."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from dataset.record_episodes import (
    CANONICAL_ACTIONS,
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
    def __init__(self, frame, position, rotation):
        self.frame = frame
        self.metadata = {
            "lastActionSuccess": True,
            "errorMessage": "",
            "agent": {
                "position": dict(position),
                "rotation": dict(rotation),
                "cameraHorizon": 0.0,
            },
            "objects": [dict(PICKUP_OBJECT)],
        }


class FakeController:
    """Minimal controller: ignores constructor pose, requires one Teleport."""

    def __init__(self, **kwargs):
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
