"""Unit tests for the HM3D episode recorder using a fake engine."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from dataset.record_hm3d import (
    build_control_specs,
    build_parser,
    load_config,
    normalise_rgb,
    record_episode,
    validate_episode_id,
    validate_recording_config,
)


class FakeHM3DEngine:
    """Engine stand-in: no simulator, deterministic pose and RGB/depth."""

    def __init__(self, *, with_depth: bool = True, noop_backward: bool = False):
        self.with_depth = with_depth
        self.noop_backward = noop_backward
        self.reset_calls = 0
        self.step_actions: list[str] = []
        self.closed = False
        self._pose = np.zeros(3, dtype=np.float64)
        self._frame_index = 0

    def _observations(self) -> dict:
        rgb = np.full(
            (8, 12, 3),
            self._frame_index % 256,
            dtype=np.uint8,
        )
        rgb[:, :, 1] = (self._frame_index * 3) % 256
        observations = {"rgb": rgb}
        if self.with_depth:
            observations["depth"] = np.full(
                (8, 12),
                1.5 + self._frame_index * 0.1,
                dtype=np.float32,
            )
        return observations

    def reset(self) -> dict:
        self.reset_calls += 1
        self._pose = np.zeros(3, dtype=np.float64)
        self._frame_index = 0
        return self._observations()

    def step(self, action: str) -> dict:
        self.step_actions.append(action)
        if action == "MOVE_FORWARD":
            self._pose[0] += 0.25
        elif action == "MOVE_BACKWARD":
            if not self.noop_backward:
                self._pose[0] -= 0.25
        elif action in ("TURN_LEFT", "TURN_RIGHT"):
            self._pose[2] += 0.5 if action == "TURN_LEFT" else -0.5
        elif action == "NONE":
            pass
        else:
            raise AssertionError(f"unexpected action: {action!r}")
        self._frame_index += 1
        return self._observations()

    def pose(self) -> np.ndarray:
        return self._pose.copy()

    def close(self) -> None:
        self.closed = True


def _record(
    tmp_path: Path,
    *,
    engine: FakeHM3DEngine | None = None,
    seed: int = 0,
    steps: int = 60,
    save_depth: bool = False,
    supported_actions: list[str] | None = None,
    episode_id: str = "ep_1001",
):
    config = load_config()
    if supported_actions is None:
        supported_actions = validate_recording_config(config)
    if engine is None:
        engine = FakeHM3DEngine(with_depth=save_depth)
    summary = record_episode(
        episode_id=episode_id,
        scene="00800-TEEsavR23oF",
        steps=steps,
        fps=int(config["fps"]),
        out=tmp_path / "hm3d",
        seed=seed,
        width=12,
        height=8,
        supported_actions=supported_actions,
        engine_factory=lambda: engine,
        save_depth_flag=save_depth,
    )
    return summary, engine, tmp_path / "hm3d"


def test_config_declares_supported_actions_and_custom_backward() -> None:
    config = load_config()
    supported = validate_recording_config(config)
    assert supported == [
        "NONE",
        "MOVE_FORWARD",
        "MOVE_BACKWARD",
        "TURN_LEFT",
        "TURN_RIGHT",
    ]
    assert set(supported) == set(config["action_map"]) - {"RESET"}
    assert "STOP" not in supported
    assert "RESET" not in supported
    assert "PICK_OBJECT" not in supported
    assert config["masked_actions"] == []

    specs = build_control_specs(config)
    assert specs["MOVE_BACKWARD"] == ("move_forward", -0.25)
    assert specs["MOVE_FORWARD"] == ("move_forward", 0.25)
    assert specs["TURN_LEFT"] == ("turn_left", 30.0)
    assert specs["TURN_RIGHT"] == ("turn_right", 30.0)
    assert specs["MOVE_BACKWARD"][1] < 0


def test_episode_ids_start_at_ep_1001() -> None:
    assert validate_episode_id("ep_1001") == 1001
    with pytest.raises(ValueError, match="ep_1001"):
        validate_episode_id("ep_0001")


def test_config_recorder_defaults() -> None:
    config = load_config()
    assert config["recorder"] == {
        "episode_start_index": 1001,
        "default_steps": 60,
        "default_seed": 0,
    }
    parser = build_parser(config)
    args = parser.parse_args([])
    assert args.episode_id == "ep_1001"
    assert args.steps == 60
    assert args.seed == 0
    assert args.fps == 10
    assert tuple(args.frame_size) == (128, 128)
    assert args.scene == "00800-TEEsavR23oF"


def test_reset_first_and_contract_layout(tmp_path: Path) -> None:
    summary, engine, out = _record(tmp_path, seed=0, steps=60)
    episode_dir = out / "ep_1001"
    payload = json.loads(
        (episode_dir / "actions.json").read_text(encoding="utf-8")
    )

    assert set(payload) == {"episode_id", "fps", "actions"}
    assert payload["episode_id"] == "ep_1001"
    assert payload["fps"] == 10
    assert payload["actions"][0] == {"frame": 0, "action": "RESET"}
    assert [entry["frame"] for entry in payload["actions"]] == list(range(60))
    assert len(payload["actions"]) == 60

    sampled = [entry["action"] for entry in payload["actions"][1:]]
    supported = set(validate_recording_config(load_config()))
    assert all(action in supported for action in sampled)
    assert "STOP" not in sampled
    assert "RESET" not in sampled
    assert "PICK_OBJECT" not in sampled

    assert engine.reset_calls == 1
    assert engine.step_actions == sampled
    assert engine.closed is True
    assert summary["frames"] == summary["actions"] == 60
    assert summary["histogram"]["NONE"] >= 0
    assert sum(summary["histogram"].values()) == 59

    frame_names = sorted(
        path.name for path in (episode_dir / "frames").glob("*.png")
    )
    assert frame_names == [f"{step:06d}.png" for step in range(60)]
    assert not (episode_dir / "depth").exists()
    for name in (frame_names[0], frame_names[-1]):
        with Image.open(episode_dir / "frames" / name) as image:
            assert image.size == (12, 8)
            assert image.mode == "RGB"
    assert not (episode_dir / "actions.json.tmp").exists()


def test_seeded_sampling_is_deterministic(tmp_path: Path) -> None:
    runs = []
    for name in ("first", "second"):
        _, _, out = _record(tmp_path / name, seed=123, steps=60)
        payload = json.loads(
            (out / "ep_1001" / "actions.json").read_text(encoding="utf-8")
        )
        runs.append(payload["actions"])
    assert runs[0] == runs[1]
    assert all(entry["action"] in validate_recording_config(load_config())
               for entry in runs[0][1:])


def test_move_backward_moves_pose_and_noop_fails(tmp_path: Path) -> None:
    summary, _, _ = _record(tmp_path / "ok", seed=0, steps=60)
    assert summary["histogram"]["MOVE_BACKWARD"] > 0
    assert len(summary["backward_moves"]) == summary["histogram"]["MOVE_BACKWARD"]
    assert all(move == pytest.approx(0.25, abs=1e-6)
               for move in summary["backward_moves"])

    engine = FakeHM3DEngine(noop_backward=True)
    with pytest.raises(RuntimeError, match="MOVE_BACKWARD"):
        _record(tmp_path / "noop", engine=engine, seed=0, steps=60)
    assert engine.closed is True


def test_save_depth_writes_only_under_depth_dir(tmp_path: Path) -> None:
    summary, _, out = _record(
        tmp_path, seed=0, steps=10, save_depth=True
    )
    episode_dir = out / "ep_1001"
    depth_names = sorted(
        path.name for path in (episode_dir / "depth").glob("*.npy")
    )
    assert depth_names == [f"{step:06d}.npy" for step in range(10)]
    depth = np.load(episode_dir / "depth" / "000000.npy")
    assert depth.shape == (8, 12)
    assert depth.dtype == np.float32
    assert np.isfinite(depth).all()
    assert float(depth.max()) > 0.0
    assert summary["depth_saved"] is True
    assert not list((episode_dir / "frames").glob("*.npy"))


def test_save_depth_fails_clearly_when_depth_missing(tmp_path: Path) -> None:
    engine = FakeHM3DEngine(with_depth=False)
    with pytest.raises(ValueError, match="depth"):
        _record(tmp_path, engine=engine, seed=0, steps=5, save_depth=True)
    assert engine.closed is True
    assert not (tmp_path / "hm3d" / "ep_1001").exists()


def test_normalise_rgb_resizes_to_contract_frame_size() -> None:
    source = np.zeros((4, 6, 3), dtype=np.uint8)
    normalised = normalise_rgb(source, 12, 8)
    assert normalised.shape == (8, 12, 3)
    assert normalised.dtype == np.uint8
