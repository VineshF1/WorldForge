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
    build_split_schedule,
    depth_dir_for,
    load_config,
    normalise_rgb,
    record_episode,
    record_schedule,
    validate_episode_id,
    validate_recording_config,
    validate_train_val_config,
)


class FakeHM3DEngine:
    """Engine stand-in: no simulator, deterministic pose and RGB/depth."""

    def __init__(
        self,
        *,
        with_depth: bool = True,
        zero_depth: bool = False,
        drop_depth_after: int | None = None,
        noop_backward: bool = False,
        noop_backward_first: int = 0,
    ):
        self.with_depth = with_depth
        self.zero_depth = zero_depth
        self.drop_depth_after = drop_depth_after
        self.noop_backward = noop_backward
        self.noop_backward_first = noop_backward_first
        self.backward_calls = 0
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
        has_depth = self.with_depth and (
            self.drop_depth_after is None
            or self._frame_index <= self.drop_depth_after
        )
        if has_depth and self.zero_depth:
            observations["depth"] = np.zeros(
                (8, 12),
                dtype=np.float32,
            )
        elif has_depth:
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
            self.backward_calls += 1
            if (
                not self.noop_backward
                and self.backward_calls > self.noop_backward_first
            ):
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
    max_backward_retries: int = 0,
    out_dir: Path | None = None,
):
    config = load_config()
    if supported_actions is None:
        supported_actions = validate_recording_config(config)
    if engine is None:
        engine = FakeHM3DEngine(with_depth=save_depth)
    out = out_dir if out_dir is not None else tmp_path / "hm3d"
    summary = record_episode(
        episode_id=episode_id,
        scene="00800-TEEsavR23oF",
        steps=steps,
        fps=int(config["fps"]),
        out=out,
        seed=seed,
        width=12,
        height=8,
        supported_actions=supported_actions,
        engine_factory=lambda: engine,
        save_depth_flag=save_depth,
        max_backward_retries=max_backward_retries,
    )
    return summary, engine, out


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
        "max_backward_retries": 25,
    }
    parser = build_parser(config)
    args = parser.parse_args([])
    assert args.episode_id == "ep_1001"
    assert args.steps == 60
    assert args.seed == 0
    assert args.max_backward_retries == 25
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


def test_blocked_backward_retries_without_recording_noop(
    tmp_path: Path,
) -> None:
    engine = FakeHM3DEngine(noop_backward_first=1)
    summary, _, out = _record(
        tmp_path, engine=engine, seed=0, steps=60, max_backward_retries=1
    )
    assert summary["frames"] == 60
    assert summary["backward_retries"] == 1
    assert summary["max_backward_retries"] == 1
    assert len(summary["backward_moves"]) == summary["histogram"]["MOVE_BACKWARD"]
    assert all(move == pytest.approx(0.25, abs=1e-6)
               for move in summary["backward_moves"])
    payload = json.loads(
        (out / "ep_1001" / "actions.json").read_text(encoding="utf-8")
    )
    assert [entry["frame"] for entry in payload["actions"]] == list(range(60))
    assert payload["actions"][0] == {"frame": 0, "action": "RESET"}
    assert len(engine.step_actions) == 60
    assert len(payload["actions"]) == 60

    blocked = FakeHM3DEngine(noop_backward=True)
    with pytest.raises(RuntimeError, match="after 3 attempt"):
        _record(
            tmp_path / "exhausted",
            engine=blocked,
            seed=0,
            steps=5,
            supported_actions=["MOVE_BACKWARD"],
            max_backward_retries=2,
        )
    assert blocked.closed is True


def test_depth_dir_helper_only_accepts_hm3d_episode_ids(tmp_path: Path) -> None:
    assert depth_dir_for(tmp_path / "hm3d", "ep_1022") == (
        tmp_path / "hm3d" / "ep_1022" / "depth"
    )
    with pytest.raises(ValueError, match="ep_1001"):
        depth_dir_for(tmp_path / "hm3d", "ep_0001")


def test_save_depth_writes_only_under_depth_dir(tmp_path: Path) -> None:
    summary, _, out = _record(
        tmp_path, seed=0, steps=10, save_depth=True
    )
    episode_dir = out / "ep_1001"
    depth_dir = depth_dir_for(out, "ep_1001")
    assert depth_dir == episode_dir / "depth"
    depth_names = sorted(
        path.name for path in depth_dir.glob("*.npy")
    )
    assert depth_names == [f"{step:06d}.npy" for step in range(10)]
    saved = sorted(out.rglob("*.npy"))
    assert [path.relative_to(out).as_posix() for path in saved] == [
        f"ep_1001/depth/{step:06d}.npy" for step in range(10)
    ]
    assert all(path.read_bytes() != b"" for path in saved)
    for step, path in enumerate(saved):
        depth = np.load(path)
        expected_m = 1.5 + step * 0.1
        assert depth.shape == (8, 12)
        assert depth.dtype == np.float32
        assert np.isfinite(depth).all()
        assert float(depth.min()) == pytest.approx(expected_m)
        assert float(depth.max()) == pytest.approx(expected_m)
        assert float(depth.max()) > 0.0
    assert summary["depth_saved"] is True
    assert not list((episode_dir / "frames").glob("*.npy"))
    assert not (episode_dir / "latents").exists()


def test_depth_export_never_writes_under_latents(tmp_path: Path) -> None:
    raw_root = tmp_path / "dataset" / "raw" / "hm3d"
    latents = tmp_path / "dataset" / "processed" / "latents"
    latents.mkdir(parents=True)
    existing = latents / "ep_1001.npz"
    existing.write_bytes(b"existing-latent")

    _, _, out = _record(
        tmp_path,
        seed=0,
        steps=5,
        save_depth=True,
        out_dir=raw_root,
    )
    assert out == raw_root
    assert [path.name for path in latents.iterdir()] == ["ep_1001.npz"]
    assert existing.read_bytes() == b"existing-latent"
    saved = sorted(raw_root.rglob("*.npy"))
    assert [path.relative_to(raw_root).as_posix() for path in saved] == [
        f"ep_1001/depth/{step:06d}.npy" for step in range(5)
    ]
    assert all(
        path.parent == raw_root / "ep_1001" / "depth" for path in saved
    )


def test_save_depth_fails_clearly_when_depth_missing(tmp_path: Path) -> None:
    engine = FakeHM3DEngine(with_depth=False)
    with pytest.raises(ValueError, match=r"ep_1001: obs\['depth'\] is missing"):
        _record(tmp_path, engine=engine, seed=0, steps=5, save_depth=True)
    assert engine.closed is True
    assert not (tmp_path / "hm3d" / "ep_1001").exists()
    assert not list(tmp_path.rglob("*.npy"))


def test_save_depth_fails_without_writing_zeros_when_depth_later_missing(
    tmp_path: Path,
) -> None:
    engine = FakeHM3DEngine(drop_depth_after=2)
    with pytest.raises(ValueError, match=r"ep_1001: obs\['depth'\] is missing"):
        _record(tmp_path, engine=engine, seed=0, steps=6, save_depth=True)
    assert engine.closed is True
    depth_dir = tmp_path / "hm3d" / "ep_1001" / "depth"
    assert sorted(path.name for path in depth_dir.glob("*.npy")) == [
        "000000.npy",
        "000001.npy",
        "000002.npy",
    ]
    for path in depth_dir.glob("*.npy"):
        depth = np.load(path)
        assert np.isfinite(depth).all()
        assert float(depth.max()) > 0.0
    assert not (tmp_path / "hm3d" / "ep_1001" / "actions.json").exists()


def test_save_depth_rejects_all_zero_depth_without_writing(
    tmp_path: Path,
) -> None:
    engine = FakeHM3DEngine(zero_depth=True)
    with pytest.raises(ValueError, match="no positive values"):
        _record(tmp_path, engine=engine, seed=0, steps=5, save_depth=True)
    assert engine.closed is True
    assert not (tmp_path / "hm3d" / "ep_1001").exists()
    assert not list(tmp_path.rglob("*.npy"))


def test_normalise_rgb_resizes_to_contract_frame_size() -> None:
    source = np.zeros((4, 6, 3), dtype=np.uint8)
    normalised = normalise_rgb(source, 12, 8)
    assert normalised.shape == (8, 12, 3)
    assert normalised.dtype == np.uint8


def test_train_val_config_is_disjoint_and_covers_all_scenes() -> None:
    config = load_config()
    train_val = validate_train_val_config(config)
    assert len(train_val["train_scenes"]) == 7
    assert len(train_val["val_scenes"]) == 3
    assert set(train_val["train_scenes"]).isdisjoint(train_val["val_scenes"])
    assert set(train_val["train_scenes"]) | set(train_val["val_scenes"]) == set(
        config["scenes"]
    )
    assert train_val["episodes_per_scene"] == 3


def test_split_schedule_is_stable_and_split_scoped() -> None:
    config = load_config()
    all_plan = build_split_schedule(config, split="all")
    assert len(all_plan) == 30
    assert [plan["episode_id"] for plan in all_plan] == [
        f"ep_{index:04d}" for index in range(1001, 1031)
    ]
    assert len({plan["episode_id"] for plan in all_plan}) == 30
    assert [plan["seed"] for plan in all_plan] == list(range(30))
    per_scene: dict[str, int] = {}
    for plan in all_plan:
        per_scene[plan["scene"]] = per_scene.get(plan["scene"], 0) + 1
    assert set(per_scene.values()) == {3}

    train_plan = build_split_schedule(config, split="train")
    val_plan = build_split_schedule(config, split="val")
    assert [plan["episode_id"] for plan in train_plan] == [
        f"ep_{index:04d}" for index in range(1001, 1022)
    ]
    assert [plan["episode_id"] for plan in val_plan] == [
        f"ep_{index:04d}" for index in range(1022, 1031)
    ]
    assert all(plan["split"] == "train" for plan in train_plan)
    assert all(plan["split"] == "val" for plan in val_plan)
    assert {plan["scene"] for plan in train_plan} == set(
        config["train_val"]["train_scenes"]
    )
    assert {plan["scene"] for plan in val_plan} == set(
        config["train_val"]["val_scenes"]
    )
    assert all_plan == build_split_schedule(config, split="all")

    parser = build_parser(config)
    args = parser.parse_args(["--split", "all"])
    assert args.split == "all"
    assert args.episodes_per_scene is None


def test_record_schedule_records_each_planned_episode(tmp_path: Path) -> None:
    config = load_config()
    schedule = build_split_schedule(config, split="train")[:2]
    engines: list[FakeHM3DEngine] = []

    def engine_factory_for(_plan: dict):
        def factory() -> FakeHM3DEngine:
            engine = FakeHM3DEngine()
            engines.append(engine)
            return engine

        return factory

    summaries = record_schedule(
        schedule=schedule,
        steps=5,
        fps=int(config["fps"]),
        out=tmp_path / "hm3d",
        width=12,
        height=8,
        supported_actions=validate_recording_config(config),
        engine_factory_for=engine_factory_for,
    )
    assert [summary["episode_id"] for summary in summaries] == [
        "ep_1001",
        "ep_1002",
    ]
    assert all(summary["split"] == "train" for summary in summaries)
    assert all(summary["frames"] == 5 for summary in summaries)
    assert len(engines) == 2
    assert all(engine.closed for engine in engines)
    assert sorted(path.name for path in (tmp_path / "hm3d").iterdir()) == [
        "ep_1001",
        "ep_1002",
    ]
