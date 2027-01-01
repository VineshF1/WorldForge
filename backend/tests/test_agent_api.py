"""Day 22 tests: headless Gymnasium-compatible WorldForgeEnv."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
from PIL import Image

from backend.app.agent_api import OBSERVED_ONLY_LABEL, WorldForgeEnv
from backend.app.config import get_settings
from backend.app.hole_mask import (
    HOLE_LATENT_SIZE,
    hole_bbox,
    latent_hole_mask,
    pixel_hole_mask,
)
from backend.app.refinement import ACTION_INDICES, HoleRefiner
from backend.app.scene_geometry import CameraPose

SCENE_ID = "a" * 32
WIDTH = HEIGHT = 64


@pytest.fixture(autouse=True)
def _clean_settings(monkeypatch):
    for name in (
        "WORLDFORGE_UPLOADS_DIR",
        "WORLDFORGE_DIT_CHECKPOINT",
        "WORLDFORGE_NUM_INFERENCE_STEPS",
        "WORLDFORGE_HISTORY_NOISE_STD",
        "WORLDFORGE_REFINEMENT_SAMPLER",
    ):
        monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _write_scene(
    root: Path,
    scene_id: str = SCENE_ID,
    *,
    grid: tuple[int, int] = (12, 12),
    extent: float = 1.05,
    depth: float = -2.0,
) -> Path:
    """Write a small synthetic layered_mesh scene (no user photos)."""
    scene_dir = root / scene_id / "scene"
    scene_dir.mkdir(parents=True)
    grid_w, grid_h = grid
    xs = np.linspace(-extent, extent, grid_w, dtype=np.float32)
    ys = np.linspace(-extent, extent, grid_h, dtype=np.float32)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    zz = np.full_like(xx, depth, dtype=np.float32) + 0.15 * xx
    positions = np.stack((xx, yy, zz), axis=-1).reshape(-1, 3).astype(np.float32)
    count = positions.shape[0]
    normals = np.tile(
        np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (count, 1)
    )
    uvs = np.stack(
        (
            (xx + extent) / (2.0 * extent),
            (yy + extent) / (2.0 * extent),
        ),
        axis=-1,
    ).reshape(-1, 2).astype(np.float32)
    (scene_dir / "mesh.bin").write_bytes(
        positions.tobytes() + normals.tobytes() + uvs.tobytes()
    )

    texels = np.zeros((16, 16, 3), dtype=np.uint8)
    for row in range(16):
        for col in range(16):
            texels[row, col] = (
                40 + col * 10,
                60 + row * 8,
                120 + (col + row) * 4,
            )
    Image.fromarray(texels, mode="RGB").save(scene_dir / "texture.png")
    descriptor = {
        "scene_id": scene_id,
        "representation": "layered_mesh",
        "ready": True,
        "mesh": {"vertices": count},
        "camera": {
            "vertical_fov_degrees": 60.0,
            "grid": [grid_w, grid_h],
        },
    }
    (scene_dir / "scene.json").write_text(
        json.dumps(descriptor), encoding="utf-8"
    )
    return root


@pytest.fixture()
def scene_root(tmp_path):
    return _write_scene(tmp_path)


class _CountingRefiner(HoleRefiner):
    """Missing-checkpoint refiner that records every refine call."""

    def __init__(self, checkpoint_path: Path) -> None:
        super().__init__(checkpoint_path=checkpoint_path)
        self.calls: list[str] = []

    def refine(self, rendered_rgb, action, *, pixel_mask=None):
        self.calls.append(action)
        return super().refine(rendered_rgb, action, pixel_mask=pixel_mask)


class _ExplodingRefiner:
    def refine(self, *args, **kwargs):
        raise AssertionError("observed-only mode must not call the refiner")


def _stable_info(info: dict) -> dict:
    return {
        key: value
        for key, value in info.items()
        if key not in {"elapsed_ms", "refine_ms"}
    }


def test_reset_returns_tuple_shape_and_metadata(scene_root, tmp_path):
    env = WorldForgeEnv(
        SCENE_ID,
        uploads_dir=scene_root,
        width=WIDTH,
        height=HEIGHT,
        refine=True,
        checkpoint_path=tmp_path / "missing.pt",
        seed=7,
    )
    assert isinstance(env, gym.Env)
    assert env.action_space.n == 8
    assert env.observation_space.shape == (HEIGHT, WIDTH, 3)
    assert env.observation_space.dtype == np.uint8
    assert env.metadata["render_modes"] == ["rgb_array"]

    result = env.reset(seed=11)
    assert isinstance(result, tuple) and len(result) == 2
    obs, info = result
    assert obs.shape == (HEIGHT, WIDTH, 3)
    assert obs.dtype == np.uint8
    assert env.observation_space.contains(obs)
    assert info["scene_id"] == SCENE_ID
    assert info["action"] == "RESET"
    assert info["action_index"] == ACTION_INDICES["RESET"] == 7
    assert info["frame_index"] == 0
    assert info["step"] == 0
    assert info["pose"] == {"x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0}
    assert info["label"] is None
    assert info["imagined_picks"] == 0
    assert info["seed"] == 11
    assert info["refine"] is True
    assert info["max_steps"] == 60
    assert info["num_inference_steps"] == env.refiner.num_inference_steps
    assert info["sampler"] in {"ddim", "consistency"}
    assert isinstance(info["elapsed_ms"], float)
    assert "refine_ms" in info

    generated = info["generated"]
    assert set(generated) >= {
        "label",
        "filled",
        "reason",
        "pixel_fraction",
        "latent_fraction",
        "bbox",
        "latent_cells",
        "detail",
    }
    assert generated["filled"] is False
    assert generated["reason"] in {"mask_empty", "model_unavailable"}
    assert isinstance(generated["label"], str) and generated["label"]

    pixel_mask = pixel_hole_mask(obs)
    latent_mask = latent_hole_mask(pixel_mask)
    assert pixel_mask.shape == (HEIGHT, WIDTH)
    assert latent_mask.shape == (HOLE_LATENT_SIZE, HOLE_LATENT_SIZE)
    assert generated["pixel_fraction"] == pytest.approx(float(pixel_mask.mean()))
    assert generated["latent_fraction"] == pytest.approx(
        float(latent_mask.mean())
    )
    assert generated["bbox"] == hole_bbox(pixel_mask)
    assert generated["latent_cells"] == int(latent_mask.sum())


def test_canonical_action_indices_apply_frozen_camera_steps(scene_root):
    env = WorldForgeEnv(
        SCENE_ID,
        uploads_dir=scene_root,
        width=WIDTH,
        height=HEIGHT,
        refine=False,
    )
    env.reset(seed=0)
    expected_pose = CameraPose()
    scripted = [
        (np.int64(1), "MOVE_FORWARD"),
        (3, "TURN_LEFT"),
        (1, "MOVE_FORWARD"),
        (4, "TURN_RIGHT"),
        (2, "MOVE_BACKWARD"),
        (0, "NONE"),
    ]
    for index, name in scripted:
        _, reward, terminated, truncated, info = env.step(index)
        expected_pose.apply(name)
        assert reward == 0.0
        assert terminated is False
        assert truncated is False
        assert info["action"] == name
        assert info["action_index"] == ACTION_INDICES[name] == int(index)
        assert info["pose"] == pytest.approx(
            {
                "x": expected_pose.x,
                "y": expected_pose.y,
                "z": expected_pose.z,
                "yaw": expected_pose.yaw_degrees,
            }
        )
        assert env.camera_pose.position == pytest.approx(expected_pose.position)
        assert env.camera_pose.yaw_degrees == pytest.approx(
            expected_pose.yaw_degrees
        )


def test_stop_terminates_with_zero_reward(scene_root):
    env = WorldForgeEnv(
        SCENE_ID,
        uploads_dir=scene_root,
        width=WIDTH,
        height=HEIGHT,
        refine=False,
    )
    env.reset()
    pose_before = env.camera_pose.position, env.camera_pose.yaw_degrees
    obs, reward, terminated, truncated, info = env.step(ACTION_INDICES["STOP"])
    assert reward == 0.0
    assert terminated is True
    assert truncated is False
    assert info["action"] == "STOP"
    assert info["action_index"] == 6
    assert (env.camera_pose.position, env.camera_pose.yaw_degrees) == pose_before
    assert obs.shape == (HEIGHT, WIDTH, 3)
    assert obs.dtype == np.uint8


def test_max_steps_truncates(scene_root):
    env = WorldForgeEnv(
        SCENE_ID,
        uploads_dir=scene_root,
        width=WIDTH,
        height=HEIGHT,
        refine=False,
        max_steps=3,
    )
    env.reset()
    for step_number in range(1, 4):
        _, reward, terminated, truncated, info = env.step(ACTION_INDICES["NONE"])
        assert reward == 0.0
        assert terminated is False
        assert info["step"] == step_number
        assert info["frame_index"] == step_number
        assert truncated is (step_number == 3)


def test_reset_action_restores_pose_and_clears_refinement_cache(
    scene_root, tmp_path
):
    refiner = _CountingRefiner(tmp_path / "missing.pt")
    env = WorldForgeEnv(
        SCENE_ID,
        uploads_dir=scene_root,
        width=WIDTH,
        height=HEIGHT,
        refine=True,
        refiner=refiner,
        max_steps=20,
    )
    env.reset()
    assert env.camera_pose.position == (0.0, 0.0, 0.0)
    assert refiner.calls == ["RESET"]

    env.step(ACTION_INDICES["TURN_LEFT"])
    env.step(ACTION_INDICES["MOVE_FORWARD"])
    assert env.camera_pose.yaw_degrees == pytest.approx(30.0)
    assert env.camera_pose.position != (0.0, 0.0, 0.0)
    assert refiner.calls == ["RESET", "TURN_LEFT", "MOVE_FORWARD"]

    _, _, _, _, info = env.step(ACTION_INDICES["RESET"])
    assert info["action"] == "RESET"
    assert env.camera_pose.position == (0.0, 0.0, 0.0)
    assert env.camera_pose.yaw_degrees == 0.0
    assert refiner.calls == ["RESET", "TURN_LEFT", "MOVE_FORWARD", "RESET"]

    # Cache proof: this pose/action pair was refined before the RESET. It must
    # run again now that RESET cleared refinement state.
    env.step(ACTION_INDICES["TURN_LEFT"])
    assert refiner.calls == [
        "RESET",
        "TURN_LEFT",
        "MOVE_FORWARD",
        "RESET",
        "TURN_LEFT",
    ]


def test_render_does_not_advance_state_or_refine(scene_root, tmp_path):
    refiner = _CountingRefiner(tmp_path / "missing.pt")
    env = WorldForgeEnv(
        SCENE_ID,
        uploads_dir=scene_root,
        width=WIDTH,
        height=HEIGHT,
        refine=True,
        refiner=refiner,
    )
    env.reset()
    obs, _, _, _, _ = env.step(ACTION_INDICES["TURN_LEFT"])
    before = (
        env.frame_index,
        env.steps,
        env.camera_pose.position,
        env.camera_pose.yaw_degrees,
        list(refiner.calls),
        len(env._refinement_cache),
    )

    rendered = env.render()
    after = (
        env.frame_index,
        env.steps,
        env.camera_pose.position,
        env.camera_pose.yaw_degrees,
        list(refiner.calls),
        len(env._refinement_cache),
    )

    assert np.array_equal(rendered, obs)
    assert rendered.dtype == np.uint8
    assert rendered.shape == (HEIGHT, WIDTH, 3)
    assert before == after


def test_fixed_seed_scripted_rollout_is_deterministic(scene_root, tmp_path):
    scripted = [1, 3, 1, 5, 0, 7, 4, 2, 6]

    def rollout():
        env = WorldForgeEnv(
            SCENE_ID,
            uploads_dir=scene_root,
            width=WIDTH,
            height=HEIGHT,
            refine=True,
            checkpoint_path=tmp_path / "missing.pt",
            seed=123,
            max_steps=60,
        )
        obs, info = env.reset(seed=123)
        frames = [obs.tobytes()]
        infos = [_stable_info(info)]
        flags = []
        for action in scripted:
            obs, reward, terminated, truncated, info = env.step(action)
            assert reward == 0.0
            frames.append(obs.tobytes())
            infos.append(_stable_info(info))
            flags.append((terminated, truncated))
        env.close()
        return frames, infos, flags

    first = rollout()
    second = rollout()
    assert first == second
    assert first[2][-1] == (True, False)
    assert all(len(frame) == HEIGHT * WIDTH * 3 for frame in first[0])


def test_seed_parameter_reaches_refiner(scene_root, tmp_path):
    env = WorldForgeEnv(
        SCENE_ID,
        uploads_dir=scene_root,
        width=WIDTH,
        height=HEIGHT,
        refine=True,
        checkpoint_path=tmp_path / "missing.pt",
        seed=99,
    )
    assert env.refiner.seed == 99
    env.reset(seed=7)
    assert env.refiner.seed == 7
    env.reset()
    assert env.refiner.seed == 7
    assert env._last_info["seed"] == 7


def test_pick_object_is_imagined_label_only(scene_root):
    env = WorldForgeEnv(
        SCENE_ID,
        uploads_dir=scene_root,
        width=WIDTH,
        height=HEIGHT,
        refine=False,
    )
    obs, _ = env.reset()
    pose_before = env.camera_pose.position, env.camera_pose.yaw_degrees
    obs_after, reward, terminated, truncated, info = env.step(
        ACTION_INDICES["PICK_OBJECT"]
    )
    assert reward == 0.0
    assert terminated is False
    assert truncated is False
    assert info["action"] == "PICK_OBJECT"
    assert info["action_index"] == 5
    assert info["label"] is not None
    assert "imagined" in info["label"]
    assert "no object state persisted" in info["label"]
    assert info["imagined_picks"] == 1
    assert env.imagined_picks == 1
    assert env.last_label == info["label"]
    assert (env.camera_pose.position, env.camera_pose.yaw_degrees) == pose_before
    assert np.array_equal(obs_after, obs)

    _, _, _, _, second = env.step(ACTION_INDICES["PICK_OBJECT"])
    assert second["imagined_picks"] == 2


def test_observed_only_mode_emits_no_generated_pixels(scene_root):
    env = WorldForgeEnv(
        SCENE_ID,
        uploads_dir=scene_root,
        width=WIDTH,
        height=HEIGHT,
        refine=False,
        refiner=_ExplodingRefiner(),
    )
    assert env.refiner is None
    env.reset()

    expected_pose = CameraPose()
    expected_pose.apply("TURN_LEFT")
    expected = env.geometry.render(expected_pose, WIDTH, HEIGHT)
    obs, reward, terminated, truncated, info = env.step(
        ACTION_INDICES["TURN_LEFT"]
    )
    assert reward == 0.0
    assert terminated is False
    assert truncated is False
    assert np.array_equal(obs, expected)

    pixel_mask = pixel_hole_mask(expected)
    latent_mask = latent_hole_mask(pixel_mask)
    assert pixel_mask.any(), "fixture turn should expose unobserved geometry"
    assert latent_mask.any()

    generated = info["generated"]
    assert generated["label"] == OBSERVED_ONLY_LABEL
    assert "no generated pixels" in generated["label"]
    assert generated["filled"] is False
    assert generated["reason"] == "observed_only"
    assert generated["detail"] is None
    assert generated["pixel_fraction"] == pytest.approx(
        float(pixel_mask.mean())
    )
    assert generated["latent_fraction"] == pytest.approx(
        float(latent_mask.mean())
    )
    assert generated["bbox"] == hole_bbox(pixel_mask)
    assert generated["latent_cells"] == int(latent_mask.sum())
    assert info["refine"] is False
    assert info["num_inference_steps"] is None
    assert info["refine_ms"] is None
    assert info["sampler"] is None


def test_missing_model_returns_labelled_unfilled_fallback(scene_root, tmp_path):
    env = WorldForgeEnv(
        SCENE_ID,
        uploads_dir=scene_root,
        width=WIDTH,
        height=HEIGHT,
        refine=True,
        checkpoint_path=tmp_path / "missing.pt",
    )
    env.reset()
    pose = CameraPose()
    pose.apply("TURN_LEFT")
    raw = env.geometry.render(pose, WIDTH, HEIGHT)
    assert pixel_hole_mask(raw).any()

    obs, reward, _terminated, _truncated, info = env.step(
        ACTION_INDICES["TURN_LEFT"]
    )
    assert reward == 0.0
    assert np.array_equal(obs, raw)
    generated = info["generated"]
    assert generated["filled"] is False
    assert generated["reason"] == "model_unavailable"
    assert "not filled" in generated["label"]
    assert "checkpoint not found" in generated["detail"]
    assert info["refine_ms"] is None
    assert info["seed"] == 42


@pytest.mark.parametrize(
    "bad_action",
    [-1, 8, 99, 1.0, "MOVE_FORWARD", True, np.bool_(True), None],
)
def test_invalid_action_raises_without_state_change(scene_root, bad_action):
    env = WorldForgeEnv(
        SCENE_ID,
        uploads_dir=scene_root,
        width=WIDTH,
        height=HEIGHT,
        refine=False,
    )
    env.reset()
    obs_before = env.render()
    before = (
        env.camera_pose.position,
        env.camera_pose.yaw_degrees,
        env.frame_index,
        env.steps,
        env.imagined_picks,
    )
    with pytest.raises((TypeError, ValueError), match="invalid action"):
        env.step(bad_action)
    after = (
        env.camera_pose.position,
        env.camera_pose.yaw_degrees,
        env.frame_index,
        env.steps,
        env.imagined_picks,
    )
    assert before == after
    assert np.array_equal(env.render(), obs_before)


def test_gymnasium_check_env_passes_with_fixture(scene_root):
    from gymnasium.envs.registration import EnvSpec
    from gymnasium.utils.env_checker import check_env

    def make_env(**kwargs):
        render_mode = kwargs.pop("render_mode", "rgb_array")
        return WorldForgeEnv(
            SCENE_ID,
            uploads_dir=scene_root,
            width=WIDTH,
            height=HEIGHT,
            refine=False,
            max_steps=5,
            render_mode=render_mode,
        )

    env = make_env()
    env.spec = EnvSpec(id="WorldForgeEnvPytest-v0", entry_point=make_env)
    try:
        check_env(env, skip_render_check=False)
    finally:
        env.close()


def test_check_agent_api_script_observed_only_is_deterministic(capsys):
    from scripts import check_agent_api

    code = check_agent_api.main(
        [
            "--mode",
            "observed-only",
            "--width",
            "64",
            "--height",
            "64",
            "--repeat",
            "2",
            "--seed",
            "7",
        ]
    )
    output = capsys.readouterr().out
    assert code == 0
    assert "RESULT: OK" in output
    assert "mode=observed-only" in output
    assert "determinism: runs=2" in output
    assert "identical_frame_bytes=True" in output
    assert "identical_frame_hashes=True" in output
    assert "identical_stable_info=True" in output


def test_headless_import_blocks_fastapi_and_webrtc(scene_root):
    code = """
import sys

class _BlockServerAndWebRTC:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'fastapi', 'aiortc', 'av', 'uvicorn'}:
            raise ImportError('blocked in headless test: ' + fullname)
        return None

sys.meta_path.insert(0, _BlockServerAndWebRTC())
import backend.app.agent_api as agent_api
import scripts.check_agent_api as check_agent_api
assert agent_api.WorldForgeEnv is not None
assert check_agent_api.main is not None
for name in ('fastapi', 'aiortc', 'av', 'uvicorn'):
    assert name not in sys.modules, name
print('headless-import-ok')
"""
    repo_root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "headless-import-ok" in result.stdout
