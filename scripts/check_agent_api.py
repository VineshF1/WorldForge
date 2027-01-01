"""Deterministic headless scripted rollout checker for WorldForgeEnv.

Runs directly against ``backend.app.agent_api.WorldForgeEnv`` with no server,
browser, FastAPI, aiortc, or av dependency. By default it writes a small
synthetic layered_mesh fixture to a temporary directory, runs the scripted
rollout (and a ``max_steps=3`` truncation probe), compares repeated runs for
determinism, and cleans everything up. No frames or logs are saved.

    python -m scripts.check_agent_api
    python -m scripts.check_agent_api --mode both --device cpu

Pairing/refinement settings come from the normal Settings environment variables
(``WORLDFORGE_DIT_CHECKPOINT``, ``WORLDFORGE_NUM_INFERENCE_STEPS``,
``WORLDFORGE_HISTORY_NOISE_STD``, ``WORLDFORGE_REFINEMENT_SAMPLER``).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
import tempfile
import time
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium.envs.registration import EnvSpec
from gymnasium.utils.env_checker import check_env
from PIL import Image

from backend.app.agent_api import OBSERVED_ONLY_LABEL, WorldForgeEnv
from backend.app.config import get_settings
from backend.app.refinement import (
    ACTION_INDICES,
    MODEL_UNAVAILABLE_LABEL,
    NO_HOLE_LABEL,
    REFINEMENT_FAILED_LABEL,
)

FIXTURE_SCENE_ID = "rollout_synthetic"
FIXTURE_GRID = 52
CHECK_ENV_SIZE = 64
TIMING_KEYS = frozenset({"elapsed_ms", "refine_ms"})
ACTION_NAMES = {index: name for name, index in ACTION_INDICES.items()}
# Covers MOVE_FORWARD, TURN_LEFT, PICK_OBJECT, NONE, RESET, TURN_RIGHT,
# MOVE_BACKWARD, and STOP.
ACTION_SEQUENCE = (1, 3, 1, 5, 0, 7, 4, 2, 6)
REQUIRED_INFO_KEYS = {
    "action",
    "action_index",
    "frame_index",
    "step",
    "pose",
    "label",
    "imagined_picks",
    "generated",
    "num_inference_steps",
    "refine_ms",
    "elapsed_ms",
    "sampler",
    "seed",
    "refine",
}
REQUIRED_GENERATED_KEYS = {
    "label",
    "filled",
    "reason",
    "pixel_fraction",
    "latent_fraction",
    "detail",
}
ZERO_POSE = {"x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0}


@dataclass(frozen=True)
class SceneRef:
    uploads_dir: Path
    scene_id: str
    display: str
    synthetic: bool


class CheckFailed(RuntimeError):
    """A scripted rollout assertion failed."""


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise CheckFailed(message)


def _display_path(path: Path | str | None) -> str:
    if path is None:
        return "None"
    candidate = Path(path)
    if not candidate.is_absolute():
        return candidate.as_posix()
    try:
        return candidate.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return f"<external>/{candidate.name}"


def _sanitize(text: str) -> str:
    for prefix, replacement in (
        (str(Path.cwd().resolve()), "<repo>"),
        (str(Path.cwd()), "<repo>"),
        (str(Path.home()), "<home>"),
    ):
        if prefix:
            text = text.replace(prefix, replacement)
    return text


def _sha256_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _stable_info(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _stable_info(item)
            for key, item in sorted(value.items())
            if key not in TIMING_KEYS
        }
    if isinstance(value, list):
        return [_stable_info(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_stable_info(item) for item in value)
    return value


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "missing"


def _write_synthetic_scene(
    root: Path,
    scene_id: str = FIXTURE_SCENE_ID,
    *,
    grid: int = FIXTURE_GRID,
    extent: float = 1.8,
    depth: float = -2.0,
) -> Path:
    """Write a team-owned synthetic layered_mesh scene (no user photos)."""
    scene_dir = root / scene_id / "scene"
    scene_dir.mkdir(parents=True)
    lin = np.linspace(-extent, extent, grid, dtype=np.float32)
    yy, xx = np.meshgrid(lin, lin, indexing="ij")
    positions = np.stack(
        (xx, yy, np.full_like(xx, depth, dtype=np.float32)), axis=-1
    ).reshape(-1, 3).astype("<f4")
    count = positions.shape[0]
    normals = np.tile(
        np.array([[0.0, 0.0, 1.0]], dtype="<f4"), (count, 1)
    )
    uvs = np.stack(
        (
            (xx + extent) / (2.0 * extent),
            (yy + extent) / (2.0 * extent),
        ),
        axis=-1,
    ).reshape(-1, 2).astype("<f4")
    (scene_dir / "mesh.bin").write_bytes(
        positions.tobytes() + normals.tobytes() + uvs.tobytes()
    )

    texels = np.zeros((32, 32, 3), dtype=np.uint8)
    for row in range(32):
        for col in range(32):
            texels[row, col] = (
                40 + col * 6,
                60 + row * 5,
                120 + (col + row) * 2,
            )
    Image.fromarray(texels, mode="RGB").save(scene_dir / "texture.png")
    descriptor = {
        "scene_id": scene_id,
        "representation": "layered_mesh",
        "ready": True,
        "mesh": {"vertices": count},
        "camera": {
            "vertical_fov_degrees": 60.0,
            "grid": [grid, grid],
        },
    }
    (scene_dir / "scene.json").write_text(
        json.dumps(descriptor), encoding="utf-8"
    )
    return root


@contextmanager
def _synthetic_fixture() -> Iterator[Path]:
    with tempfile.TemporaryDirectory(prefix="worldforge-agent-api-") as tmp:
        root = Path(tmp)
        _write_synthetic_scene(root)
        yield root


def _custom_scene_from_args(args: argparse.Namespace) -> SceneRef | None:
    if args.scene_dir is not None:
        if args.uploads_dir is not None or args.scene_id is not None:
            raise CheckFailed(
                "--scene-dir cannot be combined with --uploads-dir/--scene-id"
            )
        scene_dir = Path(args.scene_dir)
        if (scene_dir / "scene.json").is_file():
            if scene_dir.name == "scene":
                uploads_dir = scene_dir.parent.parent
                scene_id = scene_dir.parent.name
            else:
                uploads_dir = scene_dir.parent
                scene_id = scene_dir.name
        elif (scene_dir / "scene" / "scene.json").is_file():
            uploads_dir = scene_dir.parent
            scene_id = scene_dir.name
        else:
            raise CheckFailed(
                "--scene-dir must contain scene.json or scene/scene.json"
            )
        return SceneRef(
            uploads_dir=uploads_dir,
            scene_id=scene_id,
            display=_display_path(scene_dir),
            synthetic=False,
        )
    if args.uploads_dir is not None or args.scene_id is not None:
        if args.uploads_dir is None or args.scene_id is None:
            raise CheckFailed(
                "--uploads-dir and --scene-id must be provided together"
            )
        uploads_dir = Path(args.uploads_dir)
        scene_id = str(args.scene_id)
        return SceneRef(
            uploads_dir=uploads_dir,
            scene_id=scene_id,
            display=_display_path(uploads_dir / scene_id),
            synthetic=False,
        )
    return None


@contextmanager
def _scene_context(args: argparse.Namespace) -> Iterator[SceneRef]:
    custom = _custom_scene_from_args(args)
    if custom is not None:
        yield custom
        return
    with _synthetic_fixture() as root:
        yield SceneRef(
            uploads_dir=root,
            scene_id=FIXTURE_SCENE_ID,
            display="synthetic layered_mesh fixture (temporary, cleaned up)",
            synthetic=True,
        )


def _checkpoint_identity(checkpoint: Path | None) -> str:
    if checkpoint is None:
        return "checkpoint=None checkpoint_exists=False bytes=0 sha256=None"
    exists = checkpoint.is_file()
    if not exists:
        return (
            f"checkpoint={_display_path(checkpoint)} "
            "checkpoint_exists=False bytes=0 sha256=None"
        )
    digest = hashlib.sha256()
    with checkpoint.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return (
        f"checkpoint={_display_path(checkpoint)} checkpoint_exists=True "
        f"bytes={checkpoint.stat().st_size} sha256={digest.hexdigest()}"
    )


def _make_env(
    args: argparse.Namespace,
    scene: SceneRef,
    *,
    refine: bool,
    max_steps: int,
) -> WorldForgeEnv:
    return WorldForgeEnv(
        scene.scene_id,
        uploads_dir=scene.uploads_dir,
        width=args.width,
        height=args.height,
        refine=refine,
        max_steps=max_steps,
        seed=args.seed,
        device=args.device,
    )


def _format_record(
    info: dict[str, Any],
    obs: np.ndarray,
    *,
    reward: float | None = None,
    terminated: bool | None = None,
    truncated: bool | None = None,
) -> str:
    generated = info["generated"]
    pose = json.dumps(info["pose"], sort_keys=True)
    if reward is None:
        flags = "reward=n/a terminated=n/a truncated=n/a"
    else:
        flags = f"reward={reward} terminated={terminated} truncated={truncated}"
    return (
        f"  frame={info['frame_index']} action={info['action']} "
        f"action_index={info['action_index']} step={info['step']} pose={pose} "
        f"{flags} label={info.get('label')!r} "
        f"generated_label={generated.get('label')!r} "
        f"filled={generated.get('filled')} reason={generated.get('reason')} "
        f"pixel_fraction={generated.get('pixel_fraction'):.6f} "
        f"latent_fraction={generated.get('latent_fraction'):.6f} "
        f"bbox={generated.get('bbox')} "
        f"num_inference_steps={info.get('num_inference_steps')} "
        f"sampler={info.get('sampler')} seed={info.get('seed')} "
        f"refine={info.get('refine')} refine_ms={info.get('refine_ms')} "
        f"elapsed_ms={info.get('elapsed_ms')} "
        f"imagined_picks={info.get('imagined_picks')} "
        f"obs_shape={obs.shape} obs_dtype={obs.dtype} "
        f"frame_sha256={_sha256_array(obs)}"
    )


def _validate_observation(
    obs: np.ndarray, info: dict[str, Any], env: WorldForgeEnv
) -> None:
    _check(
        isinstance(obs, np.ndarray) and obs.shape == (env.height, env.width, 3),
        f"unexpected observation shape {getattr(obs, 'shape', None)}",
    )
    _check(obs.dtype == np.uint8, f"unexpected observation dtype {obs.dtype}")
    _check(env.observation_space.contains(obs), "observation outside space")
    missing_info = REQUIRED_INFO_KEYS - set(info)
    _check(not missing_info, f"info missing keys: {sorted(missing_info)}")
    missing_generated = REQUIRED_GENERATED_KEYS - set(info["generated"])
    _check(
        not missing_generated,
        f"generated metadata missing keys: {sorted(missing_generated)}",
    )
    generated = info["generated"]
    _check(
        isinstance(generated["label"], str) and bool(generated["label"]),
        "generated label must be a non-empty string",
    )
    _check(isinstance(generated["filled"], bool), "filled must be bool")
    _check(
        isinstance(generated["reason"], str) and bool(generated["reason"]),
        "generated reason must be a non-empty string",
    )


def _validate_refined_generated(generated: dict[str, Any]) -> None:
    reason = generated["reason"]
    label = generated["label"]
    if reason == "refined":
        _check(generated["filled"] is True, "refined frame must be filled")
        _check("generated" in label.lower(), "refined label must be honest")
    elif reason == "mask_empty":
        _check(generated["filled"] is False, "empty-mask frame must be unfilled")
        _check(label == NO_HOLE_LABEL, "empty-mask label mismatch")
    elif reason == "model_unavailable":
        _check(generated["filled"] is False, "unavailable frame must be unfilled")
        _check(
            label == MODEL_UNAVAILABLE_LABEL,
            "model-unavailable label mismatch",
        )
    elif reason == "refinement_failed":
        _check(generated["filled"] is False, "failed frame must be unfilled")
        _check(
            label == REFINEMENT_FAILED_LABEL,
            "refinement-failed label mismatch",
        )
    else:
        raise CheckFailed(f"unexpected refined reason {reason!r}")


def _validate_refined_telemetry(
    info: dict[str, Any], env: WorldForgeEnv
) -> None:
    refiner = env.refiner
    _check(refiner is not None, "refined mode requires a HoleRefiner")
    _check(
        info["num_inference_steps"] == refiner.num_inference_steps,
        "num_inference_steps does not match the paired refiner",
    )
    sampler = info["sampler"]
    if refiner.sampler != "auto":
        _check(
            sampler == refiner.sampler,
            f"explicit sampler {refiner.sampler!r} not reported (got {sampler!r})",
        )
    else:
        _check(
            sampler in {None, "ddim", "consistency"},
            f"unexpected auto sampler value {sampler!r}",
        )
    if info["generated"]["filled"]:
        _check(
            sampler in {"ddim", "consistency"},
            "filled frame must report a resolved sampler",
        )


def _refiner_config(env: WorldForgeEnv) -> str:
    refiner = env.refiner
    if refiner is None:
        return "null"
    return json.dumps(
        {
            "checkpoint_path": _display_path(refiner.checkpoint_path),
            "device": refiner.device,
            "history_noise_std": refiner.history_noise_std,
            "num_inference_steps": refiner.num_inference_steps,
            "sampler_configured": refiner.sampler,
            "seed": refiner.seed,
        },
        sort_keys=True,
    )


def _validate_quiet_action(
    info: dict[str, Any],
    *,
    action_name: str,
    step: int,
    max_steps: int,
    terminated: bool,
    truncated: bool,
) -> None:
    _check(
        info["action"] == action_name, f"action name mismatch for {action_name}"
    )
    _check(
        isinstance(terminated, bool) and isinstance(truncated, bool),
        "terminated/truncated must be bool",
    )
    _check(
        terminated is (action_name == "STOP"),
        f"termination mismatch for {action_name}",
    )
    _check(
        truncated is (step >= max_steps),
        f"truncation mismatch at step {step} for max_steps {max_steps}",
    )


def _rollout(
    env: WorldForgeEnv,
    args: argparse.Namespace,
    *,
    refine: bool,
    run_index: int,
    synthetic: bool,
) -> dict[str, Any]:
    if not refine:
        _check(env.refiner is None, "observed-only env must not create a refiner")

    run_started = time.perf_counter()
    frames: list[bytes] = []
    frame_hashes: list[str] = []
    stable_infos: list[Any] = []
    flags: list[tuple[bool, bool]] = []
    hole_frames = 0
    empty_frames = 0

    print(f"run={run_index}")
    obs, info = env.reset(seed=args.seed)
    _validate_observation(obs, info, env)
    _check(info["action"] == "RESET", "reset info action must be RESET")
    _check(info["frame_index"] == 0, "reset frame_index must be 0")
    _check(info["step"] == 0, "reset step must be 0")
    _check(info["pose"] == ZERO_POSE, "reset must restore the shot pose")
    if refine:
        _validate_refined_generated(info["generated"])
        _validate_refined_telemetry(info, env)
        if info["generated"]["reason"] == "mask_empty":
            empty_frames += 1
        else:
            hole_frames += 1
    else:
        generated = info["generated"]
        _check(
            generated["label"] == OBSERVED_ONLY_LABEL,
            "observed-only reset label mismatch",
        )
        _check(
            generated["reason"] == "observed_only"
            and generated["filled"] is False,
            "observed-only reset metadata mismatch",
        )
        _check(
            info["num_inference_steps"] is None
            and info["sampler"] is None
            and info["refine_ms"] is None,
            "observed-only telemetry must be None",
        )
        expected = env.geometry.render(env.camera_pose, env.width, env.height)
        _check(
            np.array_equal(obs, expected),
            "observed-only reset pixels must match raw geometry",
        )
    print(_format_record(info, obs))
    frames.append(np.ascontiguousarray(obs).tobytes())
    frame_hashes.append(_sha256_array(obs))
    stable_infos.append(_stable_info(info))
    previous_pose = dict(info["pose"])
    previous_picks = info["imagined_picks"]

    for action in ACTION_SEQUENCE:
        obs, reward, terminated, truncated, info = env.step(action)
        _validate_observation(obs, info, env)
        action_name = ACTION_NAMES[action]
        _check(
            info["action_index"] == action, "action index mismatch"
        )
        _check(
            info["frame_index"] == len(frames), "frame_index did not advance"
        )
        _check(
            isinstance(reward, float) and reward == 0.0,
            f"reward must be 0.0, got {reward!r}",
        )
        _validate_quiet_action(
            info,
            action_name=action_name,
            step=info["step"],
            max_steps=env.max_steps,
            terminated=terminated,
            truncated=truncated,
        )

        if refine:
            _validate_refined_generated(info["generated"])
            _validate_refined_telemetry(info, env)
            if info["generated"]["reason"] == "mask_empty":
                empty_frames += 1
            else:
                hole_frames += 1
        else:
            generated = info["generated"]
            _check(
                generated["label"] == OBSERVED_ONLY_LABEL,
                "observed-only label mismatch",
            )
            _check(
                generated["filled"] is False
                and generated["reason"] == "observed_only",
                "observed-only generated metadata mismatch",
            )
            _check(
                info["num_inference_steps"] is None
                and info["sampler"] is None
                and info["refine_ms"] is None,
                "observed-only telemetry must be None",
            )
            expected = env.geometry.render(
                env.camera_pose, env.width, env.height
            )
            _check(
                np.array_equal(obs, expected),
                "observed-only pixels must match raw geometry bytes",
            )

        if action_name == "PICK_OBJECT":
            _check(
                info["label"] is not None and "imagined" in info["label"],
                "PICK_OBJECT label must be imagined-only",
            )
            _check(
                info["pose"] == previous_pose,
                "PICK_OBJECT must not move the camera",
            )
            _check(
                info["imagined_picks"] == previous_picks + 1,
                "PICK_OBJECT must increment imagined_picks",
            )
        if action_name == "RESET":
            _check(info["pose"] == ZERO_POSE, "RESET must restore pose")

        print(
            _format_record(
                info,
                obs,
                reward=reward,
                terminated=terminated,
                truncated=truncated,
            )
        )
        frames.append(np.ascontiguousarray(obs).tobytes())
        frame_hashes.append(_sha256_array(obs))
        stable_infos.append(_stable_info(info))
        flags.append((terminated, truncated))
        previous_pose = dict(info["pose"])
        previous_picks = info["imagined_picks"]

    _check(
        stable_infos[-1]["action"] == "STOP" and flags[-1][0] is True,
        "scripted rollout must end with STOP termination",
    )
    if refine and synthetic:
        _check(hole_frames >= 1, "refined rollout never exercised a hole frame")
        _check(
            empty_frames >= 1,
            "refined rollout never exercised an empty-mask frame",
        )

    total_ms = (time.perf_counter() - run_started) * 1000.0
    refiner = env.refiner
    return {
        "frames": frames,
        "frame_hashes": frame_hashes,
        "stable_infos": stable_infos,
        "flags": flags,
        "hole_frames": hole_frames,
        "empty_frames": empty_frames,
        "total_ms": total_ms,
        "all_frames_sha256": _sha256_bytes(b"".join(frames)),
        "resolved_device": (
            refiner.resolved_device if refiner is not None else None
        ),
        "refiner_config": _refiner_config(env),
    }


def _print_determinism(runs: list[dict[str, Any]]) -> None:
    first = runs[0]
    identical_bytes = all(run["frames"] == first["frames"] for run in runs[1:])
    identical_hashes = all(
        run["frame_hashes"] == first["frame_hashes"] for run in runs[1:]
    )
    identical_info = all(
        run["stable_infos"] == first["stable_infos"] for run in runs[1:]
    )
    identical_flags = all(
        run["flags"] == first["flags"] for run in runs[1:]
    )
    print(
        f"determinism: runs={len(runs)} frames={len(first['frames'])} "
        f"identical_frame_bytes={identical_bytes} "
        f"identical_frame_hashes={identical_hashes} "
        f"identical_stable_info={identical_info} "
        f"identical_flags={identical_flags} "
        f"stable_ignored_fields=elapsed_ms,refine_ms"
    )
    _check(identical_bytes, "repeated runs produced different frame bytes")
    _check(identical_hashes, "repeated runs produced different frame hashes")
    _check(identical_info, "repeated runs produced different stable info")
    _check(identical_flags, "repeated runs produced different flags")


def _truncation_probe(
    args: argparse.Namespace, scene: SceneRef, *, refine: bool
) -> None:
    print(
        f"truncation_probe: mode={'refined' if refine else 'observed-only'} "
        "max_steps=3 action_sequence=[0, 0, 0]"
    )
    env = _make_env(args, scene, refine=refine, max_steps=3)
    try:
        obs, info = env.reset(seed=args.seed)
        _validate_observation(obs, info, env)
        _check(info["pose"] == ZERO_POSE, "probe reset must restore pose")
        print(_format_record(info, obs))
        for step_number in (1, 2, 3):
            obs, reward, terminated, truncated, info = env.step(
                ACTION_INDICES["NONE"]
            )
            _validate_observation(obs, info, env)
            _check(reward == 0.0, "probe reward must be 0.0")
            _check(
                info["step"] == step_number
                and info["frame_index"] == step_number,
                "probe counters did not increment",
            )
            _check(
                terminated is False,
                "probe NONE steps must not terminate",
            )
            _check(
                truncated is (step_number == 3),
                "probe must truncate exactly at max_steps=3",
            )
            print(
                _format_record(
                    info,
                    obs,
                    reward=reward,
                    terminated=terminated,
                    truncated=truncated,
                )
            )
    finally:
        env.close()


def _run_mode(
    args: argparse.Namespace, scene: SceneRef, *, refine: bool
) -> None:
    mode_name = "refined" if refine else "observed-only"
    print(f"=== mode={mode_name} refine={refine} ===")
    runs: list[dict[str, Any]] = []
    for run_index in range(1, args.repeat + 1):
        env = _make_env(
            args, scene, refine=refine, max_steps=args.max_steps
        )
        try:
            run = _rollout(
                env,
                args,
                refine=refine,
                run_index=run_index,
                synthetic=scene.synthetic,
            )
        finally:
            env.close()
        runs.append(run)
        print(f"run{run_index}_total_elapsed_ms={run['total_ms']:.3f}")
        print(
            f"run{run_index}_all_frames_sha256={run['all_frames_sha256']}"
        )
        print(f"run{run_index}_resolved_device={run['resolved_device']}")
        print(f"run{run_index}_refiner_config={run['refiner_config']}")
        if refine:
            print(
                f"run{run_index}_refined: reward_zero=True "
                "imagined_pick_label_only=True stop_terminated=True "
                f"hole_frames={run['hole_frames']} "
                f"empty_frames={run['empty_frames']}"
            )
        else:
            print(
                f"run{run_index}_observed_only: refiner=None "
                "pixels_match_raw_geometry=True label_ok=True "
                "telemetry_none=True"
            )
    _print_determinism(runs)
    _truncation_probe(args, scene, refine=refine)


def _run_check_env() -> int:
    with _synthetic_fixture() as root:

        def make_env(**kwargs: Any) -> WorldForgeEnv:
            render_mode = kwargs.pop("render_mode", "rgb_array")
            return WorldForgeEnv(
                FIXTURE_SCENE_ID,
                uploads_dir=root,
                width=CHECK_ENV_SIZE,
                height=CHECK_ENV_SIZE,
                refine=False,
                max_steps=5,
                render_mode=render_mode,
            )

        spec = EnvSpec(id="WorldForgeAgentApiFixture-v0", entry_point=make_env)
        env = make_env()
        env.spec = spec
        caught: list[warnings.WarningMessage]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                check_env(env, skip_render_check=False)
            finally:
                env.close()
        for warning in caught:
            print(
                f"gymnasium_check_env_warning: "
                f"{warning.category.__name__}: {warning.message}"
            )
        print(
            f"gymnasium_check_env: PASS version={gym.__version__} "
            f"width={CHECK_ENV_SIZE} height={CHECK_ENV_SIZE} "
            f"refine=False warnings={len(caught)}"
        )
        return len(caught)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("both", "refined", "observed-only"),
        default="both",
    )
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--max-steps", type=int, default=60)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--uploads-dir", default=None)
    parser.add_argument("--scene-id", default=None)
    parser.add_argument("--scene-dir", default=None)
    return parser.parse_args(argv)


def _run(args: argparse.Namespace) -> None:
    _check(args.repeat >= 1, "--repeat must be >= 1")
    _check(args.max_steps >= 1, "--max-steps must be >= 1")
    _check(
        args.width > 0 and args.width == args.height and args.width % 16 == 0,
        "--width/--height must be equal and divisible by 16",
    )
    get_settings.cache_clear()
    settings = get_settings()

    print(
        f"python={platform.python_version()} numpy={np.__version__} "
        f"torch={_package_version('torch')} gymnasium={gym.__version__}"
    )
    print(f"requested_device={args.device}")
    print(
        f"settings: checkpoint={_display_path(settings.dit_checkpoint)} "
        f"num_inference_steps={settings.num_inference_steps} "
        f"history_noise_std={settings.history_noise_std} "
        f"refinement_sampler={settings.refinement_sampler}"
    )
    print(_checkpoint_identity(settings.dit_checkpoint))
    print(
        f"action_sequence={list(ACTION_SEQUENCE)} "
        f"({', '.join(ACTION_NAMES[action] for action in ACTION_SEQUENCE)})"
    )
    print(
        f"seed={args.seed} width={args.width} height={args.height} "
        f"max_steps={args.max_steps} repeat={args.repeat}"
    )

    _run_check_env()

    with _scene_context(args) as scene:
        print(f"scene_id={scene.scene_id} scene_source={scene.display}")
        if args.mode in {"both", "refined"}:
            _run_mode(args, scene, refine=True)
        if args.mode in {"both", "observed-only"}:
            _run_mode(args, scene, refine=False)
    print("RESULT: OK")


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        _run(args)
    except Exception as exc:  # noqa: BLE001 - CLI failure must exit nonzero
        print(
            f"ERROR: {type(exc).__name__}: {_sanitize(str(exc))}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
