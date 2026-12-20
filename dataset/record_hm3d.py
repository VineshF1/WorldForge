"""Record HM3D episodes in the unchanged Week 1 contract layout.

Output layout (gitignored)::

    <out>/ep_1001/frames/000000.png ... 000059.png
    <out>/ep_1001/actions.json
    <out>/ep_1001/depth/000000.npy ...        # only with --save-depth

Depth export (``--save-depth``) writes one ``float32`` ``.npy`` array per
recorded frame at ``<out>/<episode_id>/depth/<step:06d>.npy``, matching the
6-digit frame index. Each array has shape ``(height, width)`` at the
configured 128x128 frame size and stores the Habitat-Sim depth observation in
metres. A missing, non-finite, or all-non-positive depth observation raises
``ValueError``; no zero map is written. Depth is never written under
``dataset/processed/latents/``.

``actions[0]`` is always ``RESET`` and frame 0 comes from ``env.reset()`` at a
deterministic seed/start pose. Every later frame is produced by the recorded
action with the same index. ``NONE`` repeats the current observation without
stepping the engine; ``MOVE_BACKWARD`` is a custom forward step with a
negative distance and a no-op is a recording failure. ``STOP`` is never
recorded. HM3D episode ids start at ``ep_1001`` so latent filenames never
collide with Week 1 ``ep_0001``/``ep_0002``.

Run from the repository root inside WSL2 (Habitat-Sim install)::

    python -m dataset.record_hm3d --scene 00800-TEEsavR23oF \
        --episode-id ep_1001 --steps 60 --seed 0 \
        --hm3d-root /root/hm3d --wsl-d3d12 --out dataset/raw/hm3d
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import time
from pathlib import Path

import numpy as np
import yaml

CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "habitat_hm3d.yaml"
DEFAULT_OUT = Path("dataset/raw/hm3d")
DEFAULT_HM3D_ROOT = Path("/root/hm3d")
MIN_EPISODE_INDEX = 1001
DEPTH_SUBDIR = "depth"
POSITION_TOLERANCE_M = 1e-4


def load_config(path: Path = CONFIG_PATH) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise TypeError(f"{path}: expected a YAML mapping")
    return config


def validate_episode_id(episode_id: str) -> int:
    match = re.fullmatch(r"ep_(\d{4,})", episode_id)
    if match is None:
        raise ValueError(
            f"episode id must look like ep_1001, got {episode_id!r}"
        )
    index = int(match.group(1))
    if index < MIN_EPISODE_INDEX:
        raise ValueError(
            f"HM3D episode ids start at ep_{MIN_EPISODE_INDEX:04d}, "
            f"got {episode_id}"
        )
    return index


def depth_dir_for(out: Path, episode_id: str) -> Path:
    """Return the contract depth directory ``<out>/<episode_id>/depth``."""
    validate_episode_id(episode_id)
    return Path(out) / episode_id / DEPTH_SUBDIR


def build_control_specs(config: dict) -> dict[str, tuple[str, float]]:
    """Map canonical move/turn actions to Habitat controls and amounts.

    ``MOVE_BACKWARD`` is deliberately a ``move_forward`` control with a
    negative distance from the config; a positive value is rejected.
    """
    params = config.get("action_parameters")
    if not isinstance(params, dict):
        raise TypeError("config action_parameters must be a mapping")
    for key in ("forward_step_m", "backward_step_m", "turn_angle_deg"):
        if key not in params:
            raise ValueError(f"config action_parameters is missing {key}")
    forward = float(params["forward_step_m"])
    backward = float(params["backward_step_m"])
    turn = float(params["turn_angle_deg"])
    if forward <= 0.0:
        raise ValueError(f"forward_step_m must be positive, got {forward}")
    if backward >= 0.0:
        raise ValueError(
            f"backward_step_m must be negative (custom MOVE_BACKWARD), "
            f"got {backward}"
        )
    if turn <= 0.0:
        raise ValueError(f"turn_angle_deg must be positive, got {turn}")

    action_map = config.get("action_map")
    if not isinstance(action_map, dict):
        raise TypeError("config action_map must be a mapping")
    expected_labels = {
        "MOVE_FORWARD": "move_forward",
        "MOVE_BACKWARD": "move_backward",
        "TURN_LEFT": "turn_left",
        "TURN_RIGHT": "turn_right",
    }
    for action, label in expected_labels.items():
        if action_map.get(action) != label:
            raise ValueError(
                f"config action_map[{action!r}] must be {label!r}, "
                f"got {action_map.get(action)!r}"
            )

    return {
        "MOVE_FORWARD": ("move_forward", forward),
        "MOVE_BACKWARD": ("move_forward", backward),
        "TURN_LEFT": ("turn_left", turn),
        "TURN_RIGHT": ("turn_right", turn),
    }


def validate_recording_config(config: dict) -> list[str]:
    """Return the configured supported actions after contract checks."""
    control_specs = build_control_specs(config)
    supported = config.get("supported_actions")
    if not isinstance(supported, list) or not supported:
        raise ValueError("config supported_actions must be a non-empty list")
    if len(set(supported)) != len(supported):
        raise ValueError("config supported_actions contains duplicates")
    if "STOP" in supported:
        raise ValueError("STOP is a frontend control and must never be recorded")
    if "RESET" in supported:
        raise ValueError("RESET only labels frame 0 and is not a sampled action")
    allowed = {"NONE", *control_specs}
    unsupported = [action for action in supported if action not in allowed]
    if unsupported:
        raise ValueError(
            "config supported_actions contains actions the HM3D nav recorder "
            f"does not implement: {unsupported}"
        )
    masked = set(config.get("masked_actions") or [])
    if masked & set(supported):
        raise ValueError(
            "supported actions must never be masked: "
            f"{sorted(masked & set(supported))}"
        )
    return list(supported)


def validate_train_val_config(config: dict) -> dict:
    """Validate the scene-level train/val recording plan in the config."""
    train_val = config.get("train_val")
    if not isinstance(train_val, dict):
        raise TypeError("config train_val must be a mapping")
    scenes = config.get("scenes")
    if not isinstance(scenes, list) or not scenes:
        raise ValueError("config scenes must be a non-empty list")
    for key in ("train_scenes", "val_scenes"):
        split_scenes = train_val.get(key)
        if not isinstance(split_scenes, list) or not split_scenes:
            raise ValueError(f"config train_val.{key} must be a non-empty list")
        if len(set(split_scenes)) != len(split_scenes):
            raise ValueError(f"config train_val.{key} contains duplicates")
        unknown = [scene for scene in split_scenes if scene not in scenes]
        if unknown:
            raise ValueError(
                f"config train_val.{key} has scenes not in config scenes: "
                f"{unknown}"
            )
    train = set(train_val["train_scenes"])
    val = set(train_val["val_scenes"])
    overlap = sorted(train & val)
    if overlap:
        raise ValueError(f"train/val scenes must be disjoint: {overlap}")
    unassigned = [scene for scene in scenes if scene not in train | val]
    if unassigned:
        raise ValueError(
            f"every config scene must be in train or val: unassigned={unassigned}"
        )
    episodes_per_scene = train_val.get("episodes_per_scene")
    if (
        isinstance(episodes_per_scene, bool)
        or not isinstance(episodes_per_scene, int)
        or episodes_per_scene < 1
    ):
        raise ValueError(
            "config train_val.episodes_per_scene must be a positive integer"
        )
    return train_val


def build_split_schedule(
    config: dict,
    *,
    split: str = "all",
    episodes_per_scene: int | None = None,
) -> list[dict]:
    """Build a deterministic episode schedule for the train/val scenes.

    Episode ids are derived from the scene's position in ``config["scenes"]``
    so running ``train``, ``val``, or ``all`` separately yields stable ids:
    ``start_index + scene_index * episodes_per_scene + episode_offset``.
    Seeds follow the same offset from the configured base seed.
    """
    train_val = validate_train_val_config(config)
    if split not in ("train", "val", "all"):
        raise ValueError(f"split must be train, val, or all, got {split!r}")
    if episodes_per_scene is None:
        episodes_per_scene = train_val["episodes_per_scene"]
    if (
        isinstance(episodes_per_scene, bool)
        or not isinstance(episodes_per_scene, int)
        or episodes_per_scene < 1
    ):
        raise ValueError("episodes_per_scene must be a positive integer")
    recorder = config.get("recorder") or {}
    start_index = int(recorder.get("episode_start_index", MIN_EPISODE_INDEX))
    base_seed = int(recorder.get("default_seed", 0))
    scenes = list(config["scenes"])
    if split == "train":
        selected = [(scene, "train") for scene in train_val["train_scenes"]]
    elif split == "val":
        selected = [(scene, "val") for scene in train_val["val_scenes"]]
    else:
        selected = [
            *[(scene, "train") for scene in train_val["train_scenes"]],
            *[(scene, "val") for scene in train_val["val_scenes"]],
        ]
    schedule: list[dict] = []
    for scene, split_name in selected:
        scene_index = scenes.index(scene)
        for offset in range(episodes_per_scene):
            position = scene_index * episodes_per_scene + offset
            episode_index = start_index + position
            schedule.append(
                {
                    "episode_id": f"ep_{episode_index:04d}",
                    "episode_index": episode_index,
                    "scene": scene,
                    "split": split_name,
                    "seed": base_seed + position,
                }
            )
    schedule.sort(key=lambda item: item["episode_index"])
    return schedule


def resolve_scene_glb(hm3d_root: Path, config: dict, scene: str) -> Path:
    """Return the scene GLB, accepting either a split root or flat extract."""
    root = Path(hm3d_root)
    stem = scene.split("-", 1)[-1] if "-" in scene else scene
    split = str(config.get("split", "minival"))
    candidates = (root / split / scene, root / scene)
    for scene_dir in candidates:
        glb = scene_dir / f"{stem}.basis.glb"
        if glb.is_file():
            return glb
    return candidates[0] / f"{stem}.basis.glb"


def _to_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def normalise_rgb(value, width: int, height: int) -> np.ndarray:
    """Convert any Habitat RGB observation to HxWx3 uint8 at frame size."""
    if value is None:
        raise ValueError("obs['rgb'] is missing")
    rgb = _to_numpy(value)
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError(f"rgb observation must be HxWx3, got {rgb.shape}")
    rgb = rgb[:, :, :3]
    if rgb.dtype != np.uint8:
        if np.issubdtype(rgb.dtype, np.floating):
            if not np.isfinite(rgb).all():
                raise ValueError("rgb observation contains NaN or Inf")
            if rgb.size and float(rgb.min()) >= 0.0 and float(rgb.max()) <= 1.0:
                rgb = rgb * 255.0
        rgb = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
    if rgb.shape[:2] != (height, width):
        from PIL import Image

        rgb = np.asarray(
            Image.fromarray(rgb).resize(
                (width, height), Image.Resampling.BILINEAR
            ),
            dtype=np.uint8,
        )
    return np.ascontiguousarray(rgb, dtype=np.uint8)


def normalise_depth(value, width: int, height: int) -> np.ndarray:
    """Convert a Habitat depth observation to float32 metres at frame size."""
    if value is None:
        raise ValueError("obs['depth'] is missing")
    depth = _to_numpy(value)
    if depth.ndim == 3 and depth.shape[2] == 1:
        depth = depth[:, :, 0]
    if depth.ndim != 2:
        raise ValueError(f"depth observation must be HxW, got {depth.shape}")
    if depth.shape != (height, width):
        raise ValueError(
            f"depth observation must be {height}x{width}, got {depth.shape}"
        )
    if not np.issubdtype(depth.dtype, np.floating):
        depth = depth.astype(np.float32)
    if not np.isfinite(depth).all():
        raise ValueError("depth observation contains NaN or Inf")
    if float(depth.max()) <= 0.0:
        raise ValueError("depth observation has no positive values")
    return np.ascontiguousarray(depth, dtype=np.float32)


def save_frame(frame: np.ndarray, path: Path, width: int, height: int) -> None:
    if tuple(frame.shape) != (height, width, 3):
        raise ValueError(
            f"{path.name}: expected frame shape {(height, width, 3)}, "
            f"got {frame.shape}"
        )
    if frame.dtype != np.uint8:
        raise ValueError(f"{path.name}: expected uint8 frame, got {frame.dtype}")
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frame).save(path)


def save_depth(depth: np.ndarray, path: Path) -> None:
    """Save one finite, positive float32 depth map in metres as ``.npy``."""
    if not np.issubdtype(depth.dtype, np.floating):
        raise ValueError(f"{path.name}: expected float depth, got {depth.dtype}")
    if not np.isfinite(depth).all() or float(depth.max()) <= 0.0:
        raise ValueError(f"{path.name}: invalid depth map")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, depth)


def write_actions(path: Path, payload: dict) -> None:
    """Write actions.json atomically via actions.json.tmp + rename."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


class HabitatSimEngine:
    """Thin Habitat-Sim 0.3.3 backend with canonical action keys."""

    def __init__(
        self,
        *,
        scene: str,
        hm3d_root: Path,
        config: dict,
        seed: int,
        frame_size: tuple[int, int],
        gpu_device_id: int = -1,
    ) -> None:
        # Import lazily so unit tests and Windows tooling need no simulator.
        import habitat_sim

        glb = resolve_scene_glb(hm3d_root, config, scene)
        if not glb.is_file():
            raise FileNotFoundError(
                f"HM3D scene GLB not found for {scene}: {glb}"
            )
        width, height = frame_size
        backend = habitat_sim.SimulatorConfiguration()
        backend.scene_id = str(glb)
        backend.gpu_device_id = int(gpu_device_id)
        backend.random_seed = int(seed)

        rgb_spec = habitat_sim.CameraSensorSpec()
        rgb_spec.uuid = "rgb"
        rgb_spec.sensor_type = habitat_sim.SensorType.COLOR
        rgb_spec.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
        rgb_spec.resolution = [height, width]

        depth_spec = habitat_sim.CameraSensorSpec()
        depth_spec.uuid = "depth"
        depth_spec.sensor_type = habitat_sim.SensorType.DEPTH
        depth_spec.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
        depth_spec.resolution = [height, width]

        agent_cfg = habitat_sim.agent.AgentConfiguration()
        agent_cfg.sensor_specifications = [rgb_spec, depth_spec]

        control_specs = build_control_specs(config)
        action_space = {}
        for action, (control, amount) in control_specs.items():
            action_space[action] = habitat_sim.agent.ActionSpec(
                control,
                habitat_sim.agent.ActuationSpec(amount=amount),
            )
        agent_cfg.action_space = action_space

        simulation_cfg = habitat_sim.Configuration(backend, [agent_cfg])
        self.scene = scene
        self.glb = glb
        self._action_space = action_space
        self._sim = habitat_sim.Simulator(simulation_cfg)
        self._agent = self._sim.get_agent(0)
        self._closed = False

    def reset(self) -> dict:
        return dict(self._sim.reset())

    def step(self, action: str) -> dict:
        if action == "NONE":
            return dict(self._sim.get_sensor_observations())
        if action == "RESET":
            raise ValueError("RESET only labels frame 0; call reset() instead")
        if action not in self._action_space:
            raise ValueError(f"unsupported Habitat action: {action!r}")
        self._agent.act(action)
        return dict(self._sim.get_sensor_observations())

    def pose(self) -> np.ndarray:
        return np.asarray(self._agent.state.position, dtype=np.float64).copy()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._sim.close()


def _require_obs(observations, key: str, episode_id: str):
    if not isinstance(observations, dict):
        raise TypeError(
            f"{episode_id}: engine observations must be a mapping, "
            f"got {type(observations).__name__}"
        )
    if key not in observations or observations[key] is None:
        raise ValueError(f"{episode_id}: obs[{key!r}] is missing")
    return observations[key]


def record_episode(
    *,
    episode_id: str,
    scene: str,
    steps: int,
    fps: int,
    out: Path,
    seed: int,
    width: int,
    height: int,
    supported_actions: list[str],
    engine_factory,
    save_depth_flag: bool = False,
    max_backward_retries: int = 0,
) -> dict:
    """Record one episode through a small engine protocol.

    The engine must provide ``reset()``, ``step(action)``, ``pose()``, and
    ``close()``; observations are mappings containing ``rgb`` and, when
    ``save_depth_flag`` is set, ``depth``.

    ``max_backward_retries`` allows a blocked ``MOVE_BACKWARD`` (pose moved by
    at most ``POSITION_TOLERANCE_M``) to be resampled before the frame is
    recorded. Failed backward attempts are never written as actions/frames;
    exceeding the per-frame retry limit raises ``RuntimeError``.
    """
    validate_episode_id(episode_id)
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("--steps must be a positive integer")
    if isinstance(fps, bool) or not isinstance(fps, int) or fps < 1:
        raise ValueError("--fps must be a positive integer")
    if (
        isinstance(max_backward_retries, bool)
        or not isinstance(max_backward_retries, int)
        or max_backward_retries < 0
    ):
        raise ValueError("max_backward_retries must be a non-negative integer")
    if width < 1 or height < 1:
        raise ValueError("frame size values must be positive")
    supported = list(supported_actions)
    if not supported:
        raise ValueError("supported_actions must not be empty")
    if len(set(supported)) != len(supported):
        raise ValueError("supported_actions contains duplicates")
    if "STOP" in supported:
        raise ValueError("STOP is never recorded")
    if "RESET" in supported:
        raise ValueError("RESET only labels frame 0")

    episode_dir = Path(out) / episode_id
    frames_dir = episode_dir / "frames"
    depth_dir = depth_dir_for(out, episode_id)

    engine = None
    try:
        t0 = time.perf_counter()
        engine = engine_factory()
        observations = engine.reset()
        start_pose = np.asarray(engine.pose(), dtype=np.float64).copy()
        rgb = normalise_rgb(
            _require_obs(observations, "rgb", episode_id), width, height
        )
        depth = None
        if save_depth_flag:
            depth = normalise_depth(
                _require_obs(observations, "depth", episode_id),
                width,
                height,
            )

        # Replace any previous recording only after the engine starts and
        # returns its reset frame, so a startup failure preserves old data.
        if episode_dir.exists():
            shutil.rmtree(episode_dir)
        frames_dir.mkdir(parents=True)
        if save_depth_flag:
            depth_dir.mkdir(parents=True)

        save_frame(rgb, frames_dir / "000000.png", width, height)
        if save_depth_flag:
            save_depth(depth, depth_dir / "000000.npy")
        actions = [{"frame": 0, "action": "RESET"}]
        histogram = {action: 0 for action in supported}
        backward_moves: list[float] = []
        backward_retries = 0
        rng = random.Random(seed)

        for step in range(1, steps):
            frame_retries = 0
            while True:
                canonical = rng.choice(supported)
                if canonical != "MOVE_BACKWARD":
                    observations = engine.step(canonical)
                    break
                before = np.asarray(engine.pose(), dtype=np.float64).copy()
                observations = engine.step(canonical)
                after = np.asarray(engine.pose(), dtype=np.float64).copy()
                if (
                    before.shape != after.shape
                    or not np.isfinite(before).all()
                    or not np.isfinite(after).all()
                ):
                    raise RuntimeError(
                        f"{episode_id}: invalid pose around MOVE_BACKWARD "
                        f"at frame {step}"
                    )
                moved = float(np.linalg.norm(after - before))
                if moved <= POSITION_TOLERANCE_M:
                    backward_retries += 1
                    frame_retries += 1
                    if frame_retries > max_backward_retries:
                        raise RuntimeError(
                            f"{episode_id}: MOVE_BACKWARD at frame {step} was "
                            f"a no-op (moved={moved:.6f} m <= "
                            f"{POSITION_TOLERANCE_M} m) after "
                            f"{frame_retries} attempt(s); refusing to record "
                            "a fake backward step"
                        )
                    continue
                backward_moves.append(moved)
                break

            rgb = normalise_rgb(
                _require_obs(observations, "rgb", episode_id), width, height
            )
            if save_depth_flag:
                depth = normalise_depth(
                    _require_obs(observations, "depth", episode_id),
                    width,
                    height,
                )
            save_frame(rgb, frames_dir / f"{step:06d}.png", width, height)
            if save_depth_flag:
                save_depth(depth, depth_dir / f"{step:06d}.npy")
            actions.append({"frame": step, "action": canonical})
            histogram[canonical] += 1

        elapsed_s = time.perf_counter() - t0
        end_pose = np.asarray(engine.pose(), dtype=np.float64).copy()

        expected = [f"{step:06d}.png" for step in range(len(actions))]
        actual = sorted(path.name for path in frames_dir.glob("*.png"))
        if actual != expected:
            raise RuntimeError(
                f"{episode_id}: frame files are not contiguous: "
                f"{actual[:3]}... expected {expected[:3]}..."
            )

        write_actions(
            episode_dir / "actions.json",
            {"episode_id": episode_id, "fps": fps, "actions": actions},
        )
        return {
            "episode_id": episode_id,
            "scene": scene,
            "frames": len(actions),
            "actions": len(actions),
            "fps": fps,
            "width": width,
            "height": height,
            "seed": seed,
            "histogram": histogram,
            "backward_moves": backward_moves,
            "backward_retries": backward_retries,
            "max_backward_retries": max_backward_retries,
            "start_pose": start_pose.tolist(),
            "end_pose": end_pose.tolist(),
            "depth_saved": bool(save_depth_flag),
            "wall_clock_s": elapsed_s,
        }
    finally:
        if engine is not None:
            try:
                engine.close()
            except Exception as error:  # noqa: BLE001 - best effort cleanup
                print(f"Failed to close {episode_id} engine: {error!r}")


def record_schedule(
    *,
    schedule: list[dict],
    steps: int,
    fps: int,
    out: Path,
    width: int,
    height: int,
    supported_actions: list[str],
    engine_factory_for,
    save_depth_flag: bool = False,
    max_backward_retries: int = 0,
) -> list[dict]:
    """Record every planned episode, returning one summary per episode."""
    if not schedule:
        raise ValueError("schedule must not be empty")
    summaries: list[dict] = []
    for plan in schedule:
        summary = record_episode(
            episode_id=plan["episode_id"],
            scene=plan["scene"],
            steps=steps,
            fps=fps,
            out=out,
            seed=int(plan["seed"]),
            width=width,
            height=height,
            supported_actions=supported_actions,
            engine_factory=engine_factory_for(plan),
            save_depth_flag=save_depth_flag,
            max_backward_retries=max_backward_retries,
        )
        summary["split"] = plan["split"]
        summaries.append(summary)
    return summaries


def print_summary(summary: dict) -> None:
    backward_moves = summary["backward_moves"]
    if backward_moves:
        backward_detail = (
            f"backward_steps={len(backward_moves)} "
            f"backward_move_min={min(backward_moves):.4f}m "
            f"backward_move_max={max(backward_moves):.4f}m"
        )
    else:
        backward_detail = "backward_steps=0"
    split_prefix = (
        f"[{summary['split']}] " if summary.get("split") else ""
    )
    print(
        f"{split_prefix}{summary['episode_id']}: scene={summary['scene']} "
        f"frames={summary['frames']} actions={summary['actions']} "
        f"fps={summary['fps']} size={summary['width']}x{summary['height']} "
        f"seed={summary['seed']} "
        f"depth={'yes' if summary['depth_saved'] else 'no'} "
        f"histogram={summary['histogram']} {backward_detail} "
        f"backward_retries={summary['backward_retries']} "
        f"start_pose={np.round(summary['start_pose'], 4).tolist()} "
        f"end_pose={np.round(summary['end_pose'], 4).tolist()} "
        f"wall_clock_s={summary['wall_clock_s']:.2f}"
    )


def build_parser(config: dict) -> argparse.ArgumentParser:
    recorder = config.get("recorder") or {}
    start_index = int(recorder.get("episode_start_index", MIN_EPISODE_INDEX))
    width, height = config.get("frame_size", [128, 128])
    parser = argparse.ArgumentParser(
        description="Record one HM3D minival episode in contract layout."
    )
    parser.add_argument("--scene", default=config.get("smoke_scene"))
    parser.add_argument(
        "--episode-id",
        default=f"ep_{start_index:04d}",
    )
    parser.add_argument(
        "--steps", type=int, default=int(recorder.get("default_steps", 60))
    )
    parser.add_argument("--fps", type=int, default=int(config.get("fps", 10)))
    parser.add_argument(
        "--frame-size",
        type=int,
        nargs=2,
        default=(int(width), int(height)),
        metavar=("WIDTH", "HEIGHT"),
    )
    parser.add_argument(
        "--seed", type=int, default=int(recorder.get("default_seed", 0))
    )
    parser.add_argument(
        "--split",
        choices=("train", "val", "all"),
        default=None,
        help="Record configured train/val scenes (ignores --scene and "
        "--episode-id); episode ids continue from the config start index.",
    )
    parser.add_argument(
        "--episodes-per-scene",
        type=int,
        default=None,
        help="Episodes per scene with --split (default config "
        "train_val.episodes_per_scene).",
    )
    parser.add_argument(
        "--max-backward-retries",
        type=int,
        default=int(recorder.get("max_backward_retries", 0)),
        help="Per-frame resamples allowed when MOVE_BACKWARD is blocked "
        "(default config recorder.max_backward_retries); failed attempts "
        "are never recorded.",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--hm3d-root", type=Path, default=DEFAULT_HM3D_ROOT)
    parser.add_argument(
        "--save-depth",
        action="store_true",
        help="Also save one float32 depth map in metres per frame under "
        "<episode>/depth/<step>.npy.",
    )
    parser.add_argument(
        "--gpu-device-id",
        type=int,
        default=None,
        help="Habitat-Sim GPU id; -1 forces CPU/llvmpipe unless --wsl-d3d12.",
    )
    parser.add_argument(
        "--wsl-d3d12",
        action="store_true",
        help="Use Mesa D3D12 on WSL2 (sets GALLIUM_DRIVER=d3d12, "
        "MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA, gpu_device_id=-1).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    config = load_config()
    supported_actions = validate_recording_config(config)
    args = build_parser(config).parse_args(argv)

    if args.fps != int(config.get("fps", 10)):
        raise SystemExit(
            f"--fps must match config fps {config.get('fps')}, got {args.fps}"
        )
    expected_size = [int(value) for value in config.get("frame_size", [128, 128])]
    if list(args.frame_size) != expected_size:
        raise SystemExit(
            f"--frame-size must match config frame_size {expected_size}, "
            f"got {list(args.frame_size)}"
        )

    gpu_device_id = args.gpu_device_id
    if args.wsl_d3d12:
        os.environ["GALLIUM_DRIVER"] = "d3d12"
        os.environ["MESA_D3D12_DEFAULT_ADAPTER_NAME"] = "NVIDIA"
        os.environ["LIBGL_ALWAYS_SOFTWARE"] = "false"
        if gpu_device_id is None:
            gpu_device_id = -1
    elif gpu_device_id is None:
        gpu_device_id = 0

    width, height = int(args.frame_size[0]), int(args.frame_size[1])

    if args.split is not None:
        schedule = build_split_schedule(
            config,
            split=args.split,
            episodes_per_scene=args.episodes_per_scene,
        )

        def engine_factory_for(plan: dict):
            def factory():
                return HabitatSimEngine(
                    scene=plan["scene"],
                    hm3d_root=args.hm3d_root,
                    config=config,
                    seed=int(plan["seed"]),
                    frame_size=(width, height),
                    gpu_device_id=gpu_device_id,
                )

            return factory

        batch_started = time.perf_counter()
        summaries = record_schedule(
            schedule=schedule,
            steps=args.steps,
            fps=args.fps,
            out=args.out,
            width=width,
            height=height,
            supported_actions=supported_actions,
            engine_factory_for=engine_factory_for,
            save_depth_flag=args.save_depth,
            max_backward_retries=args.max_backward_retries,
        )
        batch_elapsed_s = time.perf_counter() - batch_started
        for summary in summaries:
            print_summary(summary)
        train_summaries = [s for s in summaries if s["split"] == "train"]
        val_summaries = [s for s in summaries if s["split"] == "val"]
        print(
            f"split_summary: split={args.split} scenes="
            f"{len({s['scene'] for s in summaries})} episodes={len(summaries)} "
            f"frames={sum(s['frames'] for s in summaries)} "
            f"train_episodes={len(train_summaries)} "
            f"train_frames={sum(s['frames'] for s in train_summaries)} "
            f"val_episodes={len(val_summaries)} "
            f"val_frames={sum(s['frames'] for s in val_summaries)} "
            f"batch_wall_clock_s={batch_elapsed_s:.2f} "
            f"episode_wall_clock_sum_s="
            f"{sum(s['wall_clock_s'] for s in summaries):.2f} "
            f"backward_retries={sum(s['backward_retries'] for s in summaries)}"
        )
        return 0

    validate_episode_id(args.episode_id)

    def engine_factory():
        return HabitatSimEngine(
            scene=args.scene,
            hm3d_root=args.hm3d_root,
            config=config,
            seed=args.seed,
            frame_size=(width, height),
            gpu_device_id=gpu_device_id,
        )

    summary = record_episode(
        episode_id=args.episode_id,
        scene=args.scene,
        steps=args.steps,
        fps=args.fps,
        out=args.out,
        seed=args.seed,
        width=width,
        height=height,
        supported_actions=supported_actions,
        engine_factory=engine_factory,
        save_depth_flag=args.save_depth,
        max_backward_retries=args.max_backward_retries,
    )
    print_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
