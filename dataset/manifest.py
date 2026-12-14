"""Build the Week 1 dataset manifest (``contracts.md`` section 4).

The manifest is a thin, reproducible index over ``dataset/raw``: one entry per
episode directory, the number of frames and actions, and the SHA256 of the
episode's ``actions.json``. It never copies or rewrites recorded frames.

``source.seed`` is the recorder seed. The recorder offsets each episode by its
index (``seed + index``), so a multi-episode run is described by one seed.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

MANIFEST_VERSION = "1.0"
SOURCE_POLICY = "random"
SOURCE_SEED = 0

# Frozen by contracts.md section 1. Keep the order: it is also the canonical
# action index order used by the latent ``actions`` array.
ACTION_SPACE = (
    "NONE",
    "MOVE_FORWARD",
    "MOVE_BACKWARD",
    "TURN_LEFT",
    "TURN_RIGHT",
    "PICK_OBJECT",
    "STOP",
    "RESET",
)


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def episode_directories(root: Path) -> list[Path]:
    """Return candidate episode directories in stable name order.

    A directory is an episode candidate when it has ``actions.json`` or a
    ``frames/`` directory. Other entries under ``root`` (for example the
    ``_smoke`` screenshots) are not part of the dataset.
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"dataset root does not exist: {root}")

    candidates = []
    for path in sorted(root.iterdir(), key=lambda item: item.name):
        if not path.is_dir():
            continue
        if (path / "actions.json").is_file() or (path / "frames").is_dir():
            candidates.append(path)
    return candidates


def load_actions(episode_dir: Path, expected_fps: int) -> dict:
    """Read and structurally validate one ``actions.json``.

    Structural errors (missing file, unknown action, non-contiguous frames,
    first action not ``RESET``) abort the build. Count mismatches between the
    action list and the PNG files are recorded, not raised, so the manifest can
    expose a broken recording for ``dataset.validate`` to report.
    """
    path = episode_dir / "actions.json"
    label = episode_dir.name
    if not path.is_file():
        raise ValueError(f"{label}: missing actions.json")

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{label}: invalid actions.json: {error}") from error

    if not isinstance(payload, dict):
        raise TypeError(f"{label}: actions.json must contain an object")

    episode_id = payload.get("episode_id")
    if not isinstance(episode_id, str) or not episode_id:
        raise ValueError(f"{label}: episode_id must be a non-empty string")

    if not _is_int(payload.get("fps")) or payload.get("fps") != expected_fps:
        raise ValueError(
            f"{label}: actions.json fps is {payload.get('fps')!r}, "
            f"expected {expected_fps}"
        )

    actions = payload.get("actions")
    if not isinstance(actions, list) or not actions:
        raise ValueError(f"{label}: actions must be a non-empty list")

    first = actions[0]
    if (
        not isinstance(first, dict)
        or not _is_int(first.get("frame"))
        or first.get("frame") != 0
        or first.get("action") != "RESET"
    ):
        raise ValueError(
            f"{label}: actions[0] must be RESET, got {actions[0]!r}"
        )

    for index, entry in enumerate(actions):
        if not isinstance(entry, dict):
            raise TypeError(f"{label}: actions[{index}] must be an object")
        frame = entry.get("frame")
        if not _is_int(frame) or frame != index:
            raise ValueError(
                f"{label}: actions[{index}].frame must be {index}, got {frame!r}"
            )
        action = entry.get("action")
        if action not in ACTION_SPACE:
            raise ValueError(
                f"{label}: actions[{index}].action is unknown: {action!r}"
            )
        if action == "STOP":
            raise ValueError(
                f"{label}: actions[{index}].action STOP must not be recorded"
            )

    return payload


def build_manifest(
    root: Path,
    env_id: str,
    fps: int,
    frame_size: tuple[int, int],
) -> dict:
    """Build the contract-shaped manifest for every episode under ``root``."""
    root = Path(root)
    if not isinstance(env_id, str) or not env_id.strip():
        raise ValueError("env_id must be a non-empty string")
    if isinstance(fps, bool) or not isinstance(fps, int) or fps < 1:
        raise ValueError("fps must be a positive integer")
    if len(frame_size) != 2:
        raise ValueError("frame_size must contain width and height")
    width, height = frame_size
    if (
        isinstance(width, bool)
        or isinstance(height, bool)
        or not isinstance(width, int)
        or not isinstance(height, int)
        or width < 1
        or height < 1
    ):
        raise ValueError("frame_size values must be positive integers")

    episodes = []
    for episode_dir in episode_directories(root):
        payload = load_actions(episode_dir, expected_fps=fps)
        frames_dir = episode_dir / "frames"
        num_frames = (
            sum(1 for path in frames_dir.glob("*.png") if path.is_file())
            if frames_dir.is_dir()
            else 0
        )
        actions = payload["actions"]
        episodes.append(
            {
                "id": payload["episode_id"],
                "dir": episode_dir.name,
                "num_frames": num_frames,
                "num_actions": len(actions),
                "actions_sha256": sha256_file(episode_dir / "actions.json"),
            }
        )

    if not episodes:
        raise ValueError(f"no episode directories found under {root}")

    return {
        "version": MANIFEST_VERSION,
        "source": {
            "env_id": env_id,
            "policy": SOURCE_POLICY,
            "seed": SOURCE_SEED,
        },
        "fps": fps,
        "frame_size": [width, height],
        "action_space": list(ACTION_SPACE),
        "episodes": episodes,
    }


def write_manifest(manifest: dict, path: Path) -> None:
    """Write the manifest atomically so a failed build leaves no partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)
