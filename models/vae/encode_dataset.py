"""Batch-encode episode PNG frames from a manifest into contract-compliant `.npz` latents."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from models.vae.latent_io import save_latents
from models.vae.sdvae import DEFAULT_MODEL_ID, SDVAE

CANONICAL_ACTIONS_TAIL = (
    "MOVE_FORWARD",
    "MOVE_BACKWARD",
    "TURN_LEFT",
    "TURN_RIGHT",
    "PICK_OBJECT",
    "STOP",
    "RESET",
)

ACTION_TO_INDEX: dict[str, int] = {
    "NOOP": 0,
    "NONE": 0,
    **{name: idx for idx, name in enumerate(CANONICAL_ACTIONS_TAIL, start=1)},
}


def _parse_frame_size(values: list[int]) -> tuple[int, int]:
    if len(values) == 1:
        width = height = values[0]
    elif len(values) == 2:
        width, height = values
    else:
        raise ValueError(f"--frame-size expects 1 or 2 integers, got {values}")
    if width <= 0 or height <= 0 or width % 8 != 0 or height % 8 != 0:
        raise ValueError(f"frame_size must be positive multiples of 8, got {(width, height)}")
    return width, height


def _validate_manifest_action_space(action_space: Any) -> None:
    if not isinstance(action_space, list) or len(action_space) != 8:
        raise ValueError(f"manifest action_space must be a list of 8 actions, got {action_space!r}")
    if action_space[0] not in ("NOOP", "NONE"):
        raise ValueError(
            f"manifest action_space[0] must be 'NOOP' or 'NONE', got {action_space[0]!r}"
        )
    if tuple(action_space[1:]) != CANONICAL_ACTIONS_TAIL:
        raise ValueError(
            "manifest action_space order mismatch: "
            f"expected {('NOOP|NONE',) + CANONICAL_ACTIONS_TAIL}, got {tuple(action_space)}"
        )


def _load_episode_actions(actions_path: Path) -> list[int]:
    if not actions_path.is_file():
        raise FileNotFoundError(f"Episode actions file not found: {actions_path}")

    payload = json.loads(actions_path.read_text(encoding="utf-8"))
    entries = payload.get("actions")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{actions_path}: actions must be a non-empty list")

    indices: list[int] = []
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise TypeError(f"{actions_path}: actions[{idx}] must be an object")
        if "frame" in entry and entry["frame"] != idx:
            raise ValueError(
                f"{actions_path}: actions[{idx}].frame must be {idx}, got {entry['frame']!r}"
            )
        name = entry.get("action")
        if not isinstance(name, str) or name not in ACTION_TO_INDEX:
            raise ValueError(f"{actions_path}: unknown canonical action {name!r} at index {idx}")
        indices.append(ACTION_TO_INDEX[name])
    return indices


def _load_episode_frames(
    frames_dir: Path,
    num_frames: int,
    frame_size: tuple[int, int],
) -> torch.Tensor:
    if not frames_dir.is_dir():
        raise FileNotFoundError(f"Episode frames directory not found: {frames_dir}")

    width, height = frame_size
    tensors: list[torch.Tensor] = []
    for idx in range(num_frames):
        frame_path = frames_dir / f"{idx:06d}.png"
        if not frame_path.is_file():
            raise FileNotFoundError(f"Missing frame {frame_path}")
        with Image.open(frame_path) as img:
            rgb = img.convert("RGB")
            if rgb.size != (width, height):
                rgb = rgb.resize((width, height), Image.Resampling.BILINEAR)
            arr = (np.asarray(rgb, dtype=np.float32) / 127.5) - 1.0
        tensors.append(torch.from_numpy(np.transpose(arr, (2, 0, 1))))
    return torch.stack(tensors, dim=0)


def encode_episodes(
    manifest_path: Path,
    root_dir: Path,
    out_dir: Path,
    *,
    batch_size: int = 4,
    device: str = "auto",
    limit: int | None = None,
    frame_size: tuple[int, int] = (128, 128),
    overwrite: bool = False,
    model_id: str = DEFAULT_MODEL_ID,
    vae: Any | None = None,
) -> list[dict[str, Any]]:
    """Encode episodes listed in ``manifest_path`` and write `.npz` latents to ``out_dir``."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if limit is not None and limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _validate_manifest_action_space(manifest.get("action_space"))

    episodes = manifest.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError(f"Manifest {manifest_path} contains no episodes")

    selected = episodes[:limit] if limit is not None else episodes
    out_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    vae_instance = vae

    for ep in selected:
        ep_id = str(ep["id"])
        ep_rel_dir = str(ep.get("dir", ep_id))
        out_path = out_dir / f"{ep_id}.npz"

        if out_path.exists() and not overwrite:
            print(f"Skipping {ep_id}: {out_path} already exists (pass --overwrite to replace)")
            results.append({"id": ep_id, "status": "skipped", "path": out_path})
            continue

        t0 = time.perf_counter()
        ep_dir = root_dir / ep_rel_dir
        action_indices = _load_episode_actions(ep_dir / "actions.json")

        expected_frames = ep.get("num_frames")
        if expected_frames is not None and len(action_indices) != expected_frames:
            raise ValueError(
                f"{ep_id}: action count {len(action_indices)} != manifest num_frames {expected_frames}"
            )

        num_frames = len(action_indices)
        frames = _load_episode_frames(ep_dir / "frames", num_frames, frame_size)

        if vae_instance is None:
            vae_instance = SDVAE(model_id=model_id, device=device)

        latent_batches: list[np.ndarray] = []
        for start in range(0, num_frames, batch_size):
            batch = frames[start : start + batch_size]
            encoded = vae_instance.encode(batch)
            latent_batches.append(encoded.detach().cpu().to(torch.float32).numpy())

        latents_np = np.concatenate(latent_batches, axis=0).astype(np.float32, copy=False)
        actions_np = np.asarray(action_indices, dtype=np.int64)
        frame_indices_np = np.arange(num_frames, dtype=np.int64)

        save_latents(
            out_path,
            latents_np,
            actions_np,
            frame_indices_np,
            vae_instance.latent_scale,
            vae_instance.model_id,
            ep_id,
        )
        elapsed_s = time.perf_counter() - t0
        print(
            f"Encoded {ep_id}: frames={num_frames}, latent_shape={latents_np.shape}, "
            f"elapsed={elapsed_s:.2f}s -> {out_path}"
        )
        results.append(
            {
                "id": ep_id,
                "status": "encoded",
                "frames": num_frames,
                "latent_shape": latents_np.shape,
                "elapsed_s": elapsed_s,
                "path": out_path,
            }
        )

    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Batch-encode episode frames into contract-compliant .npz latent files."
    )
    parser.add_argument("--manifest", type=Path, default=Path("dataset/manifest.json"))
    parser.add_argument("--root", type=Path, default=Path("dataset/raw"))
    parser.add_argument("--out", type=Path, default=Path("dataset/processed/latents"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--frame-size", type=int, nargs="+", default=[128])
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    args = parser.parse_args(argv)

    frame_size = _parse_frame_size(args.frame_size)
    encode_episodes(
        manifest_path=args.manifest,
        root_dir=args.root,
        out_dir=args.out,
        batch_size=args.batch_size,
        device=args.device,
        limit=args.limit,
        frame_size=frame_size,
        overwrite=args.overwrite,
        model_id=args.model_id,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
