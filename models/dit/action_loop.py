"""Live action-conditioning loop connecting backend WebRTC action intake to DiT refinement.

Live loop interface (preserves frozen Week 1/2 contracts):
    1. DataChannel action JSON ``{"type": "action", "action": <name>, "seq": <int>, "t": <float>}``
       is validated by ``backend.app.signaling._action_ack`` and queued in
       ``backend.app.actions.ActionQueue`` (target ack latency: ``< 15 ms``).
    2. Each tick pops ``action = queue.next() or "NONE"``, maps it to its canonical
       index ``0..7`` (``NONE``/``NOOP``=0, ``MOVE_FORWARD``=1, ``MOVE_BACKWARD``=2,
       ``TURN_LEFT``=3, ``TURN_RIGHT``=4, ``PICK_OBJECT``=5, ``STOP``=6, ``RESET``=7),
       and updates ``backend.app.render.CameraPose``.
    3. ``SceneGeometry.render(pose, 512, 512)`` produces the observed RGB frame and
       ``backend.app.hole_mask`` extracts both the ``[512, 512]`` pixel hole mask and
       the ``[16, 16]`` latent hole mask.
    4. ``LatentContextBuffer`` encodes each rendered frame via ``SDVAE`` into ``[4, 16, 16]``
       and maintains the rolling ``[N=4, 4, 16, 16]`` context window from the active scene.
    5. When holes exist, ``models.dit.refine.refine_latents`` conditions
       ``ActionConditionedDiT`` on ``(context, action_index, latent_mask)``, decodes via
       ``decode_refined_frame``, and composites only the masked hole pixels so observed
       pixels remain verbatim and generated regions stay explicitly labelled.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from backend.app.actions import ActionQueue
from backend.app.hole_mask import latent_hole_mask, pixel_hole_mask
from backend.app.refinement import ACTION_INDICES, NO_HOLE_LABEL, REFINE_FRAME_SIZE
from backend.app.render import CameraPose, SceneGeometry
from backend.app.signaling import _action_ack
from models.dit.checkpoint import load_checkpoint, verify_action_conditioning
from models.dit.model import ActionConditionedDiT
from models.dit.refine import (
    GENERATED_REGION_LABEL,
    decode_refined_frame,
    refine_latents,
)
from models.vae.sdvae import SDVAE

ACTION_TO_INDEX: dict[str, int] = {
    "NOOP": 0,
    **ACTION_INDICES,
}


def build_scene_from_image(
    image_path: str | Path,
    *,
    grid_size: int = 64,
    extent: float = 1.8,
    depth: float = -2.0,
    fov_degrees: float = 60.0,
) -> SceneGeometry:
    """Create a textured planar ``SceneGeometry`` from a local image for smoke testing."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Scene image not found: {path}")

    with Image.open(path) as img:
        resized = img.convert("RGB").resize((grid_size, grid_size), Image.Resampling.BILINEAR)
        colors = np.asarray(resized, dtype=np.uint8).reshape(-1, 3)

    lin = np.linspace(-extent, extent, grid_size, dtype=np.float32)
    yy, xx = np.meshgrid(lin, lin, indexing="ij")
    positions = np.stack(
        [xx.ravel(), -yy.ravel(), np.full(grid_size * grid_size, depth, dtype=np.float32)],
        axis=1,
    )
    return SceneGeometry(positions, colors, fov_degrees, grid=(grid_size, grid_size))


class LatentContextBuffer:
    """Rolling ``N``-frame ``[4, 16, 16]`` latent context buffer for active scenes."""

    def __init__(self, context_frames: int = 4) -> None:
        if context_frames < 1:
            raise ValueError(f"context_frames must be >= 1, got {context_frames}")
        self.context_frames = context_frames
        self._frames: deque[torch.Tensor] = deque(maxlen=context_frames)

    def __len__(self) -> int:
        return len(self._frames)

    def clear(self) -> None:
        self._frames.clear()

    def push(self, latent: torch.Tensor) -> None:
        if latent.ndim != 3 or latent.shape[0] != 4:
            raise ValueError(f"latent must have shape [4, H, W], got {tuple(latent.shape)}")
        self._frames.append(latent.detach())

    def get_context(self) -> torch.Tensor:
        if not self._frames:
            raise RuntimeError("LatentContextBuffer is empty; push at least one latent first")
        items = list(self._frames)
        while len(items) < self.context_frames:
            items.insert(0, items[0])
        return torch.stack(items, dim=0)


class ActionConditionedLoop:
    """End-to-end loop connecting ``ActionQueue`` + ``SceneGeometry`` + ``ActionConditionedDiT``."""

    def __init__(
        self,
        geometry: SceneGeometry,
        model: ActionConditionedDiT,
        vae: SDVAE,
        *,
        queue: ActionQueue | None = None,
        context_frames: int = 4,
        num_inference_steps: int = 8,
        seed: int = 42,
        width: int = 512,
        height: int = 512,
    ) -> None:
        self.geometry = geometry
        self.model = model.eval()
        self.vae = vae
        self.queue = queue if queue is not None else ActionQueue()
        self.pose = CameraPose()
        self.context_buffer = LatentContextBuffer(context_frames=context_frames)
        self.num_inference_steps = num_inference_steps
        self.seed = seed
        self.width = width
        self.height = height
        self._last_ack_ms: float | None = None

    def submit_action(self, action: str, seq: int, t: float = 0.0) -> dict[str, Any]:
        """Submit a contract DataChannel action message and measure ack latency."""
        msg = json.dumps({"type": "action", "action": action, "seq": seq, "t": t})
        t0 = time.perf_counter()
        raw_ack = _action_ack(self.queue, msg)
        ack_ms = (time.perf_counter() - t0) * 1000.0
        if raw_ack is None:
            raise RuntimeError(f"Action message rejected as non-action payload: {msg}")
        ack = json.loads(raw_ack)
        self._last_ack_ms = ack_ms
        return {"ack": ack, "action_ack_ms": ack_ms}

    def _encode_rendered(self, rendered_rgb: np.ndarray) -> torch.Tensor:
        resized = Image.fromarray(rendered_rgb).resize(
            (REFINE_FRAME_SIZE, REFINE_FRAME_SIZE), Image.Resampling.BILINEAR
        )
        pixels = np.asarray(resized, dtype=np.float32) / 127.5 - 1.0
        frame_tensor = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0)
        return self.vae.encode(frame_tensor)[0]

    def step(self) -> dict[str, Any]:
        """Advance one world tick: pop action, render, detect holes, and refine if needed."""
        t_step_start = time.perf_counter()
        action = self.queue.next() or "NONE"
        if action not in ACTION_TO_INDEX:
            raise ValueError(f"Unknown canonical action {action!r}")
        action_index = ACTION_TO_INDEX[action]
        self.pose.apply(action)
        if action == "RESET":
            self.context_buffer.clear()

        t_render_start = time.perf_counter()
        rendered = self.geometry.render(self.pose, self.width, self.height)
        render_ms = (time.perf_counter() - t_render_start) * 1000.0

        pixel_mask = pixel_hole_mask(rendered)
        latent_mask = latent_hole_mask(pixel_mask, latent_size=self.model.config.latent_size)

        t_enc_start = time.perf_counter()
        observed_latent = self._encode_rendered(rendered)
        vae_encode_ms = (time.perf_counter() - t_enc_start) * 1000.0

        self.context_buffer.push(observed_latent)
        context = self.context_buffer.get_context()

        dit_refine_ms = 0.0
        vae_decode_ms = 0.0
        filled = False
        generated_label = NO_HOLE_LABEL
        refined_latent = observed_latent
        composed = rendered.copy()

        if pixel_mask.any():
            latent_mask_tensor = torch.from_numpy(np.ascontiguousarray(latent_mask))
            refine_out = refine_latents(
                self.model,
                context,
                action_index,
                latent_mask_tensor,
                observed_latent=observed_latent,
                renderer_metadata={
                    "source": "models.dit.action_loop",
                    "action": action,
                    "action_index": action_index,
                    "pose": [self.pose.x, self.pose.y, self.pose.z, self.pose.yaw_degrees],
                },
                num_inference_steps=self.num_inference_steps,
                seed=self.seed,
            )
            dit_refine_ms = float(refine_out["elapsed_ms"])
            refined_latent = refine_out["refined_latent"]

            t_dec_start = time.perf_counter()
            decoded = decode_refined_frame(refined_latent, self.vae, hole_mask=latent_mask_tensor)
            frame_chw = decoded["frame"].detach().cpu().clamp(-1.0, 1.0)
            frame_u8 = (
                ((frame_chw + 1.0) * 127.5).round().to(torch.uint8).permute(1, 2, 0).numpy()
            )
            refined_resized = np.asarray(
                Image.fromarray(frame_u8).resize((self.width, self.height), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
            vae_decode_ms = (time.perf_counter() - t_dec_start) * 1000.0

            composed[pixel_mask] = refined_resized[pixel_mask]
            filled = True
            generated_label = GENERATED_REGION_LABEL

        total_step_ms = (time.perf_counter() - t_step_start) * 1000.0
        return {
            "action": action,
            "action_index": action_index,
            "action_ack_ms": self._last_ack_ms,
            "render_ms": render_ms,
            "vae_encode_ms": vae_encode_ms,
            "dit_refine_ms": dit_refine_ms,
            "vae_decode_ms": vae_decode_ms,
            "total_step_ms": total_step_ms,
            "filled": filled,
            "hole_fraction": float(pixel_mask.mean()),
            "latent_hole_cells": int(latent_mask.sum()),
            "context_shape": tuple(context.shape),
            "frame_shape": tuple(composed.shape),
            "generated_label": generated_label,
            "frame": composed,
            "pixel_mask": pixel_mask,
            "refined_latent": refined_latent,
            "context": context,
        }


def run_local_loop_smoke(
    checkpoint_path: Path,
    image_path: Path,
    *,
    device: str = "auto",
    num_inference_steps: int = 8,
    seed: int = 42,
    save_preview: Path | None = None,
) -> dict[str, Any]:
    """Run a local live-loop smoke test: initial frame, TURN_LEFT fill, and turn swap check."""
    model, meta = load_checkpoint(checkpoint_path, device=device)
    vae = SDVAE(device=device)
    geometry = build_scene_from_image(image_path)
    loop = ActionConditionedLoop(
        geometry,
        model,
        vae,
        num_inference_steps=num_inference_steps,
        seed=seed,
    )

    step0 = loop.step()  # Initial NONE frame at yaw=0
    ack_left = loop.submit_action("TURN_LEFT", seq=1, t=100.0)
    step_left = loop.step()

    # Check action-swap sensitivity on the exact same context + hole through DiT.
    swap = verify_action_conditioning(
        model,
        step_left["context"],
        timestep=50,
        action_a=ACTION_TO_INDEX["TURN_LEFT"],
        action_b=ACTION_TO_INDEX["TURN_RIGHT"],
    )

    ack_reset = loop.submit_action("RESET", seq=2, t=200.0)
    _ = loop.step()
    ack_right = loop.submit_action("TURN_RIGHT", seq=3, t=300.0)
    step_right = loop.step()

    if save_preview is not None:
        save_preview.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(step_left["frame"]).save(save_preview)

    return {
        "checkpoint": str(checkpoint_path),
        "checkpoint_step": meta["step"],
        "device": str(next(model.parameters()).device),
        "image_path": str(image_path),
        "step0": step0,
        "ack_left": ack_left,
        "step_left": step_left,
        "ack_reset": ack_reset,
        "ack_right": ack_right,
        "step_right": step_right,
        "action_swap": swap,
        "preview_path": str(save_preview) if save_preview is not None else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run live ActionQueue + SceneGeometry + DiT hole-refinement smoke test."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models/checkpoints/dit_hm3d_smoke.pt"),
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=Path("dataset/raw/hm3d/ep_1001/frames/000000.png"),
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-preview", type=Path, default=None)
    args = parser.parse_args(argv)

    summary = run_local_loop_smoke(
        args.checkpoint,
        args.image,
        device=args.device,
        num_inference_steps=args.steps,
        seed=args.seed,
        save_preview=args.save_preview,
    )

    s0 = summary["step0"]
    sl = summary["step_left"]
    sr = summary["step_right"]
    sw = summary["action_swap"]

    print(
        f"Checkpoint: {summary['checkpoint']} (step={summary['checkpoint_step']}, "
        f"device={summary['device']})"
    )
    print(f"Scene source image: {summary['image_path']}")
    print(
        f"Step 0 ({s0['action']} idx={s0['action_index']}): "
        f"hole_fraction={s0['hole_fraction']:.3f}, filled={s0['filled']}, "
        f"render={s0['render_ms']:.2f}ms"
    )
    print(
        f"Action ack (TURN_LEFT): accepted={summary['ack_left']['ack']['accepted']}, "
        f"ack_latency={summary['ack_left']['action_ack_ms']:.4f}ms"
    )
    print(
        f"Step 1 ({sl['action']} idx={sl['action_index']}): "
        f"context={sl['context_shape']}, frame={sl['frame_shape']}, "
        f"hole_fraction={sl['hole_fraction']:.3f}, latent_cells={sl['latent_hole_cells']}, "
        f"filled={sl['filled']}"
    )
    print(
        f"  Timings: render={sl['render_ms']:.2f}ms, vae_encode={sl['vae_encode_ms']:.2f}ms, "
        f"dit_refine={sl['dit_refine_ms']:.2f}ms, vae_decode={sl['vae_decode_ms']:.2f}ms, "
        f"total_step={sl['total_step_ms']:.2f}ms"
    )
    print(
        f"Step 2 ({sr['action']} idx={sr['action_index']}): "
        f"ack_latency={summary['ack_right']['action_ack_ms']:.4f}ms, "
        f"hole_fraction={sr['hole_fraction']:.3f}, filled={sr['filled']}, "
        f"dit_refine={sr['dit_refine_ms']:.2f}ms, total_step={sr['total_step_ms']:.2f}ms"
    )
    print(
        f"Action swap on same context (3 vs 4): max_abs_diff={sw['max_abs_diff']:.6f}, "
        f"l2_diff={sw['l2_diff']:.6f}"
    )
    if summary["preview_path"] is not None:
        print(f"Saved preview: {summary['preview_path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
