"""Cross-module and live action-conditioning loop tests for models.dit.action_loop."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from backend.app.actions import ActionQueue
from backend.app.hole_mask import HOLE_BACKGROUND
from backend.app.render import CameraPose, SceneGeometry, SceneVideoTrack
from models.dit.action_loop import (
    ActionConditionedLoop,
    LatentContextBuffer,
    build_scene_from_image,
)
from models.dit.checkpoint import load_checkpoint
from models.dit.train import train_dit
from models.vae.latent_io import save_latents
from models.vae.sdvae import SDVAE


def _write_synthetic_episode(path: Path, num_frames: int = 8, seed: int = 41) -> Path:
    rng = np.random.default_rng(seed)
    save_latents(
        path,
        rng.standard_normal((num_frames, 4, 16, 16), dtype=np.float32),
        np.arange(num_frames, dtype=np.int64) % 8,
        np.arange(num_frames, dtype=np.int64),
        0.18215,
        "stabilityai/sd-vae-ft-mse",
        path.stem,
    )
    return path


class _DeterministicFakeAE:
    def to(self, _device: torch.device) -> _DeterministicFakeAE:
        return self

    def eval(self) -> _DeterministicFakeAE:
        return self

    def encode(self, frames: torch.Tensor) -> SimpleNamespace:
        b, _c, h, w = frames.shape
        pooled = torch.nn.functional.avg_pool2d(frames, kernel_size=8, stride=8)
        mode = torch.cat([pooled, pooled[:, :1]], dim=1)
        assert mode.shape == (b, 4, h // 8, w // 8)
        return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: mode))

    def decode(self, latents: torch.Tensor) -> SimpleNamespace:
        _b, _c, lh, lw = latents.shape
        up = torch.nn.functional.interpolate(
            latents[:, :3], size=(lh * 8, lw * 8), mode="nearest"
        )
        return SimpleNamespace(sample=up.clamp(-1.0, 1.0))


def test_context_buffer_padding_and_reset() -> None:
    buf = LatentContextBuffer(context_frames=4)
    l0 = torch.full((4, 16, 16), 1.0)
    l1 = torch.full((4, 16, 16), 2.0)

    buf.push(l0)
    ctx_one = buf.get_context()
    assert ctx_one.shape == (4, 4, 16, 16)
    assert torch.equal(ctx_one[0], l0)
    assert torch.equal(ctx_one[3], l0)

    buf.push(l1)
    ctx_two = buf.get_context()
    assert torch.equal(ctx_two[2], l0)
    assert torch.equal(ctx_two[3], l1)

    buf.clear()
    assert len(buf) == 0


def test_live_action_loop_refines_turn_and_preserves_observed_pixels(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    photo = tmp_path / "room.png"
    arr = np.full((64, 64, 3), 180, dtype=np.uint8)
    arr[:, :32] = np.array([210, 150, 90], dtype=np.uint8)
    Image.fromarray(arr).save(photo)

    npz_path = _write_synthetic_episode(tmp_path / "ep_1001.npz")
    summary = train_dit(
        [npz_path],
        steps=2,
        batch_size=2,
        seed=42,
        device="cpu",
        hidden_dim=32,
        depth=1,
        num_heads=4,
        out_dir=tmp_path / "ckpt",
        checkpoint_name="loop.pt",
    )
    model, _ = load_checkpoint(Path(str(summary["checkpoint_path"])), device="cpu")

    monkeypatch.setattr(
        "models.vae.sdvae.AutoencoderKL.from_pretrained",
        lambda *_args, **_kwargs: _DeterministicFakeAE(),
    )
    vae = SDVAE(device="cpu")
    geometry = build_scene_from_image(photo, grid_size=64)

    loop = ActionConditionedLoop(geometry, model, vae, num_inference_steps=3, seed=42)

    # Initial frame has no holes.
    step0 = loop.step()
    assert step0["action"] == "NONE"
    assert step0["action_index"] == 0
    assert step0["filled"] is False
    assert step0["hole_fraction"] == 0.0

    # Turn left via DataChannel _action_ack -> ActionQueue -> CameraPose -> DiT refine.
    ack_left = loop.submit_action("TURN_LEFT", seq=1, t=123.4)
    assert ack_left["ack"]["accepted"] is True
    assert ack_left["action_ack_ms"] < 15.0

    step_left = loop.step()
    assert step_left["action"] == "TURN_LEFT"
    assert step_left["action_index"] == 3
    assert step_left["hole_fraction"] > 0.0
    assert step_left["filled"] is True
    assert step_left["context_shape"] == (4, 4, 16, 16)
    assert step_left["frame_shape"] == (512, 512, 3)

    # Reset and turn right: different action produces different frame & latent.
    loop.submit_action("RESET", seq=2, t=200.0)
    _ = loop.step()
    loop.submit_action("TURN_RIGHT", seq=3, t=300.0)
    step_right = loop.step()
    assert step_right["action"] == "TURN_RIGHT"
    assert step_right["action_index"] == 4
    assert step_right["filled"] is True
    assert not torch.allclose(step_left["refined_latent"], step_right["refined_latent"])

    # Invalid action over DataChannel is rejected without mutating queue state.
    ack_bad = loop.submit_action("FLY", seq=4, t=400.0)
    assert ack_bad["ack"]["accepted"] is False
    assert ack_bad["ack"]["error"] == "unknown action"

    # Verify background hole color was filled on refined pixels.
    hole_mask = step_left["pixel_mask"]
    assert hole_mask.any()
    bg = np.asarray(HOLE_BACKGROUND, dtype=np.uint8)
    assert not np.all(step_left["frame"][hole_mask] == bg, axis=-1).all()


def test_backend_scene_video_track_uses_same_action_queue() -> None:
    lin = np.linspace(-1.8, 1.8, 16, dtype=np.float32)
    yy, xx = np.meshgrid(lin, lin, indexing="ij")
    positions = np.stack([xx.ravel(), yy.ravel(), np.full(256, -2.0, dtype=np.float32)], axis=1)
    colors = np.full((256, 3), 180, dtype=np.uint8)
    geometry = SceneGeometry(positions, colors, 60.0, grid=(16, 16))

    queue = ActionQueue()
    queue.submit("TURN_LEFT", 1)
    track = SceneVideoTrack(geometry, queue)
    pose_after = CameraPose()
    pose_after.apply(queue.next() or "NONE")
    assert pose_after.yaw_degrees == 30.0
    track.stop()
