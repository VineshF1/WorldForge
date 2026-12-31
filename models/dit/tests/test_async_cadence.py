"""Week 4 Day 23 tests: 30 FPS async refinement cadence, stale cache, labels, and sync parity."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

import backend.app.refinement as refinement_module
from backend.app.actions import ActionQueue
from backend.app.refinement import (
    MODEL_UNAVAILABLE_LABEL,
    NO_HOLE_LABEL,
    PENDING_LABEL,
    REFINEMENT_FAILED_LABEL,
    HoleRefiner,
)
from backend.app.render import CameraPose, SceneGeometry, SceneVideoTrack
from models.dit.headless import (
    OBSERVED_ONLY_LABEL,
    HeadlessRefinementAdapter,
    refine_action_sequence,
    stable_refinement_metadata,
)
from models.dit.model import ActionConditionedDiT, DiTConfig
from models.dit.refine import GENERATED_REGION_LABEL
from models.dit.train import train_dit
from models.dit.train_consistency import distill_consistency
from models.vae.latent_io import save_latents


class _FakeSDVAE:
    def __init__(self, *, gate: threading.Event | None = None, started: threading.Event | None = None) -> None:
        self.gate = gate
        self.started = started
        self.encode_calls = 0
        self.decode_calls = 0

    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        self.encode_calls += 1
        b = frames.shape[0]
        return frames[:, :1].repeat(1, 4, 1, 1)[:, :, ::8, ::8].reshape(b, 4, 16, 16)

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        self.decode_calls += 1
        if self.started is not None:
            self.started.set()
        if self.gate is not None:
            assert self.gate.wait(timeout=15.0)
        return torch.nn.functional.interpolate(
            latents[:, :3], size=(128, 128), mode="nearest"
        ).clamp(-1.0, 1.0)


def _plane_geometry(n: int = 32, extent: float = 1.4, depth: float = -2.0) -> SceneGeometry:
    lin = np.linspace(-extent, extent, n, dtype=np.float32)
    yy, xx = np.meshgrid(lin, lin, indexing="ij")
    positions = np.stack(
        [xx.ravel(), yy.ravel(), np.full(n * n, depth, dtype=np.float32)], axis=1
    )
    colors = np.tile(np.array([210, 170, 130], dtype=np.uint8), (n * n, 1))
    return SceneGeometry(positions, colors, 60.0, grid=(n, n))


def _write_synthetic_episode(path: Path, num_frames: int = 8, seed: int = 3) -> Path:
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


def _tiny_consistency_model() -> ActionConditionedDiT:
    torch.manual_seed(0)
    model = ActionConditionedDiT(
        DiTConfig(hidden_dim=32, depth=1, num_heads=4, mlp_ratio=2.0, context_frames=4)
    ).eval()
    model.refinement_sampler = "consistency"
    model.consistency_sigma_data = 0.7
    return model


def test_geometry_runs_30fps_while_slow_refiner_blocks_and_coalesces_stale_poses() -> None:
    """At 30 FPS, geometry never blocks on DiT, stale poses never overwrite newer ones, and labels stay truthful."""
    model = _tiny_consistency_model()
    pose1_started = threading.Event()
    pose1_release = threading.Event()

    class _CountingGatedRefiner(HoleRefiner):
        def __init__(self) -> None:
            super().__init__(
                model=model,
                vae=_FakeSDVAE(),
                num_inference_steps=4,
                history_noise_std=0.0,
                sampler="auto",
                seed=42,
            )
            self.refined_actions: list[str] = []

        def refine(self, rendered_rgb, action, *, pixel_mask=None):
            self.refined_actions.append(action)
            if len(self.refined_actions) == 1:
                pose1_started.set()
                assert pose1_release.wait(timeout=15.0)
            return super().refine(rendered_rgb, action, pixel_mask=pixel_mask)

    refiner = _CountingGatedRefiner()
    geometry = _plane_geometry()
    queue = ActionQueue()
    track = SceneVideoTrack(geometry, queue, width=64, height=64, fps=30, refiner=refiner)
    messages: list[dict[str, object]] = []
    track.set_frame_callback(messages.append)

    try:
        # Frame 0 at origin pose has empty hole mask -> truthful NO_HOLE_LABEL.
        asyncio.run(track.recv())
        assert track.last_metadata is not None
        assert track.last_metadata["generated"]["reason"] == "mask_empty"
        assert track.last_metadata["generated"]["label"] == NO_HOLE_LABEL
        assert track.last_metadata["generated"]["filled"] is False

        # Submit TURN_LEFT (pose1): 30 FPS recv returns immediately with PENDING_LABEL while worker blocks.
        queue.submit("TURN_LEFT", 1)
        t0 = time.perf_counter()
        asyncio.run(track.recv())
        step1_wall = time.perf_counter() - t0
        assert step1_wall < 1.0
        assert pose1_started.wait(timeout=15.0)
        assert track.camera_pose.yaw_degrees == pytest.approx(30.0)
        assert track.last_metadata["generated"]["reason"] == "refining"
        assert track.last_metadata["generated"]["label"] == PENDING_LABEL
        assert track.last_metadata["generated"]["filled"] is False

        # Advance across two more 30 FPS ticks (MOVE_FORWARD -> TURN_LEFT) while pose1 is still blocked.
        queue.submit("MOVE_FORWARD", 2)
        asyncio.run(track.recv())
        queue.submit("TURN_LEFT", 3)
        asyncio.run(track.recv())
        assert track.camera_pose.yaw_degrees == pytest.approx(60.0)
        assert track.camera_pose.z < 0.0
        assert track.last_metadata["action"] == "TURN_LEFT"
        assert track.last_metadata["generated"]["reason"] == "refining"
        assert track.last_metadata["generated"]["label"] == PENDING_LABEL

        # Release pose1 worker: it finishes pose1, then runs only coalesced pose3 (skipping stale pose2).
        pose1_release.set()
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            asyncio.run(track.recv())
            if track.last_metadata["generated"]["reason"] == "refined":
                break
            time.sleep(0.02)

        assert len(refiner.refined_actions) == 2
        result = track.last_refinement
        assert result is not None
        assert result.metadata["action"] == "TURN_LEFT"
        assert result.metadata["generated"]["reason"] == "refined"
        assert result.metadata["generated"]["label"] == GENERATED_REGION_LABEL
        assert result.metadata["generated"]["filled"] is True
        assert result.metadata["num_inference_steps"] == 4
        assert result.metadata["sampler"] == "consistency"

        # Observed pixels for pose3 match raw geometry verbatim; hole pixels match generated_mask.
        raw_pose3 = geometry.render(track.camera_pose, 64, 64)
        holes = result.pixel_hole_mask
        assert holes.any()
        assert np.array_equal(result.generated_mask, holes)
        assert np.array_equal(result.frame[~holes], raw_pose3[~holes])
        assert not np.array_equal(result.frame[holes], raw_pose3[holes])
        assert int(np.count_nonzero(result.generated_mask)) == int(np.count_nonzero(holes))

        # RESET clears refinement state and restores clean origin pose.
        assert len(track._completed_results) == 2
        queue.submit("RESET", 4)
        asyncio.run(track.recv())
        assert track.camera_pose.position == pytest.approx((0.0, 0.0, 0.0))
        assert track.camera_pose.yaw_degrees == pytest.approx(0.0)
        assert track._completed_results == {}
        assert track._pending_job is None
        assert track.last_metadata["generated"]["reason"] == "mask_empty"
    finally:
        pose1_release.set()
        track.stop()


def test_async_worker_failure_label_and_recovery_to_newer_pose(tmp_path: Path) -> None:
    """A worker failure stays truthfully labelled on that pose without wedging newer poses."""
    model = _tiny_consistency_model()
    ckpt = tmp_path / "unused.pt"
    ckpt.write_bytes(b"unused")

    class _FlakyOnceRefiner(HoleRefiner):
        def __init__(self) -> None:
            super().__init__(
                model=model,
                vae=_FakeSDVAE(),
                num_inference_steps=4,
                sampler="auto",
                seed=42,
            )
            self.attempts = 0

        def refine(self, rendered_rgb, action, *, pixel_mask=None):
            self.attempts += 1
            if self.attempts == 1:
                raise RuntimeError("transient GPU fault")
            return super().refine(rendered_rgb, action, pixel_mask=pixel_mask)

    refiner = _FlakyOnceRefiner()
    geometry = _plane_geometry()
    queue = ActionQueue()
    track = SceneVideoTrack(geometry, queue, width=64, height=64, fps=30, refiner=refiner)

    try:
        queue.submit("TURN_LEFT", 1)
        asyncio.run(track.recv())
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            asyncio.run(track.recv())
            if track.last_metadata["generated"]["reason"] == "refinement_failed":
                break
            time.sleep(0.01)

        assert track.last_metadata["generated"]["reason"] == "refinement_failed"
        assert track.last_metadata["generated"]["label"] == REFINEMENT_FAILED_LABEL
        assert track.last_metadata["generated"]["filled"] is False

        # Newer pose recovers and refines normally (second TURN_LEFT keeps holes visible).
        queue.submit("TURN_LEFT", 2)
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            asyncio.run(track.recv())
            if track.last_metadata["generated"]["reason"] == "refined":
                break
            time.sleep(0.01)

        assert track.last_metadata["action"] == "TURN_LEFT"
        assert track.last_metadata["generated"]["reason"] == "refined"
        assert track.last_metadata["generated"]["filled"] is True
        assert refiner.attempts == 2
    finally:
        track.stop()


def test_sync_headless_determinism_vs_observed_only_and_missing_ckpt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sync paired student is deterministic excluding timings; observed-only emits zero generated pixels."""
    class _FakeAE:
        def to(self, _device: torch.device) -> _FakeAE:
            return self

        def eval(self) -> _FakeAE:
            return self

        def encode(self, x: torch.Tensor) -> SimpleNamespace:
            latent = torch.nn.functional.interpolate(
                x, size=(16, 16), mode="bilinear", align_corners=False
            )
            latent = torch.cat([latent, latent[:, :1]], dim=1)
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: latent))

        def decode(self, z: torch.Tensor) -> SimpleNamespace:
            up = torch.nn.functional.interpolate(z[:, :3], size=(128, 128), mode="nearest")
            return SimpleNamespace(sample=up.clamp(-1.0, 1.0))

    monkeypatch.setattr(
        "models.vae.sdvae.AutoencoderKL.from_pretrained",
        lambda *_args, **_kwargs: _FakeAE(),
    )
    monkeypatch.setattr(refinement_module, "_ENGINE_CACHE", {})

    ep_path = _write_synthetic_episode(tmp_path / "ep_1001.npz", seed=5)
    teacher_ckpt = Path(
        str(
            train_dit(
                [ep_path],
                steps=1,
                batch_size=2,
                seed=42,
                device="cpu",
                hidden_dim=32,
                depth=1,
                num_heads=4,
                out_dir=tmp_path / "teacher",
                checkpoint_name="dit_hm3d.pt",
            )["checkpoint_path"]
        )
    )
    student_ckpt = Path(
        str(
            distill_consistency(
                teacher_ckpt,
                [ep_path],
                steps=1,
                batch_size=2,
                lr=1e-3,
                seed=42,
                n_timesteps=3,
                device="cpu",
                out_dir=tmp_path / "student",
                checkpoint_name="dit_hm3d_cd.pt",
            )["checkpoint_path"]
        )
    )

    geometry = _plane_geometry()
    pose = CameraPose()
    frames_and_actions = []
    for action_name in ("TURN_LEFT", "MOVE_FORWARD", "TURN_LEFT"):
        pose.apply(action_name)
        frames_and_actions.append((geometry.render(pose, 64, 64), action_name))

    sync_a = HeadlessRefinementAdapter(
        checkpoint_path=student_ckpt,
        device="cpu",
        num_inference_steps=4,
        history_noise_std=0.0,
        sampler="auto",
        seed=42,
        refine=True,
    )
    sync_b = HeadlessRefinementAdapter(
        checkpoint_path=student_ckpt,
        device="cpu",
        num_inference_steps=4,
        history_noise_std=0.0,
        sampler="auto",
        seed=42,
        refine=True,
    )
    seq_a = refine_action_sequence(sync_a, frames_and_actions, seed=42)
    seq_b = refine_action_sequence(sync_b, frames_and_actions, seed=42)

    for res_a, res_b, (raw_frame, _act) in zip(seq_a, seq_b, frames_and_actions):
        assert np.array_equal(res_a.frame, res_b.frame)
        assert np.array_equal(res_a.generated_mask, res_b.generated_mask)
        assert stable_refinement_metadata(res_a.metadata) == stable_refinement_metadata(
            res_b.metadata
        )
        assert res_a.metadata["num_inference_steps"] == 4
        assert res_a.metadata["sampler"] == "consistency"
        assert res_a.metadata["refine_ms"] >= 0.0
        assert res_a.metadata["elapsed_ms"] >= 0.0
        assert np.array_equal(
            res_a.frame[~res_a.pixel_hole_mask],
            raw_frame[~res_a.pixel_hole_mask],
        )

    # Observed-only never loads weights or generates pixels.
    obs_only = HeadlessRefinementAdapter(refine=False, seed=42)
    seq_obs = refine_action_sequence(obs_only, frames_and_actions, seed=42)
    for res_obs, (raw_frame, _act) in zip(seq_obs, frames_and_actions):
        assert np.array_equal(res_obs.frame, raw_frame)
        assert not res_obs.generated_mask.any()
        assert res_obs.metadata["generated"]["label"] == OBSERVED_ONLY_LABEL
        assert res_obs.metadata["generated"]["reason"] == "observed_only"
        assert res_obs.metadata["generated"]["filled"] is False

    # Absent checkpoint fallback returns observed frame cleanly with labelled metadata.
    missing = HeadlessRefinementAdapter(
        checkpoint_path=tmp_path / "missing.pt",
        num_inference_steps=8,
        refine=True,
        seed=42,
    )
    res_missing = missing.refine(frames_and_actions[0][0], "TURN_LEFT")
    assert np.array_equal(res_missing.frame, frames_and_actions[0][0])
    assert res_missing.metadata["generated"]["reason"] == "model_unavailable"
    assert res_missing.metadata["generated"]["label"] == MODEL_UNAVAILABLE_LABEL
    assert res_missing.metadata["generated"]["filled"] is False

    # Also verify WorldForgeEnv observed-only emits zero generated pixels if gymnasium is available.
    if pytest.importorskip("gymnasium"):
        from backend.app.agent_api import WorldForgeEnv

        scene_dir = tmp_path / "uploads" / ("e" * 32) / "scene"
        scene_dir.mkdir(parents=True)
        positions = np.array(
            [[-1.0, -1.0, -2.0], [1.0, -1.0, -2.0], [-1.0, 1.0, -2.0], [1.0, 1.0, -2.0]],
            dtype=np.float32,
        )
        normals = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (4, 1))
        uvs = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32)
        (scene_dir / "mesh.bin").write_bytes(
            positions.tobytes() + normals.tobytes() + uvs.tobytes()
        )
        Image.new("RGB", (8, 8), (160, 160, 160)).save(scene_dir / "texture.png")
        (scene_dir / "scene.json").write_text(
            json.dumps(
                {
                    "scene_id": "e" * 32,
                    "representation": "layered_mesh",
                    "ready": True,
                    "mesh": {"vertices": 4},
                    "camera": {"vertical_fov_degrees": 60.0, "grid": [2, 2]},
                }
            ),
            encoding="utf-8",
        )
        env = WorldForgeEnv(
            "e" * 32,
            uploads_dir=tmp_path / "uploads",
            width=64,
            height=64,
            refine=False,
            seed=42,
        )
        env.reset(seed=42)
        _obs, reward, _term, _trunc, info = env.step(3)
        assert reward == 0.0
        assert info["generated"]["filled"] is False
        assert info["generated"]["reason"] == "observed_only"
        assert info["generated"]["label"] == OBSERVED_ONLY_LABEL
        env.close()
