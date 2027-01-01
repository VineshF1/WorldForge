"""Week 4 Day 24 tests: observed-pane separation, non-leakage, and RESET isolation."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

import backend.app.refinement as refinement_module
from backend.app.actions import ActionQueue
from backend.app.hole_mask import HOLE_BACKGROUND, pixel_hole_mask
from backend.app.refinement import (
    MODEL_UNAVAILABLE_LABEL,
    NO_HOLE_LABEL,
    REFINEMENT_FAILED_LABEL,
    HoleRefiner,
)
from backend.app.render import CameraPose, SceneGeometry
from models.dit.action_loop import ActionConditionedLoop
from models.dit.checkpoint import load_checkpoint
from models.dit.headless import (
    OBSERVED_ONLY_LABEL,
    OFFICIAL_STUDENT_NUM_INFERENCE_STEPS,
    HeadlessRefinementAdapter,
)
from models.dit.refine import GENERATED_REGION_LABEL
from models.dit.train import train_dit
from models.dit.train_consistency import distill_consistency
from models.vae.latent_io import save_latents
from models.vae.sdvae import SDVAE

SCENE_ID = "f" * 32


def _write_synthetic_episode(path: Path, num_frames: int = 8, seed: int = 7) -> Path:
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


def _write_synthetic_scene(root: Path, scene_id: str = SCENE_ID) -> Path:
    scene_dir = root / scene_id / "scene"
    scene_dir.mkdir(parents=True)
    extent = 1.6
    grid_n = 96
    xs = np.linspace(-extent, extent, grid_n, dtype=np.float32)
    ys = np.linspace(-extent, extent, grid_n, dtype=np.float32)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    zz = np.full_like(xx, -2.0, dtype=np.float32)
    positions = np.stack((xx, yy, zz), axis=-1).reshape(-1, 3).astype(np.float32)
    normals = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (positions.shape[0], 1))
    uvs = np.stack(
        ((xx + extent) / (2.0 * extent), (yy + extent) / (2.0 * extent)), axis=-1
    ).reshape(-1, 2).astype(np.float32)
    (scene_dir / "mesh.bin").write_bytes(
        positions.tobytes() + normals.tobytes() + uvs.tobytes()
    )
    tex = np.full((8, 8, 3), 175, dtype=np.uint8)
    Image.fromarray(tex, mode="RGB").save(scene_dir / "texture.png")
    (scene_dir / "scene.json").write_text(
        json.dumps(
            {
                "scene_id": scene_id,
                "representation": "layered_mesh",
                "ready": True,
                "mesh": {"vertices": int(positions.shape[0])},
                "camera": {"vertical_fov_degrees": 60.0, "grid": [grid_n, grid_n]},
            }
        ),
        encoding="utf-8",
    )
    return root


def _patch_fake_ae(monkeypatch: pytest.MonkeyPatch) -> None:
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


def _train_paired_student(tmp_path: Path, seed: int = 42) -> Path:
    ep_path = _write_synthetic_episode(tmp_path / "ep_1001.npz", seed=seed)
    teacher_ckpt = Path(
        str(
            train_dit(
                [ep_path],
                steps=1,
                batch_size=2,
                seed=seed,
                device="cpu",
                hidden_dim=32,
                depth=1,
                num_heads=4,
                out_dir=tmp_path / "teacher",
                checkpoint_name="dit_hm3d.pt",
            )["checkpoint_path"]
        )
    )
    return Path(
        str(
            distill_consistency(
                teacher_ckpt,
                [ep_path],
                steps=1,
                batch_size=2,
                lr=1e-3,
                seed=seed,
                n_timesteps=3,
                device="cpu",
                out_dir=tmp_path / "student",
                checkpoint_name="dit_hm3d_cd.pt",
            )["checkpoint_path"]
        )
    )


def test_observed_only_equals_unrefined_geometry_across_poses(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """refine=False matches raw SceneGeometry.render across poses with zero generated pixels."""
    pytest.importorskip("gymnasium")
    from backend.app.agent_api import WorldForgeEnv

    monkeypatch.setattr(
        refinement_module,
        "HoleRefiner",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("observed-only mode must never instantiate HoleRefiner")
        ),
    )

    scene_root = _write_synthetic_scene(tmp_path / "uploads")
    geometry = SceneGeometry.load(scene_root / SCENE_ID / "scene")
    adapter = HeadlessRefinementAdapter(refine=False, seed=42)
    env = WorldForgeEnv(
        SCENE_ID,
        uploads_dir=scene_root,
        width=64,
        height=64,
        refine=False,
        seed=42,
    )

    try:
        scripted = [
            (3, "TURN_LEFT"),
            (1, "MOVE_FORWARD"),
            (5, "PICK_OBJECT"),
            (0, "NONE"),
            (7, "RESET"),
            (4, "TURN_RIGHT"),
            (2, "MOVE_BACKWARD"),
            (6, "STOP"),
        ]
        pose = CameraPose()
        obs0, info0 = env.reset(seed=42)
        raw0 = geometry.render(pose, 64, 64)
        assert np.array_equal(obs0, raw0)
        assert info0["generated"]["filled"] is False
        assert info0["generated"]["reason"] == "observed_only"
        assert info0["generated"]["label"] == OBSERVED_ONLY_LABEL

        bg = np.asarray(HOLE_BACKGROUND, dtype=np.uint8)
        saw_hole_pose = False
        for action_idx, action_name in scripted:
            pose.apply(action_name)
            raw = geometry.render(pose, 64, 64)
            obs_env, reward, _term, _trunc, info_env = env.step(action_idx)
            obs_adapter = adapter.refine(raw, action_idx)

            assert reward == 0.0
            assert np.array_equal(obs_env, raw)
            assert np.array_equal(obs_adapter.frame, raw)
            assert not obs_adapter.generated_mask.any()
            assert obs_adapter.metadata["generated"]["label"] == OBSERVED_ONLY_LABEL
            assert info_env["generated"]["label"] == OBSERVED_ONLY_LABEL
            assert info_env["generated"]["filled"] is False
            assert info_env["generated"]["reason"] == "observed_only"
            assert info_env["num_inference_steps"] is None
            assert info_env["sampler"] is None
            assert info_env["refine_ms"] is None

            holes = pixel_hole_mask(raw)
            if holes.any():
                saw_hole_pose = True
                assert np.all(obs_env[holes] == bg, axis=-1).all()
                assert np.all(obs_adapter.frame[holes] == bg, axis=-1).all()

        assert saw_hole_pose
    finally:
        env.close()


def test_paired_student_preserves_observed_pixels_and_truthful_labels(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Official paired student (steps=4, auto->consistency, noise=0.0) fills only holes."""
    _patch_fake_ae(monkeypatch)
    monkeypatch.setattr(refinement_module, "_ENGINE_CACHE", {})
    scene_root = _write_synthetic_scene(tmp_path / "uploads")
    geometry = SceneGeometry.load(scene_root / SCENE_ID / "scene")
    student_ckpt = _train_paired_student(tmp_path, seed=42)

    adapter = HeadlessRefinementAdapter(
        checkpoint_path=student_ckpt,
        device="cpu",
        num_inference_steps=OFFICIAL_STUDENT_NUM_INFERENCE_STEPS,
        history_noise_std=0.0,
        sampler="auto",
        seed=42,
        refine=True,
    )
    adapter.preload()

    # Pose 0 has no holes -> mask_empty preserves raw frame verbatim.
    raw_origin = geometry.render(CameraPose(), 64, 64)
    res_origin = adapter.refine(raw_origin, "NONE")
    assert np.array_equal(res_origin.frame, raw_origin)
    assert res_origin.metadata["generated"]["reason"] == "mask_empty"
    assert res_origin.metadata["generated"]["label"] == NO_HOLE_LABEL
    assert res_origin.metadata["generated"]["filled"] is False

    # Turn pose exposes holes -> consistency student fills only holes.
    turn_pose = CameraPose()
    turn_pose.apply("TURN_LEFT")
    raw_turn = geometry.render(turn_pose, 64, 64)
    res_turn = adapter.refine(raw_turn, "TURN_LEFT")
    holes = res_turn.pixel_hole_mask
    assert holes.any()
    assert np.array_equal(res_turn.generated_mask, holes)
    assert np.array_equal(res_turn.frame[~holes], raw_turn[~holes])
    assert not np.array_equal(res_turn.frame[holes], raw_turn[holes])
    assert res_turn.metadata["sampler"] == "consistency"
    assert res_turn.metadata["num_inference_steps"] == 4
    assert res_turn.metadata["history_noise_std"] == 0.0
    assert res_turn.metadata["generated"]["filled"] is True
    assert res_turn.metadata["generated"]["reason"] == "refined"
    assert res_turn.metadata["generated"]["label"] == GENERATED_REGION_LABEL

    # Unfilled missing-checkpoint and failure fallbacks preserve raw_turn verbatim.
    missing = HeadlessRefinementAdapter(
        checkpoint_path=tmp_path / "missing_student.pt",
        num_inference_steps=8,
        refine=True,
        seed=42,
    )
    res_missing = missing.refine(raw_turn, "TURN_LEFT")
    assert np.array_equal(res_missing.frame, raw_turn)
    assert res_missing.metadata["generated"]["reason"] == "model_unavailable"
    assert res_missing.metadata["generated"]["label"] == MODEL_UNAVAILABLE_LABEL
    assert res_missing.metadata["generated"]["filled"] is False

    failing_refiner = HoleRefiner(
        checkpoint_path=student_ckpt,
        device="cpu",
        num_inference_steps=4,
        sampler="auto",
        seed=42,
    )
    res_failed = failing_refiner.failure_result(raw_turn, "TURN_LEFT", "synthetic fault")
    assert np.array_equal(res_failed.frame, raw_turn)
    assert res_failed.metadata["generated"]["reason"] == "refinement_failed"
    assert res_failed.metadata["generated"]["label"] == REFINEMENT_FAILED_LABEL
    assert res_failed.metadata["generated"]["filled"] is False


def test_generated_holes_never_feed_back_into_geometry_or_context_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Generated hole latents/pixels stay output-only across consecutive turns and RESET."""
    _patch_fake_ae(monkeypatch)
    student_ckpt = _train_paired_student(tmp_path, seed=42)
    model, meta = load_checkpoint(student_ckpt, device="cpu")
    assert meta["sampler"] == "consistency"
    assert model.refinement_sampler == "consistency"

    scene_root = _write_synthetic_scene(tmp_path / "uploads")
    geometry = SceneGeometry.load(scene_root / SCENE_ID / "scene")
    positions_before = geometry.positions.copy()
    colors_before = geometry.colors.copy()
    vae = SDVAE(device="cpu")

    loop = ActionConditionedLoop(
        geometry,
        model,
        vae,
        queue=ActionQueue(),
        num_inference_steps=4,
        seed=42,
        width=64,
        height=64,
    )

    observed_latents: list[torch.Tensor] = []
    refined_latents: list[torch.Tensor] = []
    expected_pose = CameraPose()

    for seq, action in enumerate(("NONE", "TURN_LEFT", "MOVE_FORWARD", "TURN_LEFT"), start=1):
        loop.submit_action(action, seq=seq, t=float(seq))
        expected_pose.apply(action)
        raw_expected = geometry.render(expected_pose, 64, 64)
        obs_lat_expected = loop._encode_rendered(raw_expected)

        step_out = loop.step()
        observed_latents.append(obs_lat_expected)
        refined_latents.append(step_out["refined_latent"].detach().clone())

        # Geometry and observed pixels are untouched; context buffer holds observed latents only.
        assert np.array_equal(geometry.positions, positions_before)
        assert np.array_equal(geometry.colors, colors_before)
        assert np.array_equal(geometry.render(expected_pose, 64, 64), raw_expected)
        assert torch.equal(step_out["context"][-1], obs_lat_expected)
        if step_out["filled"]:
            assert not torch.equal(step_out["refined_latent"], obs_lat_expected)
            holes = step_out["pixel_mask"]
            assert np.array_equal(step_out["frame"][~holes], raw_expected[~holes])

    # None of the previously generated hole latents appear anywhere in step 4's history window.
    final_ctx = loop.context_buffer.get_context()
    for prev_obs, prev_ref in zip(observed_latents, refined_latents):
        if not torch.equal(prev_ref, prev_obs):
            for slot in range(final_ctx.shape[0]):
                assert not torch.allclose(final_ctx[slot], prev_ref)

    # RESET clears context_buffer before pushing the post-RESET observed frame.
    loop.submit_action("RESET", seq=99, t=99.0)
    expected_pose.apply("RESET")
    raw_reset = geometry.render(expected_pose, 64, 64)
    obs_reset = loop._encode_rendered(raw_reset)
    reset_out = loop.step()
    assert len(loop.context_buffer) == 1
    for slot in range(reset_out["context"].shape[0]):
        assert torch.equal(reset_out["context"][slot], obs_reset)


def test_worldforge_env_isolation_and_reset_clears_refined_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Refined WorldForgeEnv never mutates observed-only env and RESET clears cached fills."""
    pytest.importorskip("gymnasium")
    from backend.app.agent_api import WorldForgeEnv

    _patch_fake_ae(monkeypatch)
    monkeypatch.setattr(refinement_module, "_ENGINE_CACHE", {})
    scene_root = _write_synthetic_scene(tmp_path / "uploads")
    student_ckpt = _train_paired_student(tmp_path, seed=42)

    seen_refiner_inputs: list[np.ndarray] = []

    class _SpyStudentRefiner(HoleRefiner):
        def refine(self, rendered_rgb, action, *, pixel_mask=None):
            seen_refiner_inputs.append(rendered_rgb.copy())
            return super().refine(rendered_rgb, action, pixel_mask=pixel_mask)

    spy_refiner = _SpyStudentRefiner(
        checkpoint_path=student_ckpt,
        device="cpu",
        num_inference_steps=4,
        history_noise_std=0.0,
        sampler="auto",
        seed=42,
    )
    env_refined = WorldForgeEnv(
        SCENE_ID,
        uploads_dir=scene_root,
        width=64,
        height=64,
        refine=True,
        refiner=spy_refiner,
        seed=42,
    )
    env_observed = WorldForgeEnv(
        SCENE_ID,
        uploads_dir=scene_root,
        width=64,
        height=64,
        refine=False,
        seed=42,
    )

    try:
        obs_ref0, _ = env_refined.reset(seed=42)
        obs_raw0, _ = env_observed.reset(seed=42)
        assert np.array_equal(obs_ref0, obs_raw0)

        # Turn + move on both envs: observed env must stay raw; refiner must see only raw frames.
        for action_idx in (3, 1):
            obs_ref, _, _, _, info_ref = env_refined.step(action_idx)
            obs_raw, _, _, _, info_raw = env_observed.step(action_idx)
            holes = pixel_hole_mask(obs_raw)
            assert holes.any()
            assert info_ref["generated"]["filled"] is True
            assert info_ref["sampler"] == "consistency"
            assert info_ref["num_inference_steps"] == 4
            assert info_raw["generated"]["filled"] is False
            assert info_raw["generated"]["label"] == OBSERVED_ONLY_LABEL
            assert np.array_equal(seen_refiner_inputs[-1], obs_raw)
            assert np.array_equal(obs_ref[~holes], obs_raw[~holes])
            assert not np.array_equal(obs_ref[holes], obs_raw[holes])

        pre_reset_keys = set(env_refined._refinement_cache.keys())
        pre_reset_turn_keys = {k for k in pre_reset_keys if k[4] != "RESET"}
        assert len(pre_reset_turn_keys) == 2
        pre_reset_calls = len(seen_refiner_inputs)

        # RESET action clears pre-RESET refined fills so repeating TURN_LEFT recomputes cleanly.
        env_refined.step(7)
        env_observed.step(7)
        assert not (pre_reset_turn_keys & set(env_refined._refinement_cache.keys()))
        assert set(env_refined._refinement_cache.keys()) == {(0.0, 0.0, 0.0, 0.0, "RESET")}

        obs_ref_after, _, _, _, _ = env_refined.step(3)
        obs_raw_after, _, _, _, _ = env_observed.step(3)
        assert len(seen_refiner_inputs) == pre_reset_calls + 2
        assert np.array_equal(obs_raw_after, env_observed.geometry.render(env_observed.camera_pose, 64, 64))
        assert not np.array_equal(obs_ref_after, obs_raw_after)

        # env.reset() also clears turn/move refinement cache and restores raw origin pose.
        obs_reset_again, info_reset_again = env_refined.reset(seed=42)
        assert set(env_refined._refinement_cache.keys()) == {(0.0, 0.0, 0.0, 0.0, "RESET")}
        assert info_reset_again["generated"]["filled"] is False
        assert np.array_equal(obs_reset_again, obs_raw0)
    finally:
        env_refined.close()
        env_observed.close()
