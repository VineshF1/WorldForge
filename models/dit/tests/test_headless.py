"""Tests for models.dit.headless (pairing, fixed-seed determinism, observed-only)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

import backend.app.refinement as refinement_module
from backend.app.refinement import (
    MODEL_UNAVAILABLE_LABEL,
    HoleRefiner,
    RefinementPairingError,
)
from models.dit.headless import (
    DEFAULT_HEADLESS_NUM_INFERENCE_STEPS,
    OBSERVED_ONLY_LABEL,
    OFFICIAL_STUDENT_NUM_INFERENCE_STEPS,
    HeadlessRefinementAdapter,
    refine_action_sequence,
    stable_refinement_metadata,
)
from models.dit.model import ActionConditionedDiT, DiTConfig
from models.dit.refine import GENERATED_REGION_LABEL
from models.dit.smoke import DEFAULT_NUM_TIMESTEPS
from models.dit.train import train_dit
from models.dit.train_consistency import distill_consistency
from models.vae.latent_io import save_latents

SCENE_ID = "d" * 32


class _FakeSDVAE:
    def __init__(self) -> None:
        self.encode_calls = 0
        self.decode_calls = 0

    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        self.encode_calls += 1
        b = frames.shape[0]
        return frames[:, :1].repeat(1, 4, 1, 1)[:, :, ::8, ::8].reshape(b, 4, 16, 16)

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        self.decode_calls += 1
        return torch.nn.functional.interpolate(
            latents[:, :3], size=(128, 128), mode="nearest"
        ).clamp(-1.0, 1.0)


def _synthetic_frame_with_right_hole(size: int = 64, shift: int = 0) -> np.ndarray:
    frame = np.zeros((size, size, 3), dtype=np.uint8)
    ys, xs = np.mgrid[0:size, 0:size]
    observed = xs < size // 2
    frame[..., 0] = np.where(observed, (90 + xs + shift) % 250, 12)
    frame[..., 1] = np.where(observed, (45 + ys + shift) % 250, 13)
    frame[..., 2] = np.where(observed, 175, 14)
    return frame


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


def _write_synthetic_scene(root: Path, scene_id: str = SCENE_ID) -> Path:
    scene_dir = root / scene_id / "scene"
    scene_dir.mkdir(parents=True)
    xs = np.linspace(-1.05, 1.05, 12, dtype=np.float32)
    ys = np.linspace(-1.05, 1.05, 12, dtype=np.float32)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    zz = np.full_like(xx, -2.0, dtype=np.float32)
    positions = np.stack((xx, yy, zz), axis=-1).reshape(-1, 3).astype(np.float32)
    normals = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (positions.shape[0], 1))
    uvs = np.stack(((xx + 1.05) / 2.1, (yy + 1.05) / 2.1), axis=-1).reshape(-1, 2).astype(
        np.float32
    )
    (scene_dir / "mesh.bin").write_bytes(
        positions.tobytes() + normals.tobytes() + uvs.tobytes()
    )
    tex = np.full((8, 8, 3), 160, dtype=np.uint8)
    Image.fromarray(tex, mode="RGB").save(scene_dir / "texture.png")
    (scene_dir / "scene.json").write_text(
        json.dumps(
            {
                "scene_id": scene_id,
                "representation": "layered_mesh",
                "ready": True,
                "mesh": {"vertices": int(positions.shape[0])},
                "camera": {"vertical_fov_degrees": 60.0, "grid": [12, 12]},
            }
        ),
        encoding="utf-8",
    )
    return root


def _patch_fake_vae(monkeypatch: pytest.MonkeyPatch) -> None:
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


def test_paired_student_teacher_and_mispaired_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Student+4/auto->consistency and teacher+8->ddim succeed; mis-paired raises."""
    _patch_fake_vae(monkeypatch)
    monkeypatch.setattr(refinement_module, "_ENGINE_CACHE", {})

    ep_path = _write_synthetic_episode(tmp_path / "ep_1001.npz", seed=1)
    teacher_ckpt = Path(
        str(
            train_dit(
                [ep_path],
                steps=2,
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
                steps=2,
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

    frame = _synthetic_frame_with_right_hole()
    student_adapter = HeadlessRefinementAdapter(
        checkpoint_path=student_ckpt,
        device="cpu",
        num_inference_steps=OFFICIAL_STUDENT_NUM_INFERENCE_STEPS,
        history_noise_std=0.0,
        sampler="auto",
        seed=42,
    )
    assert DEFAULT_HEADLESS_NUM_INFERENCE_STEPS == 8
    student_adapter.preload()
    student_out = student_adapter.refine(frame, "TURN_LEFT")
    assert student_out.metadata["sampler"] == "consistency"
    assert student_out.metadata["num_inference_steps"] == 4
    assert student_out.metadata["history_noise_std"] == 0.0
    assert student_out.metadata["generated"]["filled"] is True
    assert student_out.metadata["generated"]["label"] == GENERATED_REGION_LABEL
    assert np.array_equal(
        student_out.frame[~student_out.pixel_hole_mask],
        frame[~student_out.pixel_hole_mask],
    )

    teacher_adapter = HeadlessRefinementAdapter(
        checkpoint_path=teacher_ckpt,
        device="cpu",
        num_inference_steps=DEFAULT_HEADLESS_NUM_INFERENCE_STEPS,
        history_noise_std=0.0,
        sampler="auto",
        seed=42,
    )
    teacher_out = teacher_adapter.refine(frame, 3)
    assert teacher_out.metadata["sampler"] == "ddim"
    assert teacher_out.metadata["num_inference_steps"] == 8

    # Mis-paired student+default 8 and teacher+4 are rejected through RefinementPairingError.
    with pytest.raises(RefinementPairingError, match="requires num_inference_steps=4"):
        HeadlessRefinementAdapter(
            checkpoint_path=student_ckpt,
            device="cpu",
            num_inference_steps=8,
            sampler="auto",
        ).refine(frame, "TURN_LEFT")

    with pytest.raises(RefinementPairingError, match="cannot use num_inference_steps=4"):
        HeadlessRefinementAdapter(
            checkpoint_path=teacher_ckpt,
            device="cpu",
            num_inference_steps=4,
            sampler="auto",
        ).refine(frame, "TURN_LEFT")


def test_fixed_seed_sequence_determinism_and_parameter_use(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same seed/actions produce identical frames/metadata (excluding timings); params reach model."""
    torch.manual_seed(0)
    model = ActionConditionedDiT(
        DiTConfig(hidden_dim=32, depth=1, num_heads=4, mlp_ratio=2.0, context_frames=4)
    ).eval()
    model.refinement_sampler = "consistency"
    model.consistency_sigma_data = 0.7

    recorded_timesteps: list[int] = []
    recorded_contexts: list[torch.Tensor] = []
    orig_forward = model.forward

    def _recording_forward(context, action, **kwargs):
        recorded_timesteps.append(int(kwargs["timestep"][0].item()))
        recorded_contexts.append(context.detach().clone())
        return orig_forward(context, action, **kwargs)

    model.forward = _recording_forward  # type: ignore[method-assign]
    fake_vae = _FakeSDVAE()

    seq = [
        (_synthetic_frame_with_right_hole(shift=0), "TURN_LEFT"),
        (_synthetic_frame_with_right_hole(shift=5), 1),
        (_synthetic_frame_with_right_hole(shift=10), 4),
    ]

    adapter_a = HeadlessRefinementAdapter(
        model=model,
        vae=fake_vae,
        num_inference_steps=4,
        history_noise_std=0.0,
        sampler="auto",
        seed=42,
    )
    adapter_b = HeadlessRefinementAdapter(
        model=model,
        vae=fake_vae,
        num_inference_steps=4,
        history_noise_std=0.0,
        sampler="auto",
        seed=42,
    )

    out_a = refine_action_sequence(adapter_a, seq, seed=42)
    timesteps_run_a = list(recorded_timesteps)
    recorded_timesteps.clear()
    recorded_contexts.clear()
    out_b = refine_action_sequence(adapter_b, seq, seed=42)

    assert timesteps_run_a == (
        torch.linspace(DEFAULT_NUM_TIMESTEPS - 1, 0, steps=4, dtype=torch.int64).tolist()
        * len(seq)
    )
    for res_a, res_b in zip(out_a, out_b):
        assert np.array_equal(res_a.frame, res_b.frame)
        assert np.array_equal(res_a.generated_mask, res_b.generated_mask)
        assert stable_refinement_metadata(res_a.metadata) == stable_refinement_metadata(
            res_b.metadata
        )

    # Seed parameter reaches refinement and alters generated hole output.
    out_other_seed = refine_action_sequence(adapter_a, seq, seed=99)
    assert not np.array_equal(out_a[0].frame, out_other_seed[0].frame)

    # Nonzero history_noise_std reaches the model's conditioning context while observed pixels stay verbatim.
    recorded_contexts.clear()
    clean_ctx_adapter = HeadlessRefinementAdapter(
        model=model,
        vae=fake_vae,
        num_inference_steps=4,
        history_noise_std=0.0,
        sampler="consistency",
        seed=42,
    )
    clean_ctx_adapter.refine(seq[0][0], "TURN_LEFT")
    clean_ctx = recorded_contexts[0].clone()

    recorded_contexts.clear()
    noisy_ctx_adapter = HeadlessRefinementAdapter(
        model=model,
        vae=fake_vae,
        num_inference_steps=4,
        history_noise_std=0.3,
        sampler="consistency",
        seed=42,
    )
    noisy_res = noisy_ctx_adapter.refine(seq[0][0], "TURN_LEFT")
    noisy_ctx = recorded_contexts[0].clone()

    assert not torch.allclose(noisy_ctx, clean_ctx)
    assert noisy_res.metadata["history_noise_std"] == pytest.approx(0.3)
    assert np.array_equal(
        noisy_res.frame[~noisy_res.pixel_hole_mask],
        seq[0][0][~noisy_res.pixel_hole_mask],
    )

    # Teacher step count override (8 vs 6) reaches DDIM schedule length.
    model.refinement_sampler = "ddim"
    recorded_timesteps.clear()
    ddim_adapter = HeadlessRefinementAdapter(
        model=model,
        vae=fake_vae,
        num_inference_steps=8,
        sampler="ddim",
        seed=42,
    )
    ddim_adapter.refine(seq[0][0], "TURN_LEFT")
    assert len(recorded_timesteps) == 8


def test_injected_refiner_config_and_metadata_are_authoritative() -> None:
    """An injected refiner's config drives adapter.config and refine metadata."""
    torch.manual_seed(0)
    model = ActionConditionedDiT(
        DiTConfig(hidden_dim=32, depth=1, num_heads=4, mlp_ratio=2.0, context_frames=4)
    ).eval()
    model.refinement_sampler = "consistency"
    model.consistency_sigma_data = 0.7
    refiner = HoleRefiner(
        model=model,
        vae=_FakeSDVAE(),
        num_inference_steps=4,
        history_noise_std=0.3,
        sampler="auto",
        seed=7,
    )

    adapter = HeadlessRefinementAdapter(refiner=refiner, seed=11)
    config = adapter.config
    assert config.num_inference_steps == 4
    assert config.history_noise_std == pytest.approx(0.3)
    assert config.sampler == "auto"
    assert config.seed == 11
    assert config.refine is True

    result = adapter.refine(_synthetic_frame_with_right_hole(), "TURN_LEFT")
    assert result.metadata["num_inference_steps"] == 4
    assert result.metadata["sampler"] == "consistency"
    assert result.metadata["history_noise_std"] == pytest.approx(0.3)
    assert result.metadata["seed"] == 11
    assert refiner.seed == 11


def test_observed_only_mode_and_missing_checkpoint_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """refine=False never runs DiT/HoleRefiner; missing checkpoint returns labelled fallback."""
    monkeypatch.setattr(
        refinement_module,
        "HoleRefiner",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("observed-only mode must not instantiate HoleRefiner")
        ),
    )

    obs_adapter = HeadlessRefinementAdapter(refine=False, seed=17)
    obs_adapter.preload()
    frame = _synthetic_frame_with_right_hole()
    obs_res = obs_adapter.refine(frame, "TURN_LEFT")
    assert np.array_equal(obs_res.frame, frame)
    assert not obs_res.generated_mask.any()
    assert obs_res.metadata["generated"]["label"] == OBSERVED_ONLY_LABEL
    assert obs_res.metadata["generated"]["reason"] == "observed_only"
    assert obs_res.metadata["generated"]["filled"] is False
    assert obs_res.metadata["num_inference_steps"] is None
    assert obs_res.metadata["refine_ms"] is None
    assert obs_res.metadata["sampler"] is None
    assert obs_res.metadata["refine"] is False

    monkeypatch.undo()
    missing_adapter = HeadlessRefinementAdapter(
        checkpoint_path=tmp_path / "does_not_exist.pt",
        num_inference_steps=8,
        refine=True,
        seed=42,
    )
    fallback_res = missing_adapter.refine(frame, "TURN_LEFT")
    assert np.array_equal(fallback_res.frame, frame)
    assert fallback_res.metadata["generated"]["filled"] is False
    assert fallback_res.metadata["generated"]["reason"] == "model_unavailable"
    assert fallback_res.metadata["generated"]["label"] == MODEL_UNAVAILABLE_LABEL

    # Invalid actions, seeds, and booleans are rejected loudly without touching DiT.
    with pytest.raises(ValueError, match="canonical index"):
        obs_adapter.refine(frame, 8)
    with pytest.raises(ValueError, match="canonical index"):
        obs_adapter.refine(frame, -1)
    with pytest.raises(TypeError, match="seed"):
        HeadlessRefinementAdapter(seed=True)  # type: ignore[arg-type]


def test_worldforge_env_integration_with_headless_adapter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """WorldForgeEnv accepts HeadlessRefinementAdapter and stays zero-reward with no physics."""
    pytest.importorskip("gymnasium")
    from backend.app.agent_api import WorldForgeEnv

    _patch_fake_vae(monkeypatch)
    monkeypatch.setattr(refinement_module, "_ENGINE_CACHE", {})
    scene_root = _write_synthetic_scene(tmp_path / "uploads")

    ep_path = _write_synthetic_episode(tmp_path / "ep_1001.npz", seed=9)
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

    adapter = HeadlessRefinementAdapter(
        checkpoint_path=student_ckpt,
        device="cpu",
        num_inference_steps=4,
        history_noise_std=0.0,
        sampler="auto",
        seed=42,
    )
    env = WorldForgeEnv(
        SCENE_ID,
        uploads_dir=scene_root,
        width=64,
        height=64,
        refine=True,
        refiner=adapter,
        seed=42,
    )
    env.reset(seed=42)
    obs_left, reward, terminated, truncated, info_left = env.step(3)
    assert reward == 0.0
    assert terminated is False
    assert truncated is False
    assert info_left["sampler"] == "consistency"
    assert info_left["num_inference_steps"] == 4
    assert info_left["seed"] == 42

    # PICK_OBJECT emits an imagined label only with reward 0.0 and no physics mutation.
    _, pick_reward, _, _, pick_info = env.step(5)
    assert pick_reward == 0.0
    assert pick_info["imagined_picks"] == 1
    assert pick_info["label"] is not None

    # Seed change through env.reset propagates into adapter and alters refined hole pixels.
    env.reset(seed=99)
    obs_left_seed99, _, _, _, info_seed99 = env.step(3)
    assert info_seed99["seed"] == 99
    if info_left["generated"]["filled"]:
        assert not np.array_equal(obs_left, obs_left_seed99)
    env.close()
