"""Unit, parameter-use, and cross-module tests for models.dit.refine."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from models.dit.checkpoint import load_checkpoint
from models.dit.model import ActionConditionedDiT, DiTConfig
from models.dit.refine import (
    GENERATED_REGION_LABEL,
    decode_refined_frame,
    downsample_hole_mask,
    hole_mask_from_render_frame,
    refine_latents,
)
from models.dit.smoke import DEFAULT_NUM_TIMESTEPS
from models.dit.train import train_dit
from models.vae.latent_io import save_latents
from models.vae.sdvae import SDVAE
from training.dataset import ContextWindowDataset, EpisodeLatents


def _write_synthetic_episode(path: Path, num_frames: int = 8, seed: int = 5) -> Path:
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


def test_mask_alignment_from_512_128_and_render_frame() -> None:
    mask_512 = torch.zeros((512, 512), dtype=torch.bool)
    mask_512[:, 480:] = True
    aligned_512 = downsample_hole_mask(mask_512, latent_size=16)
    assert aligned_512.shape == (1, 1, 16, 16)
    assert aligned_512.dtype == torch.bool
    assert not aligned_512[0, 0, :, :15].any()
    assert aligned_512[0, 0, :, 15].all()

    mask_128 = torch.zeros((2, 128, 128), dtype=torch.bool)
    mask_128[0, 0:8, 0:8] = True
    aligned_128 = downsample_hole_mask(mask_128, latent_size=16)
    assert aligned_128.shape == (2, 1, 16, 16)
    assert aligned_128[0, 0, 0, 0].item() is True
    assert not aligned_128[1].any()

    frame_512 = np.full((512, 512, 3), 180, dtype=np.uint8)
    frame_512[:, :32] = np.array((12, 13, 14), dtype=np.uint8)
    from_frame = hole_mask_from_render_frame(frame_512, latent_size=16)
    assert from_frame.shape == (16, 16)
    assert from_frame[:, 0].all()
    assert not from_frame[:, 1:].any()


def test_hole_only_changes_and_deterministic_checkpoint_reload(tmp_path: Path) -> None:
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
        checkpoint_name="refine_test.pt",
    )
    ckpt_path = Path(str(summary["checkpoint_path"]))
    model_a, _ = load_checkpoint(ckpt_path, device="cpu")
    model_b, _ = load_checkpoint(ckpt_path, device="cpu")

    ep = EpisodeLatents(npz_path)
    sample = ContextWindowDataset([ep], context=4)[0]
    context = sample["context"]
    observed = sample["target"]

    hole_mask = torch.zeros((16, 16), dtype=torch.bool)
    hole_mask[:, 12:] = True

    res_a = refine_latents(
        model_a,
        context,
        3,
        hole_mask,
        observed_latent=observed,
        renderer_metadata={"camera_yaw": 30.0},
        num_inference_steps=4,
        seed=123,
    )
    res_b = refine_latents(
        model_b,
        context,
        3,
        hole_mask,
        observed_latent=observed,
        renderer_metadata={"camera_yaw": 30.0},
        num_inference_steps=4,
        seed=123,
    )

    refined = res_a["refined_latent"]
    assert refined.shape == (4, 16, 16)
    assert torch.equal(refined, res_b["refined_latent"])
    assert res_a["generated_label"] == GENERATED_REGION_LABEL
    assert res_a["renderer_metadata"]["generated_label"] == GENERATED_REGION_LABEL
    assert res_a["hole_fraction"] == pytest.approx(0.25)

    # Outside the hole must be preserved verbatim.
    outside_diff = (refined[:, ~hole_mask] - observed[:, ~hole_mask]).abs().max().item()
    assert outside_diff == 0.0

    # Inside the hole must be synthesized (different from observed).
    inside_diff = (refined[:, hole_mask] - observed[:, hole_mask]).abs().mean().item()
    assert inside_diff > 0.0


def test_refinement_parameter_use_and_invalid_inputs(tmp_path: Path) -> None:
    npz_path = _write_synthetic_episode(tmp_path / "ep_1002.npz")
    summary = train_dit(
        [npz_path],
        steps=2,
        batch_size=2,
        seed=7,
        device="cpu",
        hidden_dim=32,
        depth=1,
        num_heads=4,
        out_dir=tmp_path / "ckpt",
        checkpoint_name="params.pt",
    )
    model, _ = load_checkpoint(Path(str(summary["checkpoint_path"])), device="cpu")

    ctx = torch.randn(1, 4, 4, 16, 16)
    obs = torch.randn(1, 4, 16, 16)
    hole = torch.ones((16, 16), dtype=torch.bool)

    r_act3 = refine_latents(model, ctx, 3, hole, observed_latent=obs, num_inference_steps=3, seed=9)
    r_act4 = refine_latents(model, ctx, 4, hole, observed_latent=obs, num_inference_steps=3, seed=9)
    r_seed = refine_latents(model, ctx, 3, hole, observed_latent=obs, num_inference_steps=3, seed=99)
    assert not torch.allclose(r_act3["refined_latent"], r_act4["refined_latent"])
    assert not torch.allclose(r_act3["refined_latent"], r_seed["refined_latent"])

    with pytest.raises(ValueError, match="dtype torch.bool"):
        refine_latents(model, ctx, 3, torch.ones((16, 16), dtype=torch.float32))

    with pytest.raises(ValueError, match="integer square multiple"):
        downsample_hole_mask(torch.zeros((100, 100), dtype=torch.bool), latent_size=16)

    with pytest.raises(ValueError, match="action indices must be in 0..7"):
        refine_latents(model, ctx, 8, hole, observed_latent=obs)


def test_cross_module_refine_and_sdvae_decode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    npz_path = _write_synthetic_episode(tmp_path / "ep_1003.npz")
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
        checkpoint_name="cross_refine.pt",
    )
    model, _ = load_checkpoint(Path(str(summary["checkpoint_path"])), device="cpu")
    ep = EpisodeLatents(npz_path)
    sample = ContextWindowDataset([ep], context=4)[0]

    hole_512 = torch.zeros((512, 512), dtype=torch.bool)
    hole_512[:, 256:] = True
    refined = refine_latents(
        model,
        sample["context"],
        4,
        hole_512,
        observed_latent=sample["target"],
        num_inference_steps=2,
        seed=42,
    )

    class _FakeAE:
        def to(self, _device: torch.device) -> _FakeAE:
            return self

        def eval(self) -> _FakeAE:
            return self

        def decode(self, z: torch.Tensor) -> SimpleNamespace:
            return SimpleNamespace(sample=torch.zeros((z.shape[0], 3, 128, 128), dtype=z.dtype))

    monkeypatch.setattr(
        "models.vae.sdvae.AutoencoderKL.from_pretrained",
        lambda *_args, **_kwargs: _FakeAE(),
    )
    vae = SDVAE(device="cpu")
    decoded = decode_refined_frame(
        refined["refined_latent"],
        vae,
        hole_mask=refined["hole_mask"],
    )
    assert decoded["frame"].shape == (3, 128, 128)
    assert decoded["generated_pixel_mask"].shape == (128, 128)
    assert decoded["generated_pixel_mask"][:, 64:].all()
    assert not decoded["generated_pixel_mask"][:, :64].any()
    assert decoded["generated_label"] == GENERATED_REGION_LABEL


def test_num_inference_steps_controls_denoising_loop_and_metadata(tmp_path: Path) -> None:
    """Changing num_inference_steps must run that exact DDIM loop count and schedule."""
    npz_path = _write_synthetic_episode(tmp_path / "ep_1004.npz")
    summary = train_dit(
        [npz_path],
        steps=2,
        batch_size=2,
        seed=11,
        device="cpu",
        hidden_dim=32,
        depth=1,
        num_heads=4,
        out_dir=tmp_path / "ckpt",
        checkpoint_name="steps_param.pt",
    )
    model, _ = load_checkpoint(Path(str(summary["checkpoint_path"])), device="cpu")
    ctx = torch.randn(1, 4, 4, 16, 16)
    obs = torch.randn(1, 4, 16, 16)
    hole = torch.ones((16, 16), dtype=torch.bool)

    recorded_timesteps: list[int] = []
    orig_forward = model.forward

    def _recording_forward(*args, **kwargs):
        recorded_timesteps.append(int(kwargs["timestep"][0].item()))
        return orig_forward(*args, **kwargs)

    model.forward = _recording_forward  # type: ignore[method-assign]

    outputs_by_steps: dict[int, torch.Tensor] = {}
    for steps in (1, 2, 4, 8):
        recorded_timesteps.clear()
        res = refine_latents(
            model,
            ctx,
            3,
            hole,
            observed_latent=obs,
            num_inference_steps=steps,
            seed=42,
        )
        expected_schedule = torch.linspace(
            DEFAULT_NUM_TIMESTEPS - 1,
            0,
            steps=steps,
            dtype=torch.int64,
        ).tolist()
        assert recorded_timesteps == expected_schedule
        assert len(recorded_timesteps) == steps
        assert res["renderer_metadata"]["num_inference_steps"] == steps
        outputs_by_steps[steps] = res["refined_latent"]

    assert not torch.allclose(outputs_by_steps[8], outputs_by_steps[2])
    assert not torch.allclose(outputs_by_steps[8], outputs_by_steps[4])


def test_library_default_steps_match_eval_and_backend_default() -> None:
    torch.manual_seed(0)
    model = ActionConditionedDiT(
        DiTConfig(
            hidden_dim=32,
            depth=1,
            num_heads=4,
            mlp_ratio=2.0,
            context_frames=4,
        )
    ).eval()
    ctx = torch.randn(1, 4, 4, 16, 16)
    obs = torch.randn(1, 4, 16, 16)
    hole = torch.ones((16, 16), dtype=torch.bool)

    res = refine_latents(model, ctx, 3, hole, observed_latent=obs, seed=5)

    assert res["renderer_metadata"]["num_inference_steps"] == 8
    assert res["renderer_metadata"]["sampler"] == "ddim"


def test_consistency_sampler_from_model_metadata_and_overrides() -> None:
    torch.manual_seed(0)
    model = ActionConditionedDiT(
        DiTConfig(
            hidden_dim=32,
            depth=1,
            num_heads=4,
            mlp_ratio=2.0,
            context_frames=4,
        )
    ).eval()
    recorded_timesteps: list[int] = []
    orig_forward = model.forward

    def _recording_forward(*args, **kwargs):
        recorded_timesteps.append(int(kwargs["timestep"][0].item()))
        return orig_forward(*args, **kwargs)

    model.forward = _recording_forward  # type: ignore[method-assign]
    ctx = torch.randn(4, 4, 16, 16)
    obs = torch.randn(4, 16, 16)
    hole = torch.zeros((16, 16), dtype=torch.bool)
    hole[:, 12:] = True

    r_ddim = refine_latents(
        model, ctx, 3, hole, observed_latent=obs, num_inference_steps=4, seed=42
    )
    assert recorded_timesteps == torch.linspace(
        DEFAULT_NUM_TIMESTEPS - 1, 0, steps=4, dtype=torch.int64
    ).tolist()
    assert r_ddim["renderer_metadata"]["sampler"] == "ddim"
    assert "sigma_data" not in r_ddim["renderer_metadata"]

    model.refinement_sampler = "consistency"
    model.consistency_sigma_data = 0.7
    recorded_timesteps.clear()
    r_cons = refine_latents(
        model, ctx, 3, hole, observed_latent=obs, num_inference_steps=4, seed=42
    )
    assert recorded_timesteps == torch.linspace(
        DEFAULT_NUM_TIMESTEPS - 1, 0, steps=4, dtype=torch.int64
    ).tolist()
    assert r_cons["renderer_metadata"]["sampler"] == "consistency"
    assert r_cons["renderer_metadata"]["sigma_data"] == pytest.approx(0.7)
    assert r_cons["renderer_metadata"]["num_inference_steps"] == 4
    assert r_cons["renderer_metadata"]["history_noise_std"] == 0.0
    assert torch.equal(r_cons["refined_latent"][:, ~hole], obs[:, ~hole])
    assert not torch.allclose(r_cons["refined_latent"], r_ddim["refined_latent"])

    r_cons_repeat = refine_latents(
        model, ctx, 3, hole, observed_latent=obs, num_inference_steps=4, seed=42
    )
    assert torch.equal(r_cons["refined_latent"], r_cons_repeat["refined_latent"])
    r_other_seed = refine_latents(
        model, ctx, 3, hole, observed_latent=obs, num_inference_steps=4, seed=43
    )
    assert not torch.allclose(r_cons["refined_latent"], r_other_seed["refined_latent"])
    r_other_action = refine_latents(
        model, ctx, 4, hole, observed_latent=obs, num_inference_steps=4, seed=42
    )
    assert not torch.allclose(
        r_cons["refined_latent"], r_other_action["refined_latent"]
    )
    r_sigma = refine_latents(
        model,
        ctx,
        3,
        hole,
        observed_latent=obs,
        num_inference_steps=4,
        seed=42,
        sigma_data=0.5,
    )
    assert r_sigma["renderer_metadata"]["sigma_data"] == pytest.approx(0.5)
    assert not torch.allclose(r_cons["refined_latent"], r_sigma["refined_latent"])
    r_noise = refine_latents(
        model,
        ctx,
        3,
        hole,
        observed_latent=obs,
        num_inference_steps=4,
        seed=42,
        history_noise_std=0.25,
    )
    assert r_noise["renderer_metadata"]["history_noise_std"] == pytest.approx(0.25)
    assert torch.equal(r_noise["refined_latent"][:, ~hole], obs[:, ~hole])
    assert not torch.allclose(r_cons["refined_latent"], r_noise["refined_latent"])

    # Explicit sampler overrides checkpoint metadata and reproduces DDIM exactly.
    r_override = refine_latents(
        model,
        ctx,
        3,
        hole,
        observed_latent=obs,
        num_inference_steps=4,
        seed=42,
        sampler="ddim",
    )
    assert r_override["renderer_metadata"]["sampler"] == "ddim"
    assert "sigma_data" not in r_override["renderer_metadata"]
    assert torch.equal(r_override["refined_latent"], r_ddim["refined_latent"])

    with pytest.raises(ValueError, match="sampler"):
        refine_latents(
            model, ctx, 3, hole, observed_latent=obs, sampler="euler"
        )
    with pytest.raises(ValueError, match="sigma_data"):
        refine_latents(
            model, ctx, 3, hole, observed_latent=obs, sigma_data=0.0
        )
    with pytest.raises(ValueError, match="sigma_data"):
        refine_latents(
            model, ctx, 3, hole, observed_latent=obs, sigma_data=float("nan")
        )
    with pytest.raises(TypeError, match="sigma_data"):
        refine_latents(
            model, ctx, 3, hole, observed_latent=obs, sigma_data=True
        )

    # Batched context stays supported.
    torch.manual_seed(1)
    ctx_b = torch.randn(2, 4, 4, 16, 16)
    obs_b = torch.randn(2, 4, 16, 16)
    batched = refine_latents(
        model,
        ctx_b,
        torch.tensor([3, 4], dtype=torch.int64),
        hole,
        observed_latent=obs_b,
        num_inference_steps=2,
        seed=7,
    )
    assert batched["refined_latent"].shape == (2, 4, 16, 16)
    assert torch.equal(batched["refined_latent"][:, :, ~hole], obs_b[:, :, ~hole])

    # Explicit consistency on a legacy plain model without metadata works too.
    plain = ActionConditionedDiT(
        DiTConfig(
            hidden_dim=32,
            depth=1,
            num_heads=4,
            mlp_ratio=2.0,
            context_frames=4,
        )
    ).eval()
    r_plain_cons = refine_latents(
        plain,
        ctx,
        3,
        hole,
        observed_latent=obs,
        num_inference_steps=3,
        seed=42,
        sampler="consistency",
    )
    assert r_plain_cons["renderer_metadata"]["sampler"] == "consistency"
    assert r_plain_cons["renderer_metadata"]["num_inference_steps"] == 3
