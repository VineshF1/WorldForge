"""Unit, determinism, validation, and parameter-use tests for history_noise_std."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from models.dit.checkpoint import load_checkpoint
from models.dit.eval_hm3d import evaluate_heldout_hm3d
from models.dit.eval_hm3d import main as eval_hm3d_main
from models.dit.history_noise import apply_history_noise, validate_history_noise_std
from models.dit.model import ActionConditionedDiT
from models.dit.refine import main as refine_main
from models.dit.refine import refine_latents
from models.dit.rollout_eval import evaluate_rollouts
from models.dit.rollout_eval import main as rollout_main
from models.dit.train import main as train_main
from models.dit.train import train_dit
from models.vae.latent_io import save_latents
from models.vae.sdvae import SDVAE
from training.dataset import ContextWindowDataset, EpisodeLatents


def _write_episode(path: Path, num_frames: int = 10, seed: int = 1) -> Path:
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


def _setup_fake_vae(monkeypatch: pytest.MonkeyPatch) -> SDVAE:
    class _FakeAE:
        def to(self, _device: torch.device) -> _FakeAE:
            return self

        def eval(self) -> _FakeAE:
            return self

        def decode(self, z: torch.Tensor) -> SimpleNamespace:
            up = torch.nn.functional.interpolate(z[:, :3], size=(128, 128), mode="nearest")
            return SimpleNamespace(sample=up.clamp(-1.0, 1.0))

    monkeypatch.setattr(
        "models.vae.sdvae.AutoencoderKL.from_pretrained",
        lambda *_args, **_kwargs: _FakeAE(),
    )
    return SDVAE(device="cpu")


def test_history_noise_validation_rejects_invalid_values(tmp_path: Path) -> None:
    for bad in (-0.01, -1.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            validate_history_noise_std(bad)
    for bad_type in (True, False, "0.1"):
        with pytest.raises(TypeError):
            validate_history_noise_std(bad_type)  # type: ignore[arg-type]

    npz_path = _write_episode(tmp_path / "ep_1001.npz", seed=1)
    with pytest.raises(ValueError, match="history_noise_std"):
        train_dit(
            [npz_path],
            steps=1,
            batch_size=2,
            device="cpu",
            hidden_dim=32,
            depth=1,
            num_heads=4,
            out_dir=tmp_path / "ckpt",
            history_noise_std=-0.1,
        )

    summary = train_dit(
        [npz_path],
        steps=1,
        batch_size=2,
        device="cpu",
        hidden_dim=32,
        depth=1,
        num_heads=4,
        out_dir=tmp_path / "ckpt",
        checkpoint_name="valid.pt",
    )
    ckpt = Path(str(summary["checkpoint_path"]))
    model, _ = load_checkpoint(ckpt, device="cpu")
    ep = EpisodeLatents(npz_path)
    sample = ContextWindowDataset([ep], context=4)[0]
    hole = torch.ones((16, 16), dtype=torch.bool)

    with pytest.raises(ValueError, match="finite"):
        refine_latents(model, sample["context"], 3, hole, history_noise_std=float("nan"))

    split_path = tmp_path / "hm3d_split.json"
    split_path.write_text(
        json.dumps({"splits": {"val": {"episode_ids": ["ep_1001"]}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=">= 0.0"):
        evaluate_heldout_hm3d(
            ckpt,
            split_path=split_path,
            latents_dir=tmp_path,
            split="val",
            device="cpu",
            history_noise_std=-0.5,
        )
    with pytest.raises(ValueError, match="finite"):
        evaluate_rollouts(
            ckpt,
            horizons=(2,),
            split_path=split_path,
            latents_dir=tmp_path,
            split="val",
            device="cpu",
            history_noise_std=float("inf"),
        )


def test_default_zero_preserves_rng_and_week2_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default 0.0 must not mutate context or advance RNG compared to Week 2 behavior."""
    gen_a = torch.Generator(device="cpu").manual_seed(77)
    gen_b = torch.Generator(device="cpu").manual_seed(77)
    ctx = torch.randn(2, 4, 4, 16, 16)
    out_zero = apply_history_noise(ctx, 0.0, generator=gen_a)
    assert out_zero is ctx
    assert torch.equal(torch.randn(4, generator=gen_a), torch.randn(4, generator=gen_b))

    latents_dir = tmp_path / "latents"
    ep_train = _write_episode(latents_dir / "ep_1001.npz", seed=3)
    _write_episode(latents_dir / "ep_1022.npz", seed=4)

    t_default = train_dit(
        [ep_train],
        steps=2,
        batch_size=2,
        seed=42,
        device="cpu",
        hidden_dim=32,
        depth=1,
        num_heads=4,
        out_dir=tmp_path / "ckpt_def",
        checkpoint_name="def.pt",
    )
    t_zero = train_dit(
        [ep_train],
        steps=2,
        batch_size=2,
        seed=42,
        device="cpu",
        hidden_dim=32,
        depth=1,
        num_heads=4,
        out_dir=tmp_path / "ckpt_zero",
        checkpoint_name="zero.pt",
        history_noise_std=0.0,
    )
    assert t_zero["history_noise_std"] == 0.0
    assert t_zero["losses"] == t_default["losses"]

    ckpt = Path(str(t_zero["checkpoint_path"]))
    model, _ = load_checkpoint(ckpt, device="cpu")
    sample = ContextWindowDataset([EpisodeLatents(ep_train)], context=4)[0]
    hole = torch.zeros((16, 16), dtype=torch.bool)
    hole[:, 12:] = True

    r_def = refine_latents(model, sample["context"], 3, hole, num_inference_steps=4, seed=42)
    r_zero = refine_latents(
        model,
        sample["context"],
        3,
        hole,
        num_inference_steps=4,
        seed=42,
        history_noise_std=0.0,
    )
    assert r_zero["renderer_metadata"]["history_noise_std"] == 0.0
    assert torch.equal(r_zero["refined_latent"], r_def["refined_latent"])

    split_path = tmp_path / "hm3d_split.json"
    split_path.write_text(
        json.dumps({"splits": {"val": {"episode_ids": ["ep_1022"]}}}),
        encoding="utf-8",
    )
    vae = _setup_fake_vae(monkeypatch)
    ro_def = evaluate_rollouts(
        ckpt,
        horizons=(8,),
        split_path=split_path,
        latents_dir=latents_dir,
        raw_dir=tmp_path / "raw_missing",
        split="val",
        num_inference_steps=4,
        decode_every=4,
        device="cpu",
        seed=42,
        vae=vae,
    )
    ro_zero = evaluate_rollouts(
        ckpt,
        horizons=(8,),
        split_path=split_path,
        latents_dir=latents_dir,
        raw_dir=tmp_path / "raw_missing",
        split="val",
        num_inference_steps=4,
        decode_every=4,
        device="cpu",
        seed=42,
        vae=vae,
        history_noise_std=0.0,
    )
    assert ro_zero["history_noise_std"] == 0.0
    assert ro_zero["horizons"][8]["latent_mse_mean"] == ro_def["horizons"][8]["latent_mse_mean"]
    assert ro_zero["horizons"][8]["drift_mse_mean"] == ro_def["horizons"][8]["drift_mse_mean"]


def test_nonzero_history_noise_parameter_use_and_determinism(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nonzero history_noise_std must reach model context, change outputs, and remain seeded."""
    latents_dir = tmp_path / "latents"
    ep_train = _write_episode(latents_dir / "ep_1001.npz", seed=10)
    _write_episode(latents_dir / "ep_1022.npz", seed=11)

    captured_train_ctxs: list[torch.Tensor] = []
    orig_dit_forward = ActionConditionedDiT.forward

    def _spy_dit_forward(self, context, action, noisy_target, timestep):
        captured_train_ctxs.append(context.detach().clone())
        return orig_dit_forward(self, context, action, noisy_target=noisy_target, timestep=timestep)

    monkeypatch.setattr(ActionConditionedDiT, "forward", _spy_dit_forward)

    t_clean = train_dit(
        [ep_train],
        steps=2,
        batch_size=2,
        seed=42,
        device="cpu",
        hidden_dim=32,
        depth=1,
        num_heads=4,
        out_dir=tmp_path / "ckpt_clean",
        checkpoint_name="clean.pt",
        history_noise_std=0.0,
    )
    clean_ctx_step1 = captured_train_ctxs[0]

    captured_train_ctxs.clear()
    t_noisy_a = train_dit(
        [ep_train],
        steps=2,
        batch_size=2,
        seed=42,
        device="cpu",
        hidden_dim=32,
        depth=1,
        num_heads=4,
        out_dir=tmp_path / "ckpt_noisy_a",
        checkpoint_name="noisy_a.pt",
        history_noise_std=0.25,
    )
    noisy_ctx_step1_a = captured_train_ctxs[0]

    captured_train_ctxs.clear()
    t_noisy_b = train_dit(
        [ep_train],
        steps=2,
        batch_size=2,
        seed=42,
        device="cpu",
        hidden_dim=32,
        depth=1,
        num_heads=4,
        out_dir=tmp_path / "ckpt_noisy_b",
        checkpoint_name="noisy_b.pt",
        history_noise_std=0.25,
    )
    noisy_ctx_step1_b = captured_train_ctxs[0]

    # Context reached model.forward perturbed vs clean, deterministic with fixed seed.
    assert not torch.allclose(noisy_ctx_step1_a, clean_ctx_step1)
    assert torch.equal(noisy_ctx_step1_a, noisy_ctx_step1_b)
    assert t_noisy_a["history_noise_std"] == pytest.approx(0.25)
    assert t_noisy_a["losses"] != t_clean["losses"]
    assert t_noisy_a["losses"] == t_noisy_b["losses"]

    monkeypatch.undo()

    ckpt = Path(str(t_clean["checkpoint_path"]))
    model, _ = load_checkpoint(ckpt, device="cpu")
    sample = ContextWindowDataset([EpisodeLatents(ep_train)], context=4)[0]
    raw_ctx = sample["context"]
    hole = torch.ones((16, 16), dtype=torch.bool)

    seen_refine_ctxs: list[torch.Tensor] = []
    orig_model_forward = model.forward

    def _spy_model_forward(context, action, **kwargs):
        seen_refine_ctxs.append(context.detach().clone())
        return orig_model_forward(context, action, **kwargs)

    model.forward = _spy_model_forward  # type: ignore[method-assign]

    ref_clean = refine_latents(
        model,
        raw_ctx,
        3,
        hole,
        num_inference_steps=2,
        seed=42,
        history_noise_std=0.0,
    )
    assert torch.equal(seen_refine_ctxs[0].squeeze(0), raw_ctx)

    seen_refine_ctxs.clear()
    ref_noisy_a = refine_latents(
        model,
        raw_ctx,
        3,
        hole,
        num_inference_steps=2,
        seed=42,
        history_noise_std=0.25,
    )
    noisy_refine_ctx_a = seen_refine_ctxs[0].squeeze(0)

    seen_refine_ctxs.clear()
    ref_noisy_b = refine_latents(
        model,
        raw_ctx,
        3,
        hole,
        num_inference_steps=2,
        seed=42,
        history_noise_std=0.25,
    )
    noisy_refine_ctx_b = seen_refine_ctxs[0].squeeze(0)

    ref_noisy_other_seed = refine_latents(
        model,
        raw_ctx,
        3,
        hole,
        num_inference_steps=2,
        seed=99,
        history_noise_std=0.25,
    )

    assert not torch.allclose(noisy_refine_ctx_a, raw_ctx)
    assert torch.equal(noisy_refine_ctx_a, noisy_refine_ctx_b)
    assert not torch.allclose(ref_noisy_a["refined_latent"], ref_clean["refined_latent"])
    assert torch.equal(ref_noisy_a["refined_latent"], ref_noisy_b["refined_latent"])
    assert not torch.allclose(ref_noisy_a["refined_latent"], ref_noisy_other_seed["refined_latent"])

    # Rollout and held-out eval also honor history_noise_std deterministically.
    split_path = tmp_path / "hm3d_split.json"
    split_path.write_text(
        json.dumps({"splits": {"val": {"episode_ids": ["ep_1022"]}}}),
        encoding="utf-8",
    )
    vae = _setup_fake_vae(monkeypatch)

    ev_0 = evaluate_heldout_hm3d(
        ckpt,
        split_path=split_path,
        latents_dir=latents_dir,
        raw_dir=tmp_path / "raw_missing",
        split="val",
        batch_size=4,
        eval_refine_samples=1,
        num_inference_steps=2,
        device="cpu",
        seed=42,
        vae=vae,
        history_noise_std=0.0,
    )
    ev_noisy = evaluate_heldout_hm3d(
        ckpt,
        split_path=split_path,
        latents_dir=latents_dir,
        raw_dir=tmp_path / "raw_missing",
        split="val",
        batch_size=4,
        eval_refine_samples=1,
        num_inference_steps=2,
        device="cpu",
        seed=42,
        vae=vae,
        history_noise_std=0.25,
    )
    assert ev_noisy["val_mse_mean"] != pytest.approx(ev_0["val_mse_mean"], abs=1e-5)

    ro_0 = evaluate_rollouts(
        ckpt,
        horizons=(8,),
        split_path=split_path,
        latents_dir=latents_dir,
        raw_dir=tmp_path / "raw_missing",
        split="val",
        num_inference_steps=2,
        decode_every=4,
        device="cpu",
        seed=42,
        vae=vae,
        history_noise_std=0.0,
    )
    ro_noisy_a = evaluate_rollouts(
        ckpt,
        horizons=(8,),
        split_path=split_path,
        latents_dir=latents_dir,
        raw_dir=tmp_path / "raw_missing",
        split="val",
        num_inference_steps=2,
        decode_every=4,
        device="cpu",
        seed=42,
        vae=vae,
        history_noise_std=0.25,
    )
    ro_noisy_b = evaluate_rollouts(
        ckpt,
        horizons=(8,),
        split_path=split_path,
        latents_dir=latents_dir,
        raw_dir=tmp_path / "raw_missing",
        split="val",
        num_inference_steps=2,
        decode_every=4,
        device="cpu",
        seed=42,
        vae=vae,
        history_noise_std=0.25,
    )
    assert ro_noisy_a["horizons"][8]["drift_mse_mean"] != pytest.approx(
        ro_0["horizons"][8]["drift_mse_mean"], abs=1e-5
    )
    assert ro_noisy_a["horizons"][8]["drift_mse_mean"] == pytest.approx(
        ro_noisy_b["horizons"][8]["drift_mse_mean"], abs=1e-7
    )


def test_refine_preserves_outside_hole_when_observed_latent_omitted_and_noise_nonzero(
    tmp_path: Path,
) -> None:
    """With observed_latent=None and history_noise_std > 0, outside-hole output stays clean."""
    npz_path = _write_episode(tmp_path / "ep_1001.npz", seed=6)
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
        checkpoint_name="obs_preserve.pt",
    )
    model, _ = load_checkpoint(Path(str(summary["checkpoint_path"])), device="cpu")
    raw_ctx = ContextWindowDataset([EpisodeLatents(npz_path)], context=4)[0]["context"]
    hole = torch.zeros((16, 16), dtype=torch.bool)
    hole[:, 12:] = True

    seen_ctxs: list[torch.Tensor] = []
    orig_forward = model.forward

    def _spy_forward(context, action, **kwargs):
        seen_ctxs.append(context.detach().clone())
        return orig_forward(context, action, **kwargs)

    model.forward = _spy_forward  # type: ignore[method-assign]

    res = refine_latents(
        model,
        raw_ctx,
        3,
        hole,
        observed_latent=None,
        num_inference_steps=4,
        seed=42,
        history_noise_std=0.25,
    )

    assert not torch.allclose(seen_ctxs[0].squeeze(0), raw_ctx)
    outside_diff = (res["refined_latent"][:, ~hole] - raw_ctx[-1][:, ~hole]).abs().max().item()
    assert outside_diff == 0.0


def test_cli_history_noise_std_validation(tmp_path: Path) -> None:
    """All CLIs must reject invalid --history-noise-std before loading checkpoints/data."""
    missing_file = tmp_path / "does_not_exist"
    with pytest.raises(ValueError, match="history_noise_std"):
        train_main(["--latents", str(missing_file), "--history-noise-std", "-0.2"])
    with pytest.raises(ValueError, match="history_noise_std"):
        refine_main(
            [
                "--checkpoint",
                str(missing_file),
                "--latents",
                str(missing_file),
                "--history-noise-std",
                "nan",
            ]
        )
    with pytest.raises(ValueError, match="history_noise_std"):
        refine_main(["--history-noise-std", "nan"])
    with pytest.raises(ValueError, match="history_noise_std"):
        eval_hm3d_main(["--checkpoint", str(missing_file), "--history-noise-std", "-1"])
    with pytest.raises(ValueError, match="history_noise_std"):
        rollout_main(["--checkpoint", str(missing_file), "--history-noise-std", "inf"])
