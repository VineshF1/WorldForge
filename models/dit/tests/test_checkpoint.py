"""Reload, action-conditioning, parameter-use, and cross-module tests for DiT checkpoints."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from models.dit import ActionConditionedDiT, DiTConfig
from models.dit.checkpoint import (
    load_checkpoint,
    verify_action_conditioning,
    verify_checkpoint_reload_and_actions,
)
from models.dit.train import train_dit
from models.vae.latent_io import load_latents, save_latents
from training.dataset import ContextWindowDataset, EpisodeLatents, collate_fn


def _write_synthetic_episode(path: Path, num_frames: int = 10, seed: int = 17) -> Path:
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


def test_save_and_reload_reproduces_exact_eval_output(tmp_path: Path) -> None:
    npz_path = _write_synthetic_episode(tmp_path / "ep_1001.npz")
    ckpt_dir = tmp_path / "checkpoints"

    summary = train_dit(
        [npz_path],
        steps=3,
        batch_size=2,
        context=4,
        lr=1e-2,
        seed=42,
        device="cpu",
        hidden_dim=32,
        depth=1,
        num_heads=4,
        out_dir=ckpt_dir,
        checkpoint_name="repro.pt",
    )
    ckpt_path = Path(str(summary["checkpoint_path"]))
    assert ckpt_path.is_file()

    model_a, meta_a = load_checkpoint(ckpt_path, device="cpu")
    model_b, meta_b = load_checkpoint(ckpt_path, device="cpu")

    assert meta_a["step"] == 3
    assert meta_a["seed"] == 42
    assert meta_a["episodes"] == ["ep_1001"]
    assert meta_a["data_list"] == [str(npz_path)]
    assert meta_a["config"]["hidden_dim"] == 32
    assert meta_a["config"] == meta_b["config"]
    assert meta_a["sampler"] == "ddim"
    assert meta_a["sigma_data"] == pytest.approx(0.7)
    assert model_a.refinement_sampler == "ddim"
    assert model_a.consistency_sigma_data == pytest.approx(0.7)

    torch.manual_seed(99)
    ctx = torch.randn(2, 4, 4, 16, 16)
    actions = torch.tensor([3, 4], dtype=torch.int64)
    noisy = torch.randn(2, 4, 16, 16)
    t = torch.tensor([20, 40], dtype=torch.int64)

    with torch.no_grad():
        out_a = model_a(ctx, actions, noisy_target=noisy, timestep=t)
        out_b = model_b(ctx, actions, noisy_target=noisy, timestep=t)

    assert torch.equal(out_a, out_b)

    # Confirm loaded checkpoint weights differ from a fresh init with a different seed.
    torch.manual_seed(777)
    fresh = ActionConditionedDiT(DiTConfig(**meta_a["config"])).eval()
    with torch.no_grad():
        out_fresh = fresh(ctx, actions, noisy_target=noisy, timestep=t)
    assert not torch.allclose(out_a, out_fresh)


def test_checkpoint_sampler_schema_consistency_roundtrip_and_validation(
    tmp_path: Path,
) -> None:
    npz_path = _write_synthetic_episode(tmp_path / "ep_1005.npz", seed=19)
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
        checkpoint_name="schema.pt",
    )
    ckpt_path = Path(str(summary["checkpoint_path"]))
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert payload["sampler"] == "ddim"

    # Legacy DDIM checkpoints without sampler/sigma_data keys stay loadable.
    legacy = {k: v for k, v in payload.items() if k not in {"sampler", "sigma_data"}}
    legacy_path = tmp_path / "legacy.pt"
    torch.save(legacy, legacy_path)
    legacy_model, legacy_meta = load_checkpoint(legacy_path, device="cpu")
    assert legacy_model.refinement_sampler == "ddim"
    assert legacy_model.consistency_sigma_data == pytest.approx(0.7)
    assert legacy_meta["sampler"] == "ddim"
    assert legacy_meta["sigma_data"] == pytest.approx(0.7)

    # Consistency student checkpoint round-trips sampler and sigma_data metadata.
    cd_payload = dict(payload)
    cd_payload["sampler"] = "consistency"
    cd_payload["sigma_data"] = 0.55
    cd_payload["step"] = 2000
    cd_payload["seed"] = 7
    cd_path = tmp_path / "cd_student.pt"
    torch.save(cd_payload, cd_path)
    cd_model, cd_meta = load_checkpoint(cd_path, device="cpu")
    assert cd_model.refinement_sampler == "consistency"
    assert cd_model.consistency_sigma_data == pytest.approx(0.55)
    assert cd_meta["sampler"] == "consistency"
    assert cd_meta["sigma_data"] == pytest.approx(0.55)
    assert cd_meta["step"] == 2000
    assert cd_meta["seed"] == 7
    report = verify_checkpoint_reload_and_actions(
        cd_path, npz_path, device="cpu", seed=42
    )
    assert report["sampler"] == "consistency"
    assert report["sigma_data"] == pytest.approx(0.55)
    assert report["reload_exact_match"] is True
    assert report["outputs_differ"] is True

    # step/seed remain required provenance keys for every checkpoint.
    for missing_key in ("step", "seed"):
        broken = {k: v for k, v in cd_payload.items() if k != missing_key}
        broken_path = tmp_path / f"missing_{missing_key}.pt"
        torch.save(broken, broken_path)
        with pytest.raises(ValueError, match=missing_key):
            load_checkpoint(broken_path, device="cpu")

    bad_sampler = dict(cd_payload)
    bad_sampler["sampler"] = "euler"
    bad_sampler_path = tmp_path / "bad_sampler.pt"
    torch.save(bad_sampler, bad_sampler_path)
    with pytest.raises(ValueError, match="sampler"):
        load_checkpoint(bad_sampler_path, device="cpu")

    bad_sigma = dict(cd_payload)
    bad_sigma["sigma_data"] = 0.0
    bad_sigma_path = tmp_path / "bad_sigma.pt"
    torch.save(bad_sigma, bad_sigma_path)
    with pytest.raises(ValueError, match="sigma_data"):
        load_checkpoint(bad_sigma_path, device="cpu")

    bad_sigma_type = dict(cd_payload)
    bad_sigma_type["sigma_data"] = "0.7"
    bad_sigma_type_path = tmp_path / "bad_sigma_type.pt"
    torch.save(bad_sigma_type, bad_sigma_type_path)
    with pytest.raises(TypeError, match="sigma_data"):
        load_checkpoint(bad_sigma_type_path, device="cpu")


def test_action_swap_and_invalid_action_on_reloaded_checkpoint(tmp_path: Path) -> None:
    npz_path = _write_synthetic_episode(tmp_path / "ep_1002.npz")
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
        checkpoint_name="action_test.pt",
    )
    ckpt_path = Path(str(summary["checkpoint_path"]))
    model, _ = load_checkpoint(ckpt_path, device="cpu")

    torch.manual_seed(5)
    ctx = torch.randn(1, 4, 4, 16, 16)
    noisy = torch.randn(1, 4, 16, 16)
    swap = verify_action_conditioning(
        model,
        ctx,
        noisy_target=noisy,
        timestep=torch.tensor([30], dtype=torch.int64),
        action_a=3,
        action_b=4,
    )
    assert swap["outputs_differ"] is True
    assert swap["max_abs_diff"] > 0.0
    assert swap["l2_diff"] > 0.0

    for bad in (-1, 8, 99):
        with pytest.raises(ValueError, match="action indices must be in 0..7"):
            model(ctx, torch.tensor([bad], dtype=torch.int64), noisy_target=noisy)


def test_cross_module_vae_io_dataset_train_checkpoint_pipeline(tmp_path: Path) -> None:
    npz_path = _write_synthetic_episode(tmp_path / "ep_1003.npz", num_frames=8, seed=29)
    raw = load_latents(npz_path)
    ep = EpisodeLatents(npz_path)
    ds = ContextWindowDataset([ep], context=4)
    batch = collate_fn([ds[0], ds[1]])
    assert batch["context"].shape == (2, 4, 4, 16, 16)
    assert raw["source_episode"] == "ep_1003"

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
        checkpoint_name="cross.pt",
    )
    report = verify_checkpoint_reload_and_actions(
        Path(str(summary["checkpoint_path"])),
        npz_path,
        device="cpu",
        seed=42,
    )
    assert report["reload_exact_match"] is True
    assert report["outputs_differ"] is True
    assert report["max_abs_diff"] > 0.0


def test_train_parameter_use_lr_and_steps(tmp_path: Path) -> None:
    npz_path = _write_synthetic_episode(tmp_path / "ep_1004.npz", num_frames=8, seed=31)

    zero_lr = train_dit(
        [npz_path],
        steps=2,
        batch_size=2,
        lr=0.0,
        seed=42,
        device="cpu",
        hidden_dim=32,
        depth=1,
        num_heads=4,
        out_dir=tmp_path / "zero_lr",
        checkpoint_name="m.pt",
    )
    high_lr = train_dit(
        [npz_path],
        steps=2,
        batch_size=2,
        lr=1e-2,
        seed=42,
        device="cpu",
        hidden_dim=32,
        depth=1,
        num_heads=4,
        out_dir=tmp_path / "high_lr",
        checkpoint_name="m.pt",
    )

    assert zero_lr["losses"][0] == pytest.approx(high_lr["losses"][0])
    assert zero_lr["losses"][1] != pytest.approx(high_lr["losses"][1])
