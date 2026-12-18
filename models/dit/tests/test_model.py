"""Unit tests for models.dit.model."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models.dit import ActionConditionedDiT, DiTConfig
from models.dit.smoke import add_diffusion_noise, run_dataset_smoke
from models.vae.latent_io import save_latents
from training.dataset import ContextWindowDataset, collate_fn


def _small_config(**overrides: object) -> DiTConfig:
    defaults: dict[str, object] = {
        "latent_size": 16,
        "patch_size": 2,
        "context_frames": 4,
        "max_context_frames": 8,
        "hidden_dim": 64,
        "depth": 2,
        "num_heads": 4,
    }
    defaults.update(overrides)
    return DiTConfig(**defaults)  # type: ignore[arg-type]


def test_output_shapes_batched_and_unbatched() -> None:
    model = ActionConditionedDiT(_small_config()).eval()

    ctx_batched = torch.randn(3, 4, 4, 16, 16)
    actions_batched = torch.tensor([0, 3, 7], dtype=torch.int64)
    out_batched = model(ctx_batched, actions_batched)
    assert out_batched.shape == (3, 4, 16, 16)
    assert torch.isfinite(out_batched).all()

    ctx_single = torch.randn(4, 4, 16, 16)
    out_single = model(ctx_single, torch.tensor(1, dtype=torch.int64))
    assert out_single.shape == (4, 16, 16)
    assert torch.isfinite(out_single).all()


@pytest.mark.parametrize("ctx_len", [1, 2, 4, 8])
def test_context_length_handling(ctx_len: int) -> None:
    model = ActionConditionedDiT(_small_config(max_context_frames=8)).eval()
    ctx = torch.randn(2, ctx_len, 4, 16, 16)
    actions = torch.tensor([1, 4], dtype=torch.int64)
    out = model(ctx, actions)
    assert out.shape == (2, 4, 16, 16)

    with pytest.raises(ValueError, match="context length N"):
        model(torch.randn(2, 9, 4, 16, 16), actions)


def test_all_eight_canonical_actions_accepted() -> None:
    model = ActionConditionedDiT(_small_config()).eval()
    ctx = torch.randn(8, 4, 4, 16, 16)
    actions = torch.arange(8, dtype=torch.int64)
    noisy = torch.randn(8, 4, 16, 16)
    timesteps = torch.full((8,), 50, dtype=torch.int64)

    out = model(ctx, actions, noisy_target=noisy, timestep=timesteps)
    assert out.shape == (8, 4, 16, 16)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("bad_action", [-1, 8, 99])
def test_invalid_action_rejected(bad_action: int) -> None:
    model = ActionConditionedDiT(_small_config()).eval()
    ctx = torch.randn(2, 4, 4, 16, 16)

    with pytest.raises(ValueError, match="action indices must be in 0..7"):
        model(ctx, torch.tensor([0, bad_action], dtype=torch.int64))

    with pytest.raises(TypeError, match="integer dtype"):
        model(ctx, torch.tensor([0.0, 1.0], dtype=torch.float32))


def test_action_embedding_changes_conditioning_path() -> None:
    torch.manual_seed(123)
    model = ActionConditionedDiT(_small_config()).eval()
    ctx = torch.randn(1, 4, 4, 16, 16)
    noisy = torch.randn(1, 4, 16, 16)
    timestep = torch.tensor([25], dtype=torch.int64)

    out_left = model(ctx, torch.tensor([3], dtype=torch.int64), noisy_target=noisy, timestep=timestep)
    out_right = model(
        ctx, torch.tensor([4], dtype=torch.int64), noisy_target=noisy, timestep=timestep
    )
    assert not torch.allclose(out_left, out_right)


def test_deterministic_in_eval_with_fixed_seed() -> None:
    ctx = torch.randn(2, 4, 4, 16, 16)
    actions = torch.tensor([1, 2], dtype=torch.int64)
    noisy = torch.randn(2, 4, 16, 16)
    timestep = torch.tensor([10, 20], dtype=torch.int64)

    torch.manual_seed(999)
    model_a = ActionConditionedDiT(_small_config(dropout=0.1)).eval()
    out_a = model_a(ctx, actions, noisy_target=noisy, timestep=timestep)

    torch.manual_seed(999)
    model_b = ActionConditionedDiT(_small_config(dropout=0.1)).eval()
    out_b = model_b(ctx, actions, noisy_target=noisy, timestep=timestep)

    assert torch.equal(out_a, out_b)


def test_reuses_training_dataset_and_collate_fn(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    npz_path = tmp_path / "ep_0001.npz"
    save_latents(
        npz_path,
        rng.standard_normal((8, 4, 16, 16), dtype=np.float32),
        np.array([7, 1, 1, 3, 4, 0, 2, 5], dtype=np.int64),
        np.arange(8, dtype=np.int64),
        0.18215,
        "stabilityai/sd-vae-ft-mse",
        "ep_0001",
    )

    dataset = ContextWindowDataset([npz_path], context=4)
    loader = DataLoader(dataset, batch_size=2, shuffle=False, collate_fn=collate_fn)
    batch = next(iter(loader))

    model = ActionConditionedDiT(_small_config()).eval()
    pred = model(
        batch["context"],
        batch["action"],
        noisy_target=torch.zeros_like(batch["target"]),
        timestep=torch.zeros(2),
    )
    assert pred.shape == batch["target"].shape == (2, 4, 16, 16)

    smoke_summary = run_dataset_smoke([npz_path], context=4, batch_size=2, device="cpu")
    assert smoke_summary["samples"] == 4
    assert smoke_summary["pred_shape"] == (2, 4, 16, 16)
    assert smoke_summary["pred_dtype"] == "torch.float32"
    assert smoke_summary["batch_context_dtype"] == "torch.float32"
    assert smoke_summary["prediction_type"] == "epsilon"
    assert math.isfinite(float(smoke_summary["diffusion_loss"]))  # type: ignore[arg-type]


def test_deterministic_tensor_forward_and_diffusion_loss() -> None:
    torch.manual_seed(42)
    model = ActionConditionedDiT(_small_config()).eval()

    ctx = torch.linspace(-1.0, 1.0, 2 * 4 * 4 * 16 * 16, dtype=torch.float32).reshape(
        2, 4, 4, 16, 16
    )
    target = torch.linspace(0.5, -0.5, 2 * 4 * 16 * 16, dtype=torch.float32).reshape(2, 4, 16, 16)
    actions = torch.tensor([1, 3], dtype=torch.int64)
    noise = torch.ones_like(target) * 0.25
    timesteps = torch.tensor([10, 200], dtype=torch.int64)

    noisy_target = add_diffusion_noise(target, noise, timesteps)
    with torch.no_grad():
        pred_1 = model(ctx, actions, noisy_target=noisy_target, timestep=timesteps)
        pred_2 = model(ctx, actions, noisy_target=noisy_target, timestep=timesteps)
        loss = F.mse_loss(pred_1, noise)

    assert pred_1.shape == (2, 4, 16, 16)
    assert pred_1.dtype == torch.float32
    assert torch.equal(pred_1, pred_2)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert float(loss.item()) > 0.0
