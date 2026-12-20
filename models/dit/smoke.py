"""Smoke-check CLI running `ActionConditionedDiT` over `training.dataset` `.npz` latents."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models.dit.model import ActionConditionedDiT, DiTConfig
from models.vae.latent_io import REQUIRED_KEYS, load_latents
from training.dataset import ContextWindowDataset, EpisodeLatents, collate_fn

DEFAULT_NUM_TIMESTEPS = 1000


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def add_diffusion_noise(
    target: torch.Tensor,
    noise: torch.Tensor,
    timesteps: torch.Tensor,
    *,
    num_timesteps: int = DEFAULT_NUM_TIMESTEPS,
) -> torch.Tensor:
    """Apply standard DDPM linear-schedule forward noising `x_t = sqrt(a_bar) * x_0 + sqrt(1 - a_bar) * eps`."""
    betas = torch.linspace(1e-4, 0.02, num_timesteps, device=target.device, dtype=torch.float32)
    alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)
    a_bar = alphas_cumprod[timesteps].view(-1, 1, 1, 1).to(dtype=target.dtype)
    return torch.sqrt(a_bar) * target + torch.sqrt(1.0 - a_bar) * noise


def run_dataset_smoke(
    latent_paths: list[Path],
    *,
    context: int = 4,
    batch_size: int = 4,
    device: str = "auto",
    seed: int = 42,
) -> dict[str, object]:
    """Run one DiT forward pass over `.npz` episodes and compute diffusion MSE loss."""
    episodes: list[EpisodeLatents] = []
    for path in latent_paths:
        raw = load_latents(path)
        assert set(raw.keys()) == set(REQUIRED_KEYS)
        episodes.append(EpisodeLatents(path))

    dataset = ContextWindowDataset(episodes, context=context)
    if len(dataset) == 0:
        raise ValueError("ContextWindowDataset produced 0 samples")

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    batch = next(iter(loader))

    resolved = _resolve_device(device)
    torch.manual_seed(seed)
    latent_h = episodes[0].latent_shape[1]
    model = ActionConditionedDiT(
        DiTConfig(latent_size=latent_h, context_frames=context)
    ).to(resolved)
    model.eval()

    ctx_tensor = batch["context"].to(resolved)
    act_tensor = batch["action"].to(resolved)
    target_tensor = batch["target"].to(resolved)

    generator = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(
        target_tensor.shape,
        generator=generator,
        dtype=target_tensor.dtype,
    ).to(resolved)
    timesteps = torch.randint(
        0,
        DEFAULT_NUM_TIMESTEPS,
        (ctx_tensor.shape[0],),
        generator=generator,
        dtype=torch.int64,
    ).to(resolved)
    noisy_target = add_diffusion_noise(target_tensor, noise, timesteps)

    with torch.no_grad():
        pred = model(ctx_tensor, act_tensor, noisy_target=noisy_target, timestep=timesteps)
        loss = F.mse_loss(pred, noise)

    param_count = sum(p.numel() for p in model.parameters())
    return {
        "latent_paths": [str(p) for p in latent_paths],
        "device": str(resolved),
        "samples": len(dataset),
        "batch_context_shape": tuple(ctx_tensor.shape),
        "batch_context_dtype": str(ctx_tensor.dtype),
        "batch_action_shape": tuple(act_tensor.shape),
        "batch_action_dtype": str(act_tensor.dtype),
        "target_shape": tuple(target_tensor.shape),
        "target_dtype": str(target_tensor.dtype),
        "pred_shape": tuple(pred.shape),
        "pred_dtype": str(pred.dtype),
        "diffusion_loss": float(loss.item()),
        "param_count": param_count,
        "prediction_type": model.config.prediction_type,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run ActionConditionedDiT forward pass on contract .npz latents."
    )
    parser.add_argument(
        "--latents",
        type=Path,
        nargs="+",
        default=[Path("dataset/processed/latents/ep_0001.npz")],
    )
    parser.add_argument("--context", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    summary = run_dataset_smoke(
        args.latents,
        context=args.context,
        batch_size=args.batch_size,
        device=args.device,
        seed=args.seed,
    )
    print(f"Latents: {', '.join(summary['latent_paths'])}")  # type: ignore[arg-type]
    print(f"Device: {summary['device']}")
    print(f"Parameters: {summary['param_count']:,}")
    print(f"Prediction type: {summary['prediction_type']}")
    print(f"Dataset samples: {summary['samples']}")
    print(
        f"Context: shape={summary['batch_context_shape']}, "
        f"dtype={summary['batch_context_dtype']}"
    )
    print(
        f"Action: shape={summary['batch_action_shape']}, "
        f"dtype={summary['batch_action_dtype']}"
    )
    print(f"Target: shape={summary['target_shape']}, dtype={summary['target_dtype']}")
    print(f"Predicted output: shape={summary['pred_shape']}, dtype={summary['pred_dtype']}")
    print(f"Diffusion objective MSE loss: {summary['diffusion_loss']:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
