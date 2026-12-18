"""Smoke-check CLI running `ActionConditionedDiT` over `training.dataset` `.npz` latents."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from models.dit import ActionConditionedDiT, DiTConfig
from models.vae.latent_io import REQUIRED_KEYS, load_latents
from training.dataset import ContextWindowDataset, EpisodeLatents, collate_fn


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def run_dataset_smoke(
    latent_paths: list[Path],
    *,
    context: int = 4,
    batch_size: int = 4,
    device: str = "auto",
) -> dict[str, object]:
    """Run one forward pass over `.npz` episodes using `training.dataset`."""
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
    latent_h = episodes[0].latent_shape[1]
    model = ActionConditionedDiT(
        DiTConfig(latent_size=latent_h, context_frames=context)
    ).to(resolved)
    model.eval()

    ctx_tensor = batch["context"].to(resolved)
    act_tensor = batch["action"].to(resolved)
    target_tensor = batch["target"].to(resolved)
    noise = torch.randn_like(target_tensor)
    timesteps = torch.randint(0, 1000, (ctx_tensor.shape[0],), device=resolved)

    with torch.no_grad():
        pred = model(ctx_tensor, act_tensor, noisy_target=noise, timestep=timesteps)

    param_count = sum(p.numel() for p in model.parameters())
    return {
        "device": str(resolved),
        "samples": len(dataset),
        "batch_context_shape": tuple(ctx_tensor.shape),
        "batch_action_shape": tuple(act_tensor.shape),
        "pred_shape": tuple(pred.shape),
        "param_count": param_count,
        "prediction_type": model.config.prediction_type,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Smoke-check ActionConditionedDiT forward pass on contract .npz latents."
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
    args = parser.parse_args(argv)

    summary = run_dataset_smoke(
        args.latents,
        context=args.context,
        batch_size=args.batch_size,
        device=args.device,
    )
    print(f"Device: {summary['device']}")
    print(f"Parameters: {summary['param_count']:,}")
    print(f"Prediction type: {summary['prediction_type']}")
    print(f"Dataset samples: {summary['samples']}")
    print(f"Context batch shape: {summary['batch_context_shape']}")
    print(f"Action batch shape: {summary['batch_action_shape']}")
    print(f"Predicted output shape: {summary['pred_shape']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
