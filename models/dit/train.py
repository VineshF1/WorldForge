"""Minimal action-conditioned DiT training entrypoint over contract `.npz` latents."""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models.dit.model import ActionConditionedDiT, DiTConfig
from models.dit.smoke import DEFAULT_NUM_TIMESTEPS, add_diffusion_noise
from models.vae.latent_io import REQUIRED_KEYS, load_latents
from training.dataset import ContextWindowDataset, EpisodeLatents, collate_fn

DEFAULT_CHECKPOINT_DIR = Path("models/checkpoints")
DEFAULT_CHECKPOINT_NAME = "dit_hm3d_smoke.pt"


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _discover_latents(
    latents: list[Path] | None,
    latents_dir: Path,
    pattern: str,
) -> list[Path]:
    if latents:
        paths = [Path(p) for p in latents]
    else:
        paths = sorted(latents_dir.glob(pattern))
    if not paths:
        raise FileNotFoundError(
            f"No latent .npz files found (dir={latents_dir}, pattern={pattern!r})"
        )
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Latent file not found: {path}")
    return paths


def train_dit(
    latent_paths: list[Path],
    *,
    steps: int = 20,
    batch_size: int = 4,
    context: int = 4,
    lr: float = 1e-4,
    seed: int = 42,
    device: str = "auto",
    hidden_dim: int = 128,
    depth: int = 4,
    num_heads: int = 4,
    out_dir: Path = DEFAULT_CHECKPOINT_DIR,
    checkpoint_name: str = DEFAULT_CHECKPOINT_NAME,
    log_every: int = 1,
) -> dict[str, object]:
    """Train :class:`ActionConditionedDiT` for ``steps`` steps and save a checkpoint."""
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if log_every < 1:
        raise ValueError(f"log_every must be >= 1, got {log_every}")

    resolved = _resolve_device(device)
    torch.manual_seed(seed)
    if resolved.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    episodes: list[EpisodeLatents] = []
    for path in latent_paths:
        raw = load_latents(path)
        assert set(raw.keys()) == set(REQUIRED_KEYS)
        episodes.append(EpisodeLatents(path))

    dataset = ContextWindowDataset(episodes, context=context)
    if len(dataset) == 0:
        raise ValueError("ContextWindowDataset produced 0 training windows")

    shuffle_gen = torch.Generator(device="cpu").manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=shuffle_gen,
        collate_fn=collate_fn,
    )

    latent_h = episodes[0].latent_shape[1]
    cfg = DiTConfig(
        latent_size=latent_h,
        context_frames=context,
        hidden_dim=hidden_dim,
        depth=depth,
        num_heads=num_heads,
    )
    model = ActionConditionedDiT(cfg).to(resolved)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    noise_gen = torch.Generator(device="cpu").manual_seed(seed)

    param_count = sum(p.numel() for p in model.parameters())
    print(
        f"Training ActionConditionedDiT on {resolved} | params={param_count:,} | "
        f"episodes={len(episodes)} | windows={len(dataset)} | steps={steps} | batch_size={batch_size}"
    )

    model.train()
    losses: list[float] = []
    batch_iter = iter(loader)
    t_start = time.perf_counter()

    for step in range(1, steps + 1):
        try:
            batch = next(batch_iter)
        except StopIteration:
            batch_iter = iter(loader)
            batch = next(batch_iter)

        ctx = batch["context"].to(resolved)
        act = batch["action"].to(resolved)
        target = batch["target"].to(resolved)

        noise = torch.randn(target.shape, generator=noise_gen, dtype=target.dtype).to(resolved)
        timesteps = torch.randint(
            0,
            DEFAULT_NUM_TIMESTEPS,
            (ctx.shape[0],),
            generator=noise_gen,
            dtype=torch.int64,
        ).to(resolved)
        noisy_target = add_diffusion_noise(target, noise, timesteps)

        pred_noise = model(ctx, act, noisy_target=noisy_target, timestep=timesteps)
        loss = F.mse_loss(pred_noise, noise)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        loss_val = float(loss.item())
        losses.append(loss_val)

        if step % log_every == 0 or step == steps:
            elapsed = time.perf_counter() - t_start
            print(f"step={step:03d}/{steps:03d} | loss={loss_val:.6f} | elapsed={elapsed:.2f}s")

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / checkpoint_name
    tmp_path = ckpt_path.with_suffix(".tmp.pt")

    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": asdict(cfg),
        "step": steps,
        "losses": losses,
        "final_loss": losses[-1],
        "seed": seed,
        "episodes": [ep.episode_id for ep in episodes],
        "data_list": [str(path) for path in latent_paths],
    }
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, ckpt_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    ckpt_size = ckpt_path.stat().st_size
    total_elapsed = time.perf_counter() - t_start
    print(
        f"Saved checkpoint: {ckpt_path} ({ckpt_size:,} bytes / {ckpt_size / (1024 ** 2):.2f} MB) "
        f"in {total_elapsed:.2f}s"
    )

    return {
        "device": str(resolved),
        "param_count": param_count,
        "episodes": [ep.episode_id for ep in episodes],
        "windows": len(dataset),
        "steps": steps,
        "losses": losses,
        "final_loss": losses[-1],
        "checkpoint_path": str(ckpt_path),
        "checkpoint_bytes": ckpt_size,
        "elapsed_s": total_elapsed,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run a short deterministic ActionConditionedDiT training loop on HM3D latents."
    )
    parser.add_argument("--latents", type=Path, nargs="+", default=None)
    parser.add_argument("--latents-dir", type=Path, default=Path("dataset/processed/latents"))
    parser.add_argument("--pattern", default="ep_1*.npz")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--context", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--checkpoint-name", default=DEFAULT_CHECKPOINT_NAME)
    parser.add_argument("--log-every", type=int, default=1)
    args = parser.parse_args(argv)

    paths = _discover_latents(args.latents, args.latents_dir, args.pattern)
    train_dit(
        paths,
        steps=args.steps,
        batch_size=args.batch_size,
        context=args.context,
        lr=args.lr,
        seed=args.seed,
        device=args.device,
        hidden_dim=args.hidden_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        out_dir=args.out_dir,
        checkpoint_name=args.checkpoint_name,
        log_every=args.log_every,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
