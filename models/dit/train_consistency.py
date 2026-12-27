"""Bounded consistency distillation for the action-conditioned DiT.

Trains a consistency student from an existing epsilon-prediction DiT teacher
(loaded through the production checkpoint schema) on the train split. The
student is saved as a production-schema checkpoint with
``sampler="consistency"`` so ``load_checkpoint`` and ``refine_latents`` select
the matching consistency sampler automatically.

The objective matches the selected 4-step consistency student: ``N=3``
distillation transitions over the 4-point schedule ``[999, 666, 333, 0]``
(the exact 4-step inference grid), 2000 optimizer steps, batch size 32, lr
``3e-5``, EMA decay ``0.995``, ``sigma_data=0.7``, deterministic seeded
sampling.

Schedule convention:
    ``n_timesteps=N`` means N student transitions over N+1 schedule points
    ``linspace(999, 0, N+1).round().long()``. Inference with ``steps=S``
    evaluates ``consistency_x0`` at S grid points ``linspace(999, 0, S)``
    (including the trivial t=0 boundary). Therefore ``n_timesteps=3`` matches
    the 4-step inference grid ``[999, 666, 333, 0]`` exactly; a 5-point
    ``n_timesteps=4`` schedule is a different grid.
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models.dit.checkpoint import (
    DEFAULT_CONSISTENCY_SIGMA_DATA,
    load_checkpoint,
    validate_consistency_sigma_data,
)
from models.dit.eval_hm3d import (
    DEFAULT_LATENTS_DIR,
    DEFAULT_SPLIT_PATH,
    load_split_episode_ids,
)
from models.dit.model import ActionConditionedDiT, DiTConfig
from models.dit.refine import consistency_x0
from models.dit.smoke import DEFAULT_NUM_TIMESTEPS
from models.vae.latent_io import REQUIRED_KEYS, load_latents
from training.dataset import ContextWindowDataset, EpisodeLatents, collate_fn

DEFAULT_TEACHER_CHECKPOINT = Path("models/checkpoints/dit_hm3d.pt")
DEFAULT_CHECKPOINT_DIR = Path("models/checkpoints")
DEFAULT_CHECKPOINT_NAME = "dit_hm3d_cd.pt"
DEFAULT_DISTILL_STEPS = 2000
DEFAULT_BATCH_SIZE = 32
DEFAULT_LR = 3e-5
DEFAULT_N_TIMESTEPS = 3
DEFAULT_EMA_DECAY = 0.995


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def compute_alphas_cumprod(device: torch.device) -> torch.Tensor:
    """DDPM linear-beta cumulative alpha products matching the sampler."""
    betas = torch.linspace(
        1e-4,
        0.02,
        DEFAULT_NUM_TIMESTEPS,
        device=device,
        dtype=torch.float32,
    )
    return torch.cumprod(1.0 - betas, dim=0)


def consistency_timestep_schedule(n_timesteps: int) -> list[int]:
    """Discrete teacher chain points (earliest noise -> clean boundary), length N+1.

    ``n_timesteps=N`` is the number of transitions; the returned schedule has
    ``N+1`` points. Use ``n_timesteps=3`` for the 4-step inference grid
    ``[999, 666, 333, 0]``; see the module docstring for the full convention.
    """
    if isinstance(n_timesteps, bool) or not isinstance(n_timesteps, int):
        raise TypeError("n_timesteps must be an integer")
    if n_timesteps < 1:
        raise ValueError(f"n_timesteps must be >= 1, got {n_timesteps}")
    return [
        int(value)
        for value in torch.linspace(
            DEFAULT_NUM_TIMESTEPS - 1,
            0,
            steps=n_timesteps + 1,
        )
        .round()
        .long()
        .tolist()
    ]


def _discover_split_latents(
    split_path: Path,
    *,
    split: str,
    latents_dir: Path,
) -> list[Path]:
    episode_ids = load_split_episode_ids(split_path, split=split)
    paths = [latents_dir / f"{episode_id}.npz" for episode_id in episode_ids]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing latent files for split {split!r}: {missing}")
    return paths


def distill_consistency(
    teacher_checkpoint: str | Path,
    latent_paths: Sequence[str | Path],
    *,
    steps: int = DEFAULT_DISTILL_STEPS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    seed: int = 42,
    n_timesteps: int = DEFAULT_N_TIMESTEPS,
    ema_decay: float = DEFAULT_EMA_DECAY,
    sigma_data: float = DEFAULT_CONSISTENCY_SIGMA_DATA,
    device: str = "auto",
    out_dir: Path = DEFAULT_CHECKPOINT_DIR,
    checkpoint_name: str = DEFAULT_CHECKPOINT_NAME,
    log_every: int = 100,
) -> dict[str, Any]:
    """Distil a consistency student from ``teacher_checkpoint`` and save it."""
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError(f"steps must be an integer >= 1, got {steps!r}")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be an integer >= 1, got {batch_size!r}")
    if isinstance(log_every, bool) or not isinstance(log_every, int) or log_every < 1:
        raise ValueError(f"log_every must be an integer >= 1, got {log_every!r}")
    if isinstance(lr, bool) or not isinstance(lr, (int, float)):
        raise TypeError(f"lr must be a positive finite number, got {lr!r}")
    lr_value = float(lr)
    if not math.isfinite(lr_value) or lr_value <= 0.0:
        raise ValueError(f"lr must be a positive finite number, got {lr!r}")
    if isinstance(ema_decay, bool) or not isinstance(ema_decay, (int, float)):
        raise TypeError(f"ema_decay must be a finite number in (0, 1], got {ema_decay!r}")
    ema_value = float(ema_decay)
    if not math.isfinite(ema_value) or not 0.0 < ema_value <= 1.0:
        raise ValueError(f"ema_decay must be a finite number in (0, 1], got {ema_decay!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    sigma_value = validate_consistency_sigma_data(sigma_data)
    schedule = consistency_timestep_schedule(n_timesteps)

    paths = [Path(path) for path in latent_paths]
    if not paths:
        raise ValueError("At least one training latent path is required")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Latent file not found: {path}")

    resolved = _resolve_device(device)
    teacher_path = Path(teacher_checkpoint)
    teacher, meta = load_checkpoint(teacher_path, device=str(resolved))
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)

    config = DiTConfig(**meta["config"])
    student = ActionConditionedDiT(config).to(resolved)
    student.load_state_dict(teacher.state_dict())
    ema = copy.deepcopy(student).to(resolved)
    ema.eval()
    for parameter in ema.parameters():
        parameter.requires_grad_(False)
    student.train()

    episodes: list[EpisodeLatents] = []
    for path in paths:
        raw = load_latents(path)
        assert set(raw.keys()) == set(REQUIRED_KEYS)
        episodes.append(EpisodeLatents(path))
    dataset = ContextWindowDataset(episodes, context=config.context_frames)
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
    optimizer = torch.optim.AdamW(student.parameters(), lr=lr_value)

    # Seed after model/optimizer/loader construction so runs are reproducible.
    torch.manual_seed(seed)
    if resolved.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    noise_gen = torch.Generator(device="cpu").manual_seed(seed)
    t_gen = torch.Generator(device="cpu").manual_seed(seed + 1)

    device_tensor = resolved
    alpha_bar = compute_alphas_cumprod(device_tensor)
    parameter_count = sum(p.numel() for p in student.parameters())
    print(
        f"device={resolved} torch={torch.__version__} cuda={torch.cuda.is_available()}"
    )
    if resolved.type == "cuda":
        print(f"gpu={torch.cuda.get_device_name(0)}")
    print(
        f"teacher={teacher_path} step={meta['step']} params={parameter_count:,} "
        f"train_windows={len(dataset)} episodes={len(episodes)}"
    )
    print(f"CD schedule ({len(schedule)} points): {schedule}")

    losses: list[float] = []
    batch_iter = iter(loader)
    t_start = time.perf_counter()

    for step in range(1, steps + 1):
        try:
            batch = next(batch_iter)
        except StopIteration:
            batch_iter = iter(loader)
            batch = next(batch_iter)

        ctx = batch["context"].to(device_tensor)
        act = batch["action"].to(device_tensor)
        target = batch["target"].to(device_tensor)
        bsz = target.shape[0]

        n_choices = torch.randint(
            0, n_timesteps, (bsz,), generator=t_gen, dtype=torch.int64
        )
        t_n = torch.tensor(
            [schedule[int(choice)] for choice in n_choices],
            dtype=torch.int64,
            device=device_tensor,
        )
        t_next = torch.tensor(
            [schedule[int(choice) + 1] for choice in n_choices],
            dtype=torch.int64,
            device=device_tensor,
        )
        noise = torch.randn(
            target.shape, generator=noise_gen, dtype=target.dtype
        ).to(device_tensor)
        a_n = alpha_bar[t_n].view(-1, 1, 1, 1)
        x_tn = torch.sqrt(a_n) * target + torch.sqrt(1.0 - a_n) * noise

        with torch.no_grad():
            eps_teacher = teacher(ctx, act, noisy_target=x_tn, timestep=t_n)
            x0_teacher = (
                (x_tn - torch.sqrt(1.0 - a_n) * eps_teacher) / torch.sqrt(a_n)
            ).clamp(-10.0, 10.0)
            a_next = alpha_bar[t_next].view(-1, 1, 1, 1)
            x_tnext = torch.sqrt(a_next) * x0_teacher + torch.sqrt(1.0 - a_next) * eps_teacher
            target_pred = consistency_x0(
                ema, ctx, act, x_tnext, t_next, alpha_bar, sigma_value
            )
            boundary = (t_next == 0).view(-1, 1, 1, 1)
            target_pred = torch.where(boundary, target, target_pred)

        pred = consistency_x0(
            student, ctx, act, x_tn, t_n, alpha_bar, sigma_value
        )
        loss = F.mse_loss(pred, target_pred)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()

        with torch.no_grad():
            for p_ema, p_student in zip(ema.parameters(), student.parameters()):
                p_ema.mul_(ema_value).add_(p_student, alpha=1.0 - ema_value)

        loss_val = float(loss.item())
        losses.append(loss_val)
        if step % log_every == 0 or step == 1 or step == steps:
            elapsed = time.perf_counter() - t_start
            print(
                f"step={step:04d}/{steps} loss={loss_val:.6f} "
                f"elapsed={elapsed:.1f}s ({elapsed / step:.3f}s/step)"
            )

    train_s = time.perf_counter() - t_start
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / checkpoint_name
    tmp_path = ckpt_path.with_suffix(".tmp.pt")
    payload = {
        "model_state_dict": student.state_dict(),
        "ema_state_dict": ema.state_dict(),
        "config": meta["config"],
        "step": steps,
        "seed": seed,
        "sampler": "consistency",
        "sigma_data": sigma_value,
        "teacher_checkpoint": str(teacher_path),
        "teacher_step": meta["step"],
        "student_steps": steps,
        "lr": lr_value,
        "batch_size": batch_size,
        "n_timesteps": n_timesteps,
        "schedule": schedule,
        "ema_decay": ema_value,
        "losses": losses,
        "final_loss": losses[-1],
        "train_s": train_s,
        "episodes": [episode.episode_id for episode in episodes],
        "data_list": [str(path) for path in paths],
    }
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, ckpt_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    ckpt_size = ckpt_path.stat().st_size
    print(
        f"Saved consistency checkpoint: {ckpt_path} "
        f"({ckpt_size:,} bytes / {ckpt_size / (1024 ** 2):.2f} MB) "
        f"train_s={train_s:.1f}"
    )
    return {
        "checkpoint_path": str(ckpt_path),
        "checkpoint_bytes": ckpt_size,
        "device": str(resolved),
        "param_count": parameter_count,
        "episodes": [episode.episode_id for episode in episodes],
        "windows": len(dataset),
        "steps": steps,
        "schedule": schedule,
        "sampler": "consistency",
        "sigma_data": sigma_value,
        "teacher_checkpoint": str(teacher_path),
        "teacher_step": meta["step"],
        "final_loss": losses[-1],
        "losses": losses,
        "train_s": train_s,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Distil a consistency student from an existing ActionConditionedDiT "
            "checkpoint on the HM3D train split."
        )
    )
    parser.add_argument(
        "--teacher-checkpoint",
        type=Path,
        default=DEFAULT_TEACHER_CHECKPOINT,
    )
    parser.add_argument("--split-path", type=Path, default=DEFAULT_SPLIT_PATH)
    parser.add_argument("--latents-dir", type=Path, default=DEFAULT_LATENTS_DIR)
    parser.add_argument("--split", default="train")
    parser.add_argument("--steps", type=int, default=DEFAULT_DISTILL_STEPS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--n-timesteps",
        type=int,
        default=DEFAULT_N_TIMESTEPS,
        help=(
            "number of consistency transitions (schedule has n_timesteps+1 "
            "points); default 3 matches the 4-step inference grid"
        ),
    )
    parser.add_argument("--ema-decay", type=float, default=DEFAULT_EMA_DECAY)
    parser.add_argument(
        "--sigma-data", type=float, default=DEFAULT_CONSISTENCY_SIGMA_DATA
    )
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--checkpoint-name", default=DEFAULT_CHECKPOINT_NAME)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    paths = _discover_split_latents(
        args.split_path, split=args.split, latents_dir=args.latents_dir
    )
    distill_consistency(
        args.teacher_checkpoint,
        paths,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        n_timesteps=args.n_timesteps,
        ema_decay=args.ema_decay,
        sigma_data=args.sigma_data,
        device=args.device,
        out_dir=args.out_dir,
        checkpoint_name=args.checkpoint_name,
        log_every=args.log_every,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
