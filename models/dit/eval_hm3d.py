"""Held-out HM3D evaluation for ActionConditionedDiT (diffusion MSE loss + masked PSNR/SSIM)."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from models.dit.checkpoint import load_checkpoint
from models.dit.history_noise import (
    DEFAULT_HISTORY_NOISE_STD,
    apply_history_noise,
    validate_history_noise_std,
)
from models.dit.refine import decode_refined_frame, refine_latents
from models.dit.smoke import DEFAULT_NUM_TIMESTEPS, add_diffusion_noise
from models.vae.metrics import psnr, ssim
from models.vae.sdvae import SDVAE
from training.dataset import ContextWindowDataset, EpisodeLatents, collate_fn

DEFAULT_SPLIT_PATH = Path("dataset/metadata/hm3d_split.json")
DEFAULT_LATENTS_DIR = Path("dataset/processed/latents")
DEFAULT_RAW_DIR = Path("dataset/raw/hm3d")


def load_split_episode_ids(split_path: Path, split: str = "val") -> list[str]:
    """Read episode IDs for ``split`` (``train`` or ``val``) from ``hm3d_split.json``."""
    if not split_path.is_file():
        raise FileNotFoundError(f"Split metadata not found: {split_path}")
    payload = json.loads(split_path.read_text(encoding="utf-8"))
    splits = payload.get("splits", {})
    if split not in splits:
        raise ValueError(f"Unknown split {split!r}; expected one of {tuple(splits)}")
    episode_ids = splits[split].get("episode_ids", [])
    if not isinstance(episode_ids, list) or not episode_ids:
        raise ValueError(f"No episode_ids listed for split {split!r} in {split_path}")
    return [str(ep_id) for ep_id in episode_ids]


def _load_raw_frame_float(raw_dir: Path, episode_id: str, frame_idx: int) -> np.ndarray | None:
    frame_path = raw_dir / episode_id / "frames" / f"{frame_idx:06d}.png"
    if not frame_path.is_file():
        return None
    with Image.open(frame_path) as img:
        rgb = img.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)
        arr = np.asarray(rgb, dtype=np.float32) / 127.5 - 1.0
    return arr


def compute_hole_metrics(
    target_hwc: np.ndarray,
    pred_hwc: np.ndarray,
    pixel_mask: np.ndarray,
) -> tuple[float, float]:
    """Compute hole-only PSNR (masked pixels, data_range=2.0) and SSIM (tight hole bbox crop)."""
    if not np.any(pixel_mask):
        raise ValueError("pixel_mask must contain at least one True hole pixel")
    diff_sq = (target_hwc[pixel_mask] - pred_hwc[pixel_mask]) ** 2
    mse = float(np.mean(diff_sq))
    hole_psnr = float("inf") if mse == 0.0 else float(10.0 * np.log10((2.0**2) / mse))

    ys, xs = np.where(pixel_mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    hole_ssim = ssim(target_hwc[y0:y1, x0:x1], pred_hwc[y0:y1, x0:x1])
    return hole_psnr, hole_ssim


def evaluate_heldout_hm3d(
    checkpoint_path: Path,
    *,
    split_path: Path = DEFAULT_SPLIT_PATH,
    latents_dir: Path = DEFAULT_LATENTS_DIR,
    raw_dir: Path = DEFAULT_RAW_DIR,
    split: str = "val",
    batch_size: int = 16,
    eval_refine_samples: int = 9,
    num_inference_steps: int = 8,
    device: str = "auto",
    seed: int = 42,
    vae: SDVAE | None = None,
    history_noise_std: float = DEFAULT_HISTORY_NOISE_STD,
) -> dict[str, Any]:
    """Evaluate a DiT checkpoint on held-out HM3D episodes (MSE loss + hole-refinement PSNR/SSIM)."""
    eval_t0 = time.perf_counter()
    noise_std = validate_history_noise_std(history_noise_std)
    episode_ids = load_split_episode_ids(split_path, split=split)
    latent_paths = [latents_dir / f"{ep_id}.npz" for ep_id in episode_ids]
    missing = [str(p) for p in latent_paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing held-out latent files: {missing}")

    model, meta = load_checkpoint(checkpoint_path, device=device)
    resolved = next(model.parameters()).device
    context_len = model.config.context_frames

    episodes = [EpisodeLatents(path) for path in latent_paths]
    episodes_by_id = {ep.episode_id: ep for ep in episodes}
    dataset = ContextWindowDataset(episodes, context=context_len)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    hist_gen = torch.Generator(device="cpu").manual_seed(seed + 10_000)
    sample_mses: list[float] = []
    t0 = time.perf_counter()

    with torch.no_grad():
        for batch in loader:
            ctx = apply_history_noise(batch["context"].to(resolved), noise_std, generator=hist_gen)
            act = batch["action"].to(resolved)
            target = batch["target"].to(resolved)
            noises = []
            ts = []
            for _ in range(ctx.shape[0]):
                noises.append(torch.randn((1, *target.shape[1:]), generator=gen, dtype=target.dtype))
                ts.append(torch.randint(0, DEFAULT_NUM_TIMESTEPS, (1,), generator=gen, dtype=torch.int64))
            noise = torch.cat(noises, dim=0).to(resolved)
            timesteps = torch.cat(ts, dim=0).to(resolved)
            noisy_target = add_diffusion_noise(target, noise, timesteps)
            pred = model(ctx, act, noisy_target=noisy_target, timestep=timesteps)
            per_sample = F.mse_loss(pred, noise, reduction="none").mean(dim=(1, 2, 3))
            sample_mses.extend(float(v) for v in per_sample.detach().cpu().tolist())

    mse_elapsed_s = time.perf_counter() - t0

    # Evaluate masked refinement PSNR/SSIM on one window per held-out episode (up to eval_refine_samples).
    vae_instance = vae if vae is not None else SDVAE(device=str(resolved))
    latent_size = model.config.latent_size
    hole_mask = torch.zeros((latent_size, latent_size), dtype=torch.bool, device=resolved)
    hole_mask[:, (3 * latent_size) // 4 :] = True  # Right 25% turn-disocclusion hole

    stride = max(1, len(dataset) // max(1, eval_refine_samples))
    sample_indices = list(range(0, len(dataset), stride))[:eval_refine_samples]

    psnr_vs_vae: list[float] = []
    ssim_vs_vae: list[float] = []
    psnr_vs_vae_hole: list[float] = []
    ssim_vs_vae_hole: list[float] = []
    psnr_vs_raw: list[float] = []
    ssim_vs_raw: list[float] = []
    psnr_vs_raw_hole: list[float] = []
    ssim_vs_raw_hole: list[float] = []
    refine_times_ms: list[float] = []
    hole_fraction = float(hole_mask.to(torch.float32).mean().item())
    executed_steps: int | None = None
    executed_sampler: str | None = None

    for idx in sample_indices:
        sample = dataset[idx]
        ctx = sample["context"]
        target = sample["target"]
        action = int(sample["action"].item())
        ep_id = str(sample["episode_id"])
        target_pos = int(sample["t"]) + 1
        target_frame_idx = int(episodes_by_id[ep_id].frame_indices[target_pos])

        ref = refine_latents(
            model,
            ctx,
            action,
            hole_mask,
            observed_latent=target,
            num_inference_steps=num_inference_steps,
            seed=seed + idx,
            history_noise_std=noise_std,
        )
        refine_times_ms.append(float(ref["elapsed_ms"]))
        executed_steps = int(ref["renderer_metadata"]["num_inference_steps"])
        executed_sampler = str(ref["renderer_metadata"].get("sampler", "ddim"))

        dec_ref = decode_refined_frame(ref["refined_latent"], vae_instance, hole_mask=hole_mask)
        dec_tgt = decode_refined_frame(target, vae_instance)
        pixel_mask = dec_ref["generated_pixel_mask"].detach().cpu().numpy()

        ref_hwc = dec_ref["frame"].detach().cpu().clamp(-1.0, 1.0).permute(1, 2, 0).numpy()
        tgt_hwc = dec_tgt["frame"].detach().cpu().clamp(-1.0, 1.0).permute(1, 2, 0).numpy()

        psnr_vs_vae.append(psnr(tgt_hwc, ref_hwc))
        ssim_vs_vae.append(ssim(tgt_hwc, ref_hwc))
        h_psnr_vae, h_ssim_vae = compute_hole_metrics(tgt_hwc, ref_hwc, pixel_mask)
        psnr_vs_vae_hole.append(h_psnr_vae)
        ssim_vs_vae_hole.append(h_ssim_vae)

        raw_hwc = _load_raw_frame_float(raw_dir, ep_id, target_frame_idx)
        if raw_hwc is not None:
            psnr_vs_raw.append(psnr(raw_hwc, ref_hwc))
            ssim_vs_raw.append(ssim(raw_hwc, ref_hwc))
            h_psnr_raw, h_ssim_raw = compute_hole_metrics(raw_hwc, ref_hwc, pixel_mask)
            psnr_vs_raw_hole.append(h_psnr_raw)
            ssim_vs_raw_hole.append(h_ssim_raw)

    return {
        "checkpoint": str(checkpoint_path),
        "checkpoint_step": meta["step"],
        "checkpoint_episodes": len(meta.get("episodes", [])),
        "split": split,
        "episode_count": len(episode_ids),
        "windows": len(dataset),
        "device": str(resolved),
        "num_inference_steps": executed_steps or num_inference_steps,
        "sampler": executed_sampler or getattr(model, "refinement_sampler", "ddim"),
        "history_noise_std": noise_std,
        "hole_fraction": hole_fraction,
        "val_mse_mean": statistics.mean(sample_mses),
        "val_mse_std": statistics.pstdev(sample_mses) if len(sample_mses) > 1 else 0.0,
        "mse_eval_s": mse_elapsed_s,
        "refine_samples": len(sample_indices),
        "refine_mean_ms": statistics.mean(refine_times_ms) if refine_times_ms else 0.0,
        "refine_median_ms": statistics.median(refine_times_ms) if refine_times_ms else 0.0,
        "elapsed_ms": (time.perf_counter() - eval_t0) * 1000.0,
        "psnr_vs_vae_mean": statistics.mean(psnr_vs_vae),
        "ssim_vs_vae_mean": statistics.mean(ssim_vs_vae),
        "psnr_vs_vae_hole_mean": statistics.mean(psnr_vs_vae_hole),
        "ssim_vs_vae_hole_mean": statistics.mean(ssim_vs_vae_hole),
        "psnr_vs_raw_mean": statistics.mean(psnr_vs_raw) if psnr_vs_raw else None,
        "ssim_vs_raw_mean": statistics.mean(ssim_vs_raw) if ssim_vs_raw else None,
        "psnr_vs_raw_hole_mean": statistics.mean(psnr_vs_raw_hole) if psnr_vs_raw_hole else None,
        "ssim_vs_raw_hole_mean": statistics.mean(ssim_vs_raw_hole) if ssim_vs_raw_hole else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate DiT checkpoint on held-out HM3D val split.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models/checkpoints/dit_hm3d_train.pt"),
    )
    parser.add_argument("--split-path", type=Path, default=DEFAULT_SPLIT_PATH)
    parser.add_argument("--latents-dir", type=Path, default=DEFAULT_LATENTS_DIR)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--split", default="val")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-refine-samples", type=int, default=9)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--history-noise-std", type=float, default=DEFAULT_HISTORY_NOISE_STD)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    validate_history_noise_std(args.history_noise_std)

    result = evaluate_heldout_hm3d(
        args.checkpoint,
        split_path=args.split_path,
        latents_dir=args.latents_dir,
        raw_dir=args.raw_dir,
        split=args.split,
        batch_size=args.batch_size,
        eval_refine_samples=args.eval_refine_samples,
        num_inference_steps=args.steps,
        device=args.device,
        seed=args.seed,
        history_noise_std=args.history_noise_std,
    )
    print(
        f"Checkpoint: {result['checkpoint']} "
        f"(step={result['checkpoint_step']}, train_episodes={result['checkpoint_episodes']})"
    )
    print(
        f"Held-out split={result['split']}: episodes={result['episode_count']}, "
        f"windows={result['windows']}, device={result['device']}, "
        f"history_noise_std={result['history_noise_std']}"
    )
    print(
        f"Held-out diffusion MSE loss: mean={result['val_mse_mean']:.6f}, "
        f"std={result['val_mse_std']:.6f} ({result['mse_eval_s']:.2f}s)"
    )
    print(
        f"Masked hole refinement ({result['refine_samples']} samples, "
        f"hole_fraction={result['hole_fraction']:.2%}, steps={result['num_inference_steps']}, "
        f"sampler={result['sampler']}): "
        f"dit_refine_mean={result['refine_mean_ms']:.2f} ms | "
        f"dit_refine_median={result['refine_median_ms']:.2f} ms | "
        f"total_elapsed={result['elapsed_ms']:.2f} ms"
    )
    print(
        f"Full vs VAE-decoded target: PSNR={result['psnr_vs_vae_mean']:.4f} dB | "
        f"SSIM={result['ssim_vs_vae_mean']:.6f}"
    )
    print(
        f"Hole vs VAE-decoded target: PSNR={result['psnr_vs_vae_hole_mean']:.4f} dB | "
        f"SSIM={result['ssim_vs_vae_hole_mean']:.6f}"
    )
    if result["psnr_vs_raw_mean"] is not None:
        print(
            f"Full vs raw HM3D frame:     PSNR={result['psnr_vs_raw_mean']:.4f} dB | "
            f"SSIM={result['ssim_vs_raw_mean']:.6f}"
        )
        print(
            f"Hole vs raw HM3D frame:     PSNR={result['psnr_vs_raw_hole_mean']:.4f} dB | "
            f"SSIM={result['ssim_vs_raw_hole_mean']:.6f}"
        )
    else:
        print("PSNR/SSIM vs raw HM3D frame: not measured (raw PNGs not found)")
    return 0

if __name__ == "__main__":
    sys.exit(main())
