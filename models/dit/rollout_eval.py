"""Deterministic open-loop autoregressive rollout evaluation for ActionConditionedDiT.

Rollout definition (sibling module to ``models/dit/eval_hm3d.py``):
    - Start index: ``start_idx = context_len - 1`` (``3`` for ``N=4``), seeded with the
      episode's first ``N`` ground-truth latents ``latents[0:N]``.
    - Open-loop step: runs ``refine_latents`` with an all-``True`` ``[latent_size, latent_size]``
      mask (pure generative DDIM step over ``--steps`` iterations, zero GT pixel leakage)
      and appends the predicted latent to the rolling ``N``-frame context window.
    - Action policy: uses ``episode.actions[pos]`` while ``pos < T`` (``56`` grounded steps
      on ``60``-frame episodes). After ground truth ends (``pos >= T``, e.g. steps ``56..99``
      in a ``100``-step rollout), uses deterministic ``"repeat_last"`` (``episode.actions[-1]``).
    - Frozen metric formulas:
        * Grounded latent MSE (``pos < T``): ``mean((pred_k - gt_pos) ** 2)``.
        * Step-to-step latent drift (all steps ``k >= 1``): ``mean((pred_k - pred_{k-1}) ** 2)``.
        * Grounded decoded quality (``pos < T``): full-frame ``128x128`` PSNR/SSIM and
          right-25% region (``hole_fraction = 0.25``) PSNR/SSIM vs VAE target and raw frame
          looked up via ``episode.frame_indices[pos]``.
"""

from __future__ import annotations

import argparse
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch

from models.dit.checkpoint import load_checkpoint
from models.dit.eval_hm3d import (
    DEFAULT_LATENTS_DIR,
    DEFAULT_RAW_DIR,
    DEFAULT_SPLIT_PATH,
    _load_raw_frame_float,
    compute_hole_metrics,
    load_split_episode_ids,
)
from models.dit.history_noise import (
    DEFAULT_HISTORY_NOISE_STD,
    validate_history_noise_std,
)
from models.dit.refine import decode_refined_frame, refine_latents
from models.vae.metrics import psnr, ssim
from models.vae.sdvae import SDVAE
from training.dataset import EpisodeLatents

ACTION_POLICY_AFTER_GT = "repeat_last"


def _rollout_episode(
    model: Any,
    episode: EpisodeLatents,
    horizon: int,
    *,
    num_inference_steps: int,
    seed: int,
    vae: SDVAE,
    raw_dir: Path,
    decode_every: int,
    history_noise_std: float = DEFAULT_HISTORY_NOISE_STD,
) -> dict[str, Any]:
    """Run one open-loop rollout of length ``horizon`` on ``episode``."""
    device = next(model.parameters()).device
    context_len = model.config.context_frames
    if len(episode) < context_len:
        raise ValueError(
            f"Episode {episode.episode_id!r} has {len(episode)} frames; "
            f"needs at least context_frames={context_len}"
        )

    latent_size = model.config.latent_size
    full_gen_mask = torch.ones((latent_size, latent_size), dtype=torch.bool, device=device)
    eval_region_mask = torch.zeros((latent_size, latent_size), dtype=torch.bool, device=device)
    eval_region_mask[:, (3 * latent_size) // 4 :] = True

    ctx = torch.from_numpy(episode.latents[:context_len]).to(device=device, dtype=torch.float32)
    prev_pred: torch.Tensor | None = None
    executed_steps: int | None = None

    grounded_mses: list[float] = []
    drift_mses: list[float] = []
    full_psnr_vae: list[float] = []
    full_ssim_vae: list[float] = []
    hole_psnr_vae: list[float] = []
    hole_ssim_vae: list[float] = []
    full_psnr_raw: list[float] = []
    full_ssim_raw: list[float] = []
    hole_psnr_raw: list[float] = []
    hole_ssim_raw: list[float] = []

    for step_idx in range(horizon):
        target_pos = context_len + step_idx
        has_gt = target_pos < len(episode)
        action = int(episode.actions[target_pos]) if has_gt else int(episode.actions[-1])

        ref = refine_latents(
            model,
            ctx,
            action,
            full_gen_mask,
            observed_latent=ctx[-1],
            num_inference_steps=num_inference_steps,
            seed=seed + step_idx,
            history_noise_std=history_noise_std,
        )
        pred = ref["refined_latent"]
        executed_steps = int(ref["renderer_metadata"]["num_inference_steps"])

        if prev_pred is not None:
            drift_mses.append(float(torch.mean((pred - prev_pred) ** 2).item()))
        prev_pred = pred

        if has_gt:
            gt_latent = torch.from_numpy(episode.latents[target_pos]).to(
                device=device, dtype=torch.float32
            )
            grounded_mses.append(float(torch.mean((pred - gt_latent) ** 2).item()))

            if step_idx % decode_every == 0:
                dec_pred = decode_refined_frame(pred, vae, hole_mask=eval_region_mask)
                dec_gt = decode_refined_frame(gt_latent, vae)
                px_mask = dec_pred["generated_pixel_mask"].detach().cpu().numpy()

                pred_hwc = dec_pred["frame"].detach().cpu().clamp(-1.0, 1.0).permute(1, 2, 0).numpy()
                gt_hwc = dec_gt["frame"].detach().cpu().clamp(-1.0, 1.0).permute(1, 2, 0).numpy()

                full_psnr_vae.append(psnr(gt_hwc, pred_hwc))
                full_ssim_vae.append(ssim(gt_hwc, pred_hwc))
                hp_v, hs_v = compute_hole_metrics(gt_hwc, pred_hwc, px_mask)
                hole_psnr_vae.append(hp_v)
                hole_ssim_vae.append(hs_v)

                raw_idx = int(episode.frame_indices[target_pos])
                raw_hwc = _load_raw_frame_float(raw_dir, episode.episode_id, raw_idx)
                if raw_hwc is not None:
                    full_psnr_raw.append(psnr(raw_hwc, pred_hwc))
                    full_ssim_raw.append(ssim(raw_hwc, pred_hwc))
                    hp_r, hs_r = compute_hole_metrics(raw_hwc, pred_hwc, px_mask)
                    hole_psnr_raw.append(hp_r)
                    hole_ssim_raw.append(hs_r)

        ctx = torch.cat([ctx[1:], pred.unsqueeze(0)], dim=0)

    def _mean_std(vals: list[float]) -> tuple[float | None, float | None]:
        if not vals:
            return None, None
        return statistics.mean(vals), (statistics.pstdev(vals) if len(vals) > 1 else 0.0)

    mse_m, mse_s = _mean_std(grounded_mses)
    drift_m, drift_s = _mean_std(drift_mses)
    fpv_m, _ = _mean_std(full_psnr_vae)
    fsv_m, _ = _mean_std(full_ssim_vae)
    hpv_m, _ = _mean_std(hole_psnr_vae)
    hsv_m, _ = _mean_std(hole_ssim_vae)
    fpr_m, _ = _mean_std(full_psnr_raw)
    fsr_m, _ = _mean_std(full_ssim_raw)
    hpr_m, _ = _mean_std(hole_psnr_raw)
    hsr_m, _ = _mean_std(hole_ssim_raw)

    return {
        "episode_id": episode.episode_id,
        "horizon": horizon,
        "start_index": context_len - 1,
        "grounded_steps": len(grounded_mses),
        "unsupervised_steps": horizon - len(grounded_mses),
        "executed_steps": executed_steps or num_inference_steps,
        "latent_mse_mean": mse_m,
        "latent_mse_std": mse_s,
        "drift_mse_mean": drift_m,
        "drift_mse_std": drift_s,
        "full_psnr_vae_mean": fpv_m,
        "full_ssim_vae_mean": fsv_m,
        "hole_psnr_vae_mean": hpv_m,
        "hole_ssim_vae_mean": hsv_m,
        "full_psnr_raw_mean": fpr_m,
        "full_ssim_raw_mean": fsr_m,
        "hole_psnr_raw_mean": hpr_m,
        "hole_ssim_raw_mean": hsr_m,
    }


def evaluate_rollouts(
    checkpoint_path: Path,
    *,
    horizons: tuple[int, ...] | list[int] = (30, 100),
    split_path: Path = DEFAULT_SPLIT_PATH,
    latents_dir: Path = DEFAULT_LATENTS_DIR,
    raw_dir: Path = DEFAULT_RAW_DIR,
    split: str = "val",
    num_inference_steps: int = 8,
    decode_every: int = 10,
    max_episodes: int | None = None,
    device: str = "auto",
    seed: int = 42,
    vae: SDVAE | None = None,
    history_noise_std: float = DEFAULT_HISTORY_NOISE_STD,
) -> dict[str, Any]:
    """Run deterministic open-loop rollouts across ``split`` for each horizon in ``horizons``."""
    noise_std = validate_history_noise_std(history_noise_std)
    episode_ids = load_split_episode_ids(split_path, split=split)
    if max_episodes is not None:
        episode_ids = episode_ids[:max_episodes]
    latent_paths = [latents_dir / f"{ep_id}.npz" for ep_id in episode_ids]
    missing = [str(p) for p in latent_paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing latent files for rollout: {missing}")

    model, meta = load_checkpoint(checkpoint_path, device=device)
    resolved = next(model.parameters()).device
    vae_instance = vae if vae is not None else SDVAE(device=str(resolved))
    episodes = [EpisodeLatents(path) for path in latent_paths]

    t0 = time.perf_counter()
    horizon_results: dict[int, dict[str, Any]] = {}

    for horizon in horizons:
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")
        per_ep = [
            _rollout_episode(
                model,
                ep,
                horizon,
                num_inference_steps=num_inference_steps,
                seed=seed + ep_idx * 10_000,
                vae=vae_instance,
                raw_dir=raw_dir,
                decode_every=max(1, decode_every),
                history_noise_std=noise_std,
            )
            for ep_idx, ep in enumerate(episodes)
        ]

        def _agg(key: str, rows: list[dict[str, Any]] = per_ep) -> tuple[float | None, float | None]:
            vals = [float(r[key]) for r in rows if r[key] is not None]
            if not vals:
             return None, None
            return statistics.mean(vals), (statistics.pstdev(vals) if len(vals) > 1 else 0.0)

        mse_m, mse_s = _agg("latent_mse_mean")
        drift_m, drift_s = _agg("drift_mse_mean")
        fpv_m, _ = _agg("full_psnr_vae_mean")
        fsv_m, _ = _agg("full_ssim_vae_mean")
        hpv_m, _ = _agg("hole_psnr_vae_mean")
        hsv_m, _ = _agg("hole_ssim_vae_mean")
        fpr_m, _ = _agg("full_psnr_raw_mean")
        fsr_m, _ = _agg("full_ssim_raw_mean")
        hpr_m, _ = _agg("hole_psnr_raw_mean")
        hsr_m, _ = _agg("hole_ssim_raw_mean")

        horizon_results[horizon] = {
            "horizon": horizon,
            "grounded_steps_per_ep": [r["grounded_steps"] for r in per_ep],
            "unsupervised_steps_per_ep": [r["unsupervised_steps"] for r in per_ep],
            "executed_steps": per_ep[0]["executed_steps"],
            "per_episode": per_ep,
            "latent_mse_mean": mse_m,
            "latent_mse_std": mse_s,
            "drift_mse_mean": drift_m,
            "drift_mse_std": drift_s,
            "full_psnr_vae_mean": fpv_m,
            "full_ssim_vae_mean": fsv_m,
            "hole_psnr_vae_mean": hpv_m,
            "hole_ssim_vae_mean": hsv_m,
            "full_psnr_raw_mean": fpr_m,
            "full_ssim_raw_mean": fsr_m,
            "hole_psnr_raw_mean": hpr_m,
            "hole_ssim_raw_mean": hsr_m,
        }

    return {
        "checkpoint": str(checkpoint_path),
        "checkpoint_step": meta["step"],
        "host": platform.node() or platform.processor() or "unknown",
        "device": str(resolved),
        "split": split,
        "episode_count": len(episodes),
        "context_frames": model.config.context_frames,
        "start_index": model.config.context_frames - 1,
        "post_gt_action_policy": ACTION_POLICY_AFTER_GT,
        "num_inference_steps": num_inference_steps,
        "sampler": getattr(model, "refinement_sampler", "ddim"),
        "history_noise_std": noise_std,
        "seed": seed,
        "elapsed_s": time.perf_counter() - t0,
        "horizons": horizon_results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Open-loop DiT rollout evaluation on HM3D.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models/checkpoints/dit_hm3d_train.pt"),
    )
    parser.add_argument("--rollout-horizons", type=int, nargs="+", default=[30, 100])
    parser.add_argument("--split-path", type=Path, default=DEFAULT_SPLIT_PATH)
    parser.add_argument("--latents-dir", type=Path, default=DEFAULT_LATENTS_DIR)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--split", default="val")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--decode-every", type=int, default=10)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--history-noise-std", type=float, default=DEFAULT_HISTORY_NOISE_STD)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    validate_history_noise_std(args.history_noise_std)

    out = evaluate_rollouts(
        args.checkpoint,
        horizons=args.rollout_horizons,
        split_path=args.split_path,
        latents_dir=args.latents_dir,
        raw_dir=args.raw_dir,
        split=args.split,
        num_inference_steps=args.steps,
        decode_every=args.decode_every,
        max_episodes=args.max_episodes,
        device=args.device,
        seed=args.seed,
        history_noise_std=args.history_noise_std,
    )

    print(
        f"Checkpoint: {out['checkpoint']} (step={out['checkpoint_step']}, "
        f"host={out['host']}, device={out['device']})"
    )
    print(
        f"Split={out['split']} ({out['episode_count']} eps), start_idx={out['start_index']}, "
        f"steps={out['num_inference_steps']}, sampler={out['sampler']}, "
        f"post_gt_policy={out['post_gt_action_policy']}, "
        f"history_noise_std={out['history_noise_std']}, seed={out['seed']} ({out['elapsed_s']:.2f}s)"
    )
    for h, res in out["horizons"].items():
        print(
            f"[H={h}] grounded_steps={res['grounded_steps_per_ep'][0]} "
            f"unsupervised={res['unsupervised_steps_per_ep'][0]} "
            f"executed_steps={res['executed_steps']} | "
            f"latent_mse={res['latent_mse_mean']:.6f}±{res['latent_mse_std']:.6f} | "
            f"drift={res['drift_mse_mean']:.6f}±{res['drift_mse_std']:.6f}"
        )
        if res["full_psnr_vae_mean"] is not None:
            print(
                f"      vs VAE: full=({res['full_psnr_vae_mean']:.2f} dB, {res['full_ssim_vae_mean']:.4f}) | "
                f"25%-region=({res['hole_psnr_vae_mean']:.2f} dB, {res['hole_ssim_vae_mean']:.4f})"
            )
        if res["full_psnr_raw_mean"] is not None:
            print(
                f"      vs RAW: full=({res['full_psnr_raw_mean']:.2f} dB, {res['full_ssim_raw_mean']:.4f}) | "
                f"25%-region=({res['hole_psnr_raw_mean']:.2f} dB, {res['hole_ssim_raw_mean']:.4f})"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())