"""Masked DiT hole refinement for unobserved renderer regions.

Mask interface agreement (aligned with ``backend/app/render.py``):
    - ``backend/app/render.py`` renders ``512x512`` RGB frames with ``_BACKGROUND = (12, 13, 14)``
      representing unobserved holes, while ``ActionConditionedDiT`` operates on the frozen
      Week 1 SD VAE latent grid (``16x16`` for ``128x128`` frames, spatial factor ``8``).
    - ``hole_mask`` uses ``True`` for unobserved holes to be synthesized by the DiT and
      ``False`` for observed regions that must be preserved verbatim.
    - Callers may pass either a ``[16, 16]`` latent-grid boolean mask or a pixel-grid
      boolean mask at ``128x128`` (``8x`` downsample) or ``512x512`` (``32x`` downsample).
      Pixel masks are max-pooled per latent cell so any unobserved pixel marks that
      latent cell as a hole. The dataset ``.npz`` latent schema is unchanged.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from models.dit.checkpoint import (
    DEFAULT_CONSISTENCY_SIGMA_DATA,
    DEFAULT_REFINEMENT_SAMPLER,
    load_checkpoint,
    validate_consistency_sigma_data,
    validate_refinement_sampler,
)
from models.dit.history_noise import (
    DEFAULT_HISTORY_NOISE_STD,
    apply_history_noise,
    validate_history_noise_std,
)
from models.dit.model import ActionConditionedDiT
from models.dit.smoke import DEFAULT_NUM_TIMESTEPS
from models.vae.latent_io import REQUIRED_KEYS, load_latents
from models.vae.sdvae import SDVAE
from training.dataset import ContextWindowDataset, EpisodeLatents

GENERATED_REGION_LABEL = (
    "generated (DiT hole refinement; unobserved regions synthesized, not ground truth)"
)
RENDERER_BACKGROUND_RGB = (12, 13, 14)


def downsample_hole_mask(
    hole_mask: torch.Tensor,
    latent_size: int = 16,
) -> torch.Tensor:
    """Validate and align a boolean hole mask onto ``[B_or_1, 1, latent_size, latent_size]``."""
    if not isinstance(hole_mask, torch.Tensor):
        raise TypeError(f"hole_mask must be a torch.Tensor, got {type(hole_mask).__name__}")
    if hole_mask.dtype != torch.bool:
        raise ValueError(f"hole_mask must have dtype torch.bool, got {hole_mask.dtype}")
    if hole_mask.ndim == 2:
        mask_4d = hole_mask.unsqueeze(0).unsqueeze(0)
    elif hole_mask.ndim == 3:
        mask_4d = hole_mask.unsqueeze(1)
    elif hole_mask.ndim == 4 and hole_mask.shape[1] == 1:
        mask_4d = hole_mask
    else:
        raise ValueError(
            "hole_mask must have shape [H, W], [B, H, W], or [B, 1, H, W], "
            f"got {tuple(hole_mask.shape)}"
        )

    _, _, height, width = mask_4d.shape
    if height < latent_size or width < latent_size:
        raise ValueError(
            f"hole_mask spatial size {(height, width)} cannot be smaller than latent_size {latent_size}"
        )
    if height == latent_size and width == latent_size:
        return mask_4d

    if height % latent_size == 0 and width % latent_size == 0 and height == width:
        scale = height // latent_size
        pooled = F.max_pool2d(mask_4d.to(torch.float32), kernel_size=scale, stride=scale)
        return pooled > 0.0

    raise ValueError(
        f"hole_mask spatial size {(height, width)} must match latent_size {latent_size} "
        f"or be an integer square multiple (e.g. 128x128 or 512x512)"
    )


def hole_mask_from_render_frame(
    frame_rgb: np.ndarray,
    *,
    background: tuple[int, int, int] = RENDERER_BACKGROUND_RGB,
    latent_size: int = 16,
) -> torch.Tensor:
    """Build a ``[latent_size, latent_size]`` boolean hole mask from a rendered RGB frame."""
    if not isinstance(frame_rgb, np.ndarray) or frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3:
        raise ValueError("frame_rgb must be an [H, W, 3] numpy array")
    bg = np.asarray(background, dtype=frame_rgb.dtype)
    pixel_hole = np.all(frame_rgb == bg, axis=-1)
    latent_mask = downsample_hole_mask(torch.from_numpy(pixel_hole), latent_size=latent_size)
    return latent_mask.squeeze(0).squeeze(0)


def _compute_alphas_cumprod(num_timesteps: int, device: torch.device) -> torch.Tensor:
    betas = torch.linspace(1e-4, 0.02, num_timesteps, device=device, dtype=torch.float32)
    return torch.cumprod(1.0 - betas, dim=0)


def _resolve_refinement_sampler(model: ActionConditionedDiT, sampler: str | None) -> str:
    if sampler is None:
        sampler = getattr(model, "refinement_sampler", DEFAULT_REFINEMENT_SAMPLER)
    return validate_refinement_sampler(sampler)


def _resolve_consistency_sigma_data(
    model: ActionConditionedDiT, sigma_data: float | None
) -> float:
    if sigma_data is None:
        sigma_data = getattr(model, "consistency_sigma_data", DEFAULT_CONSISTENCY_SIGMA_DATA)
    return validate_consistency_sigma_data(sigma_data)


def consistency_x0(
    model: ActionConditionedDiT,
    context: torch.Tensor,
    action: torch.Tensor,
    x_t: torch.Tensor,
    timestep: torch.Tensor | int,
    alphas_cumprod: torch.Tensor,
    sigma_data: float = DEFAULT_CONSISTENCY_SIGMA_DATA,
) -> torch.Tensor:
    """EDM-style consistency output f_theta(x_t, t) -> x0 (boundary f(x0, 0) = x0)."""
    sigma_data = validate_consistency_sigma_data(sigma_data)
    if not torch.is_tensor(timestep):
        timestep = torch.full(
            (context.shape[0],), int(timestep), dtype=torch.int64, device=context.device
        )
    timestep = timestep.to(device=context.device, dtype=torch.int64)
    a = alphas_cumprod[timestep].view(-1, 1, 1, 1)
    sqrt_a = torch.sqrt(a)
    sigma = torch.sqrt((1.0 - a) / a)
    eps = model(context, action, noisy_target=x_t, timestep=timestep)
    y = x_t / sqrt_a
    x0_hat = (x_t - torch.sqrt(1.0 - a) * eps) / sqrt_a
    c_skip = (sigma_data**2) / (sigma**2 + sigma_data**2)
    c_out = sigma * sigma_data / torch.sqrt(sigma**2 + sigma_data**2)
    return c_skip * y + c_out * x0_hat


def refine_latents(
    model: ActionConditionedDiT,
    context: torch.Tensor,
    action: torch.Tensor | int,
    hole_mask: torch.Tensor,
    *,
    observed_latent: torch.Tensor | None = None,
    renderer_metadata: dict[str, Any] | None = None,
    num_inference_steps: int = 8,
    seed: int = 42,
    history_noise_std: float = DEFAULT_HISTORY_NOISE_STD,
    sampler: str | None = None,
    sigma_data: float | None = None,
) -> dict[str, Any]:
    """Synthesize unobserved hole regions while preserving observed latents verbatim.

    ``sampler=None`` uses the checkpoint metadata attached by ``load_checkpoint``
    (``ddim`` for legacy diffusion checkpoints, ``consistency`` for distilled students).
    """
    if num_inference_steps < 1:
        raise ValueError(f"num_inference_steps must be >= 1, got {num_inference_steps}")
    noise_std = validate_history_noise_std(history_noise_std)
    sampler_name = _resolve_refinement_sampler(model, sampler)
    sigma_value = _resolve_consistency_sigma_data(model, sigma_data)

    model.eval()
    device = next(model.parameters()).device
    latent_size = model.config.latent_size

    unbatched = context.ndim == 4
    ctx_in = context.unsqueeze(0) if unbatched else context
    if ctx_in.ndim != 5:
        raise ValueError(
            f"context must be [N, C, H, W] or [B, N, C, H, W], got {tuple(context.shape)}"
        )
    bsz, _n, channels, height, width = ctx_in.shape
    ctx_in = ctx_in.to(device=device, dtype=torch.float32)

    if observed_latent is None:
        obs = ctx_in[:, -1].clone()
    else:
        if not isinstance(observed_latent, torch.Tensor):
            raise TypeError(
                f"observed_latent must be a torch.Tensor, got {type(observed_latent).__name__}"
            )
        obs = (
            observed_latent.unsqueeze(0)
            if unbatched and observed_latent.ndim == 3
            else observed_latent
        )
        if obs.shape != (bsz, channels, height, width):
            raise ValueError(
                f"observed_latent must have shape {(bsz, channels, height, width)}, "
                f"got {tuple(obs.shape)}"
            )
        if not torch.isfinite(obs).all():
            raise ValueError("observed_latent must not contain NaN or Inf values")
        obs = obs.to(device=device, dtype=torch.float32)

    hist_gen = torch.Generator(device="cpu").manual_seed(seed + 10_000)
    ctx_in = apply_history_noise(ctx_in, noise_std, generator=hist_gen)

    mask_4d = downsample_hole_mask(hole_mask, latent_size=latent_size).to(device=device)
    if mask_4d.shape[0] == 1 and bsz > 1:
        mask_4d = mask_4d.expand(bsz, 1, latent_size, latent_size)
    elif mask_4d.shape[0] != bsz:
        raise ValueError(
            f"hole_mask batch size {mask_4d.shape[0]} does not match context batch size {bsz}"
        )
    mask_float = mask_4d.to(torch.float32)

    if isinstance(action, bool):
        raise TypeError("action must be int or integer torch.Tensor, got bool")
    if isinstance(action, int):
        act_tensor = torch.full((bsz,), action, dtype=torch.int64, device=device)
    elif isinstance(action, torch.Tensor):
        if action.dtype == torch.bool or action.is_floating_point() or action.is_complex():
            raise TypeError(f"action tensor must have integer dtype, got {action.dtype}")
        act_tensor = action.to(device=device, dtype=torch.int64)
        if act_tensor.ndim == 0 and unbatched:
            act_tensor = act_tensor.unsqueeze(0)
    else:
        raise TypeError(f"action must be int or torch.Tensor, got {type(action).__name__}")

    t_start = time.perf_counter()
    alphas_cumprod = _compute_alphas_cumprod(DEFAULT_NUM_TIMESTEPS, device)
    # Inference with S steps uses S grid points (the last is the t=0 boundary).
    # Consistency training with --n-timesteps 3 produces the same 4-point grid
    # [999, 666, 333, 0]; see models/dit/train_consistency.py schedule convention.
    step_indices = torch.linspace(
        DEFAULT_NUM_TIMESTEPS - 1, 0, steps=num_inference_steps, dtype=torch.int64
    )

    gen = torch.Generator(device="cpu").manual_seed(seed)
    x_t = torch.randn(obs.shape, generator=gen, dtype=torch.float32).to(device)
    obs_noise = torch.randn(obs.shape, generator=gen, dtype=torch.float32).to(device)

    with torch.no_grad():
        for idx, t_step in enumerate(step_indices):
            t_val = int(t_step.item())
            t_batch = torch.full((bsz,), t_val, dtype=torch.int64, device=device)
            if sampler_name == "ddim":
                pred_eps = model(ctx_in, act_tensor, noisy_target=x_t, timestep=t_batch)

                alpha_bar_t = alphas_cumprod[t_val].view(1, 1, 1, 1)
                x0_pred = (
                    x_t - torch.sqrt(1.0 - alpha_bar_t) * pred_eps
                ) / torch.sqrt(alpha_bar_t)
                x0_pred = x0_pred.clamp(-10.0, 10.0)

                if idx + 1 < len(step_indices):
                    t_prev = int(step_indices[idx + 1].item())
                    alpha_bar_prev = alphas_cumprod[t_prev].view(1, 1, 1, 1)
                    x_prev_gen = (
                        torch.sqrt(alpha_bar_prev) * x0_pred
                        + torch.sqrt(1.0 - alpha_bar_prev) * pred_eps
                    )
                    x_prev_known = (
                        torch.sqrt(alpha_bar_prev) * obs
                        + torch.sqrt(1.0 - alpha_bar_prev) * obs_noise
                    )
                    x_t = mask_float * x_prev_gen + (1.0 - mask_float) * x_prev_known
                else:
                    x_t = mask_float * x0_pred + (1.0 - mask_float) * obs
            else:
                x0_pred = consistency_x0(
                    model, ctx_in, act_tensor, x_t, t_batch, alphas_cumprod, sigma_value
                ).clamp(-10.0, 10.0)

                if idx + 1 < len(step_indices):
                    t_prev = int(step_indices[idx + 1].item())
                    alpha_bar_prev = alphas_cumprod[t_prev].view(1, 1, 1, 1)
                    z = torch.randn(obs.shape, generator=gen, dtype=torch.float32).to(device)
                    x_prev_gen = (
                        torch.sqrt(alpha_bar_prev) * x0_pred
                        + torch.sqrt(1.0 - alpha_bar_prev) * z
                    )
                    x_prev_known = (
                        torch.sqrt(alpha_bar_prev) * obs
                        + torch.sqrt(1.0 - alpha_bar_prev) * obs_noise
                    )
                    x_t = mask_float * x_prev_gen + (1.0 - mask_float) * x_prev_known
                else:
                    x_t = mask_float * x0_pred + (1.0 - mask_float) * obs

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    refined = x_t.squeeze(0) if unbatched else x_t
    out_mask = mask_4d.squeeze(0).squeeze(0) if unbatched else mask_4d

    meta = dict(renderer_metadata) if renderer_metadata is not None else {}
    meta["generated_label"] = GENERATED_REGION_LABEL
    meta["hole_fraction"] = float(out_mask.to(torch.float32).mean().item())
    meta["num_inference_steps"] = num_inference_steps
    meta["seed"] = seed
    meta["history_noise_std"] = noise_std
    meta["sampler"] = sampler_name
    if sampler_name == "consistency":
        meta["sigma_data"] = sigma_value

    return {
        "refined_latent": refined,
        "hole_mask": out_mask,
        "generated_label": GENERATED_REGION_LABEL,
        "hole_fraction": meta["hole_fraction"],
        "renderer_metadata": meta,
        "elapsed_ms": elapsed_ms,
    }


def decode_refined_frame(
    refined_latent: torch.Tensor,
    vae: SDVAE,
    *,
    hole_mask: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Decode refined latent `[4, h, w]` or `[B, 4, h, w]` with `SDVAE` and label pixels."""
    unbatched = refined_latent.ndim == 3
    lat_4d = refined_latent.unsqueeze(0) if unbatched else refined_latent
    if lat_4d.ndim != 4 or lat_4d.shape[1] != 4:
        raise ValueError(
            f"refined_latent must have shape [4, h, w] or [B, 4, h, w], "
            f"got {tuple(refined_latent.shape)}"
        )

    decoded = vae.decode(lat_4d)
    frame_out = decoded.squeeze(0) if unbatched else decoded

    pixel_mask = None
    if hole_mask is not None:
        m_4d = downsample_hole_mask(hole_mask, latent_size=lat_4d.shape[2])
        up = F.interpolate(
            m_4d.to(torch.float32),
            size=(decoded.shape[2], decoded.shape[3]),
            mode="nearest",
        ) > 0.0
        pixel_mask = up.squeeze(0).squeeze(0) if unbatched else up

    return {
        "frame": frame_out,
        "generated_pixel_mask": pixel_mask,
        "generated_label": GENERATED_REGION_LABEL,
    }


def _tensor_to_uint8(chw: torch.Tensor) -> np.ndarray:
    img = chw.detach().cpu().clamp(-1.0, 1.0)
    img = ((img + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8)
    return img.permute(1, 2, 0).numpy()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run DiT hole refinement on a saved checkpoint.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models/checkpoints/dit_hm3d_smoke.pt"),
    )
    parser.add_argument(
        "--latents",
        type=Path,
        default=Path("dataset/processed/latents/ep_1001.npz"),
    )
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--sampler", choices=("auto", "ddim", "consistency"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--action", type=int, default=3)
    parser.add_argument("--history-noise-std", type=float, default=DEFAULT_HISTORY_NOISE_STD)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--decode", action="store_true")
    parser.add_argument(
        "--preview-out",
        type=Path,
        default=Path("models/vae/outputs/refine_preview.png"),
    )
    args = parser.parse_args(argv)
    validate_history_noise_std(args.history_noise_std)

    raw = load_latents(args.latents)
    assert set(raw.keys()) == set(REQUIRED_KEYS)
    ep = EpisodeLatents(args.latents)
    dataset = ContextWindowDataset([ep], context=4)
    sample = dataset[0]

    context = sample["context"]
    target = sample["target"]
    model, meta = load_checkpoint(args.checkpoint, device=args.device)

    # Synthetic right-side hole (e.g. disocclusion after TURN_LEFT/TURN_RIGHT at 512x512).
    pixel_hole_512 = torch.zeros((512, 512), dtype=torch.bool)
    pixel_hole_512[:, 384:] = True

    result = refine_latents(
        model,
        context,
        args.action,
        pixel_hole_512,
        observed_latent=target,
        renderer_metadata={"render_size": [512, 512], "source_episode": ep.episode_id},
        num_inference_steps=args.steps,
        seed=args.seed,
        history_noise_std=args.history_noise_std,
        sampler=None if args.sampler == "auto" else args.sampler,
    )

    refined = result["refined_latent"]
    latent_mask = result["hole_mask"]
    outside_diff = (refined[:, ~latent_mask] - target[:, ~latent_mask]).abs().max().item()
    inside_diff = (refined[:, latent_mask] - target[:, latent_mask]).abs().mean().item()

    print(
        f"Checkpoint: {args.checkpoint} (step={meta['step']}, "
        f"sampler={result['renderer_metadata']['sampler']})"
    )
    print(f"Context shape: {tuple(context.shape)}, Refined shape: {tuple(refined.shape)}")
    print(f"Latent hole mask shape: {tuple(latent_mask.shape)}, hole_fraction={result['hole_fraction']:.3f}")
    print(f"Outside-hole max abs diff: {outside_diff:.8f}")
    print(f"Inside-hole mean abs diff: {inside_diff:.6f}")
    print(f"Generated label: {result['generated_label']}")
    print(f"Refinement latency: {result['elapsed_ms']:.2f} ms")

    if args.decode:
        vae = SDVAE(device=args.device)
        decoded_ref = decode_refined_frame(refined, vae, hole_mask=latent_mask)
        decoded_obs = decode_refined_frame(target, vae)
        ref_u8 = _tensor_to_uint8(decoded_ref["frame"])
        obs_u8 = _tensor_to_uint8(decoded_obs["frame"])
        masked_u8 = obs_u8.copy()
        gen_px = decoded_ref["generated_pixel_mask"].cpu().numpy()
        masked_u8[gen_px] = np.array(RENDERER_BACKGROUND_RGB, dtype=np.uint8)
        triptych = np.concatenate([obs_u8, masked_u8, ref_u8], axis=1)
        args.preview_out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(triptych).save(args.preview_out)
        print(
            f"Decoded frame shape: {tuple(decoded_ref['frame'].shape)}, "
            f"saved preview: {args.preview_out}"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
