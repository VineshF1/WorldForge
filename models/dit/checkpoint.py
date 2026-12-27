"""Checkpoint reloading and action-conditioning verification for `ActionConditionedDiT`."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import torch

from models.dit.model import ActionConditionedDiT, DiTConfig
from models.dit.smoke import DEFAULT_NUM_TIMESTEPS, add_diffusion_noise
from models.vae.latent_io import REQUIRED_KEYS, load_latents
from training.dataset import ContextWindowDataset, EpisodeLatents

REQUIRED_CHECKPOINT_KEYS = ("model_state_dict", "config", "step", "seed")
VALID_REFINEMENT_SAMPLERS = ("ddim", "consistency")
DEFAULT_REFINEMENT_SAMPLER = "ddim"
DEFAULT_CONSISTENCY_SIGMA_DATA = 0.7


def validate_refinement_sampler(sampler: Any) -> str:
    """Validate a checkpoint refinement sampler name (``ddim`` or ``consistency``)."""
    if not isinstance(sampler, str) or sampler not in VALID_REFINEMENT_SAMPLERS:
        raise ValueError(
            f"sampler must be one of {VALID_REFINEMENT_SAMPLERS}, got {sampler!r}"
        )
    return sampler


def validate_consistency_sigma_data(sigma_data: Any) -> float:
    """Validate the positive EDM sigma_data used by the consistency sampler."""
    if isinstance(sigma_data, bool) or not isinstance(sigma_data, (int, float)):
        raise TypeError(f"sigma_data must be a positive finite number, got {sigma_data!r}")
    value = float(sigma_data)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"sigma_data must be a positive finite number, got {sigma_data!r}")
    return value


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def load_checkpoint(
    checkpoint_path: str | Path,
    *,
    device: str = "auto",
) -> tuple[ActionConditionedDiT, dict[str, Any]]:
    """Reload a saved DiT checkpoint into eval mode and return `(model, metadata)`."""
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")

    resolved = _resolve_device(device)
    payload = torch.load(ckpt_file, map_location=resolved, weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError(f"Checkpoint payload must be a dict, got {type(payload).__name__}")

    missing = [key for key in REQUIRED_CHECKPOINT_KEYS if key not in payload]
    if missing:
        raise ValueError(f"Checkpoint {ckpt_file} is missing required keys: {missing}")

    sampler = validate_refinement_sampler(
        payload.get("sampler", DEFAULT_REFINEMENT_SAMPLER)
    )
    sigma_data = validate_consistency_sigma_data(
        payload.get("sigma_data", DEFAULT_CONSISTENCY_SIGMA_DATA)
    )
    payload.setdefault("sampler", sampler)
    payload.setdefault("sigma_data", sigma_data)

    cfg = DiTConfig(**payload["config"])
    model = ActionConditionedDiT(cfg).to(resolved)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    # Refinement metadata comes from the checkpoint itself so a consistency student
    # uses its sampler by default without affecting older DDIM diffusion checkpoints.
    model.refinement_sampler = sampler
    model.consistency_sigma_data = sigma_data
    return model, payload


def verify_action_conditioning(
    model: ActionConditionedDiT,
    context: torch.Tensor,
    *,
    noisy_target: torch.Tensor | None = None,
    timestep: torch.Tensor | int = 50,
    action_a: int = 3,
    action_b: int = 4,
) -> dict[str, Any]:
    """Run identical context/noise/timestep with two canonical actions and quantify the delta."""
    model.eval()
    device = next(model.parameters()).device
    ctx = context.to(device)
    bsz = 1 if ctx.ndim == 4 else ctx.shape[0]

    act_a_tensor = torch.full((bsz,), action_a, dtype=torch.int64, device=device)
    act_b_tensor = torch.full((bsz,), action_b, dtype=torch.int64, device=device)
    if ctx.ndim == 4:
        act_a_tensor = act_a_tensor.squeeze(0)
        act_b_tensor = act_b_tensor.squeeze(0)

    with torch.no_grad():
        out_a = model(ctx, act_a_tensor, noisy_target=noisy_target, timestep=timestep)
        out_b = model(ctx, act_b_tensor, noisy_target=noisy_target, timestep=timestep)

    delta = out_a - out_b
    return {
        "action_a": action_a,
        "action_b": action_b,
        "out_shape": tuple(out_a.shape),
        "out_a_mean": float(out_a.mean().item()),
        "out_a_std": float(out_a.std().item()),
        "out_b_mean": float(out_b.mean().item()),
        "out_b_std": float(out_b.std().item()),
        "max_abs_diff": float(delta.abs().max().item()),
        "mean_abs_diff": float(delta.abs().mean().item()),
        "l2_diff": float(torch.linalg.vector_norm(delta).item()),
        "outputs_differ": not torch.allclose(out_a, out_b),
    }


def verify_checkpoint_reload_and_actions(
    checkpoint_path: Path,
    latent_path: Path,
    *,
    device: str = "auto",
    seed: int = 42,
    action_a: int = 3,
    action_b: int = 4,
) -> dict[str, Any]:
    """Reload checkpoint twice for deterministic eval verification + action-swap proof."""
    raw = load_latents(latent_path)
    assert set(raw.keys()) == set(REQUIRED_KEYS)
    ep = EpisodeLatents(latent_path)
    dataset = ContextWindowDataset([ep], context=4)
    sample = dataset[0]
    context = sample["context"].unsqueeze(0)  # [1, N, 4, 16, 16]
    target = sample["target"].unsqueeze(0)

    model_1, meta_1 = load_checkpoint(checkpoint_path, device=device)
    model_2, _ = load_checkpoint(checkpoint_path, device=device)
    model_dev = next(model_1.parameters()).device

    gen = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(target.shape, generator=gen, dtype=target.dtype).to(model_dev)
    timestep = torch.randint(
        0,
        DEFAULT_NUM_TIMESTEPS,
        (1,),
        generator=gen,
        dtype=torch.int64,
    ).to(model_dev)
    noisy_target = add_diffusion_noise(target.to(model_dev), noise, timestep)

    with torch.no_grad():
        eval_1 = model_1(
            context.to(model_dev),
            torch.tensor([action_a], dtype=torch.int64, device=model_dev),
            noisy_target=noisy_target,
            timestep=timestep,
        )
        eval_2 = model_2(
            context.to(model_dev),
            torch.tensor([action_a], dtype=torch.int64, device=model_dev),
            noisy_target=noisy_target,
            timestep=timestep,
        )

    reload_exact_match = torch.equal(eval_1, eval_2)
    if not reload_exact_match:
        raise RuntimeError("Reloaded checkpoints did not produce identical eval outputs")

    swap = verify_action_conditioning(
        model_1,
        context,
        noisy_target=noisy_target,
        timestep=timestep,
        action_a=action_a,
        action_b=action_b,
    )
    if not swap["outputs_differ"]:
        raise RuntimeError("Action swap produced identical outputs; conditioning is not wired")

    return {
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_bytes": checkpoint_path.stat().st_size,
        "step": meta_1["step"],
        "seed": meta_1["seed"],
        "episodes": meta_1.get("episodes", []),
        "data_list": meta_1.get("data_list", []),
        "config": meta_1["config"],
        "sampler": meta_1.get("sampler", DEFAULT_REFINEMENT_SAMPLER),
        "sigma_data": meta_1.get("sigma_data", DEFAULT_CONSISTENCY_SIGMA_DATA),
        "reload_exact_match": reload_exact_match,
        "eval_shape": tuple(eval_1.shape),
        "eval_mean": float(eval_1.mean().item()),
        **swap,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reload a saved DiT checkpoint and verify determinism + action conditioning."
    )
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
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--action-a", type=int, default=3)
    parser.add_argument("--action-b", type=int, default=4)
    args = parser.parse_args(argv)

    report = verify_checkpoint_reload_and_actions(
        args.checkpoint,
        args.latents,
        device=args.device,
        seed=args.seed,
        action_a=args.action_a,
        action_b=args.action_b,
    )
    print(f"Checkpoint: {report['checkpoint_path']} ({report['checkpoint_bytes']:,} bytes)")
    print(f"Metadata: step={report['step']}, seed={report['seed']}, episodes={len(report['episodes'])}")
    print(f"Config: {report['config']}")
    print(
        f"Reload check: exact_match={report['reload_exact_match']}, "
        f"eval_shape={report['eval_shape']}, eval_mean={report['eval_mean']:.6f}"
    )
    print(
        f"Action swap ({report['action_a']} vs {report['action_b']}): "
        f"out_a_mean={report['out_a_mean']:.6f}, out_b_mean={report['out_b_mean']:.6f}, "
        f"max_abs_diff={report['max_abs_diff']:.6f}, "
        f"mean_abs_diff={report['mean_abs_diff']:.6f}, "
        f"l2_diff={report['l2_diff']:.6f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
