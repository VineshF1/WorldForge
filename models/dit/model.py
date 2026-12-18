"""Compact action-conditioned Diffusion Transformer (DiT) for Week 2 next-latent prediction.

Parameterisation:
    Epsilon (noise) prediction (`prediction_type = "epsilon"`). Given a context window
    of `N` previous SD VAE latents `[B, N, 4, H/8, W/8]` (or unbatched `[N, 4, H/8, W/8]`),
    canonical action index `0..7`, noisy target latent `x_t` `[B, 4, H/8, W/8]`, and
    diffusion timestep `t`, the network predicts noise `eps_hat` with shape
    `[B, 4, H/8, W/8]` (or `[4, H/8, W/8]` for unbatched input).

Frozen Week 1 contract preserved:
    4 latent channels, spatial factor 8 (`128x128` -> `4x16x16`), temporal factor 1,
    and canonical action indices `0..7` (`contracts.md` sections 1 & 5).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

NUM_CANONICAL_ACTIONS = 8
SD_VAE_LATENT_CHANNELS = 4


@dataclass(frozen=True)
class DiTConfig:
    """Configuration for :class:`ActionConditionedDiT`."""

    in_channels: int = SD_VAE_LATENT_CHANNELS
    latent_size: int = 16
    patch_size: int = 2
    context_frames: int = 4
    max_context_frames: int = 16
    num_actions: int = NUM_CANONICAL_ACTIONS
    hidden_dim: int = 256
    depth: int = 6
    num_heads: int = 8
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    prediction_type: str = "epsilon"

    def __post_init__(self) -> None:
        if self.in_channels != SD_VAE_LATENT_CHANNELS:
            raise ValueError(
                f"in_channels must match frozen SD VAE schema ({SD_VAE_LATENT_CHANNELS}), "
                f"got {self.in_channels}"
            )
        if self.latent_size <= 0 or self.patch_size <= 0:
            raise ValueError("latent_size and patch_size must be positive")
        if self.latent_size % self.patch_size != 0:
            raise ValueError(
                f"latent_size ({self.latent_size}) must be divisible by patch_size ({self.patch_size})"
            )
        if self.context_frames < 1 or self.max_context_frames < self.context_frames:
            raise ValueError("context_frames must be >= 1 and <= max_context_frames")
        if self.num_actions != NUM_CANONICAL_ACTIONS:
            raise ValueError(
                f"num_actions must be {NUM_CANONICAL_ACTIONS} per contracts.md, got {self.num_actions}"
            )
        if self.hidden_dim <= 0 or self.depth <= 0 or self.num_heads <= 0:
            raise ValueError("hidden_dim, depth, and num_heads must be positive")
        if self.hidden_dim % self.num_heads != 0:
            raise ValueError(
                f"hidden_dim ({self.hidden_dim}) must be divisible by num_heads ({self.num_heads})"
            )
        if self.prediction_type not in ("epsilon", "v_prediction", "sample"):
            raise ValueError(f"Unsupported prediction_type: {self.prediction_type!r}")


def _sinusoidal_timestep_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0)
        * torch.arange(half, device=timesteps.device, dtype=torch.float32)
        / max(half, 1)
    )
    args = timesteps.float().unsqueeze(-1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


class _AdaLNDiTBlock(nn.Module):
    """Transformer block with AdaLN modulation from timestep + action conditioning."""

    def __init__(self, hidden_dim: int, num_heads: int, mlp_ratio: float, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        mlp_hidden = int(hidden_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, hidden_dim),
            nn.Dropout(dropout),
        )
        self.ada_ln = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 6 * hidden_dim),
        )

    def forward(self, tokens: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.ada_ln(cond).chunk(
            6, dim=-1
        )
        h = self.norm1(tokens) * (1.0 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        tokens = tokens + gate_msa.unsqueeze(1) * attn_out

        h2 = self.norm2(tokens) * (1.0 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
        tokens = tokens + gate_mlp.unsqueeze(1) * self.mlp(h2)
        return tokens


class ActionConditionedDiT(nn.Module):
    """Compact spatio-temporal DiT predicting next-frame diffusion noise/latent."""

    def __init__(self, config: DiTConfig | None = None) -> None:
        super().__init__()
        self.config = config or DiTConfig()
        cfg = self.config

        self.grid_size = cfg.latent_size // cfg.patch_size
        self.num_patches = self.grid_size * self.grid_size

        self.patch_embed = nn.Conv2d(
            cfg.in_channels,
            cfg.hidden_dim,
            kernel_size=cfg.patch_size,
            stride=cfg.patch_size,
        )
        self.spatial_pos_embed = nn.Parameter(
            torch.randn(1, 1, self.num_patches, cfg.hidden_dim) * 0.02
        )
        self.frame_pos_embed = nn.Parameter(
            torch.randn(1, cfg.max_context_frames + 1, 1, cfg.hidden_dim) * 0.02
        )

        self.action_embed = nn.Embedding(cfg.num_actions, cfg.hidden_dim)
        self.timestep_mlp = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.SiLU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
        )
        self.blocks = nn.ModuleList(
            [
                _AdaLNDiTBlock(
                    hidden_dim=cfg.hidden_dim,
                    num_heads=cfg.num_heads,
                    mlp_ratio=cfg.mlp_ratio,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.depth)
            ]
        )
        self.final_norm = nn.LayerNorm(cfg.hidden_dim, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cfg.hidden_dim, 2 * cfg.hidden_dim),
        )
        self.final_proj = nn.Linear(
            cfg.hidden_dim,
            cfg.patch_size * cfg.patch_size * cfg.in_channels,
        )

    def _validate_inputs(
        self,
        context: torch.Tensor,
        action: torch.Tensor | int,
        noisy_target: torch.Tensor | None,
        timestep: torch.Tensor | float | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
        if not isinstance(context, torch.Tensor):
            raise TypeError(f"context must be a torch.Tensor, got {type(context).__name__}")
        if context.ndim not in (4, 5):
            raise ValueError(
                f"context must be [N, C, H, W] or [B, N, C, H, W], got shape {tuple(context.shape)}"
            )

        unbatched = context.ndim == 4
        ctx = context.unsqueeze(0) if unbatched else context
        bsz, num_ctx, channels, height, width = ctx.shape

        if num_ctx < 1 or num_ctx > self.config.max_context_frames:
            raise ValueError(
                f"context length N must be in 1..{self.config.max_context_frames}, got {num_ctx}"
            )
        if channels != self.config.in_channels:
            raise ValueError(
                f"context channels must be {self.config.in_channels}, got {channels}"
            )
        if height != self.config.latent_size or width != self.config.latent_size:
            raise ValueError(
                f"context spatial size must be {(self.config.latent_size, self.config.latent_size)}, "
                f"got {(height, width)}"
            )
        if not torch.isfinite(ctx).all():
            raise ValueError("context must not contain NaN or Inf values")

        if isinstance(action, bool):
            raise TypeError("action must be an integer index in 0..7, got bool")
        if isinstance(action, int):
            action_tensor = torch.full((bsz,), action, dtype=torch.int64, device=ctx.device)
        elif isinstance(action, torch.Tensor):
            if action.dtype == torch.bool or action.is_floating_point() or action.is_complex():
                raise TypeError(f"action tensor must have integer dtype, got {action.dtype}")
            action_tensor = action.to(device=ctx.device, dtype=torch.int64)
            if action_tensor.ndim == 0 and unbatched:
                action_tensor = action_tensor.unsqueeze(0)
            elif action_tensor.shape != (bsz,):
                raise ValueError(
                    f"action must have shape ({bsz},), got {tuple(action_tensor.shape)}"
                )
        else:
            raise TypeError(f"action must be int or torch.Tensor, got {type(action).__name__}")

        if torch.any((action_tensor < 0) | (action_tensor >= self.config.num_actions)):
            raise ValueError(
                f"action indices must be in 0..{self.config.num_actions - 1}, "
                f"got {action_tensor.tolist()}"
            )

        if noisy_target is None:
            target_tensor = torch.zeros(
                (bsz, channels, height, width),
                dtype=ctx.dtype,
                device=ctx.device,
            )
        else:
            if not isinstance(noisy_target, torch.Tensor):
                raise TypeError(
                    f"noisy_target must be a torch.Tensor, got {type(noisy_target).__name__}"
                )
            target_tensor = (
                noisy_target.unsqueeze(0)
                if unbatched and noisy_target.ndim == 3
                else noisy_target
            )
            expected_shape = (bsz, channels, height, width)
            if target_tensor.shape != expected_shape:
                raise ValueError(
                    f"noisy_target must have shape {expected_shape}, got {tuple(target_tensor.shape)}"
                )
            if not torch.isfinite(target_tensor).all():
                raise ValueError("noisy_target must not contain NaN or Inf values")
            target_tensor = target_tensor.to(device=ctx.device, dtype=ctx.dtype)

        if timestep is None:
            t_tensor = torch.zeros((bsz,), dtype=torch.float32, device=ctx.device)
        elif isinstance(timestep, bool):
            raise TypeError("timestep must not be bool")
        elif isinstance(timestep, (int, float)):
            t_tensor = torch.full((bsz,), float(timestep), dtype=torch.float32, device=ctx.device)
        elif isinstance(timestep, torch.Tensor):
            t_tensor = timestep.to(device=ctx.device, dtype=torch.float32)
            if t_tensor.ndim == 0:
                t_tensor = t_tensor.expand(bsz)
            elif t_tensor.shape != (bsz,):
                raise ValueError(f"timestep must have shape ({bsz},), got {tuple(t_tensor.shape)}")
        else:
            raise TypeError(
                f"timestep must be numeric or torch.Tensor, got {type(timestep).__name__}"
            )

        return ctx, action_tensor, target_tensor, t_tensor, unbatched

    def _unpatchify(self, tokens: torch.Tensor) -> torch.Tensor:
        bsz = tokens.shape[0]
        p = self.config.patch_size
        c = self.config.in_channels
        g = self.grid_size
        x = tokens.reshape(bsz, g, g, c, p, p)
        x = x.permute(0, 3, 1, 4, 2, 5)
        return x.reshape(bsz, c, g * p, g * p)

    def forward(
        self,
        context: torch.Tensor,
        action: torch.Tensor | int,
        noisy_target: torch.Tensor | None = None,
        timestep: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        """Predict next-frame noise/latent `[B, 4, h, w]` (or `[4, h, w]` if unbatched)."""
        ctx, action_idx, target_in, t_vec, unbatched = self._validate_inputs(
            context, action, noisy_target, timestep
        )
        bsz, num_ctx, channels, height, width = ctx.shape

        # Combine context frames + noisy target frame -> [B, N+1, C, h, w]
        seq_frames = torch.cat([ctx, target_in.unsqueeze(1)], dim=1)
        total_frames = num_ctx + 1
        flat = seq_frames.reshape(bsz * total_frames, channels, height, width)

        # Patchify -> [B, N+1, num_patches, hidden_dim]
        patches = self.patch_embed(flat).flatten(2).transpose(1, 2)
        patches = patches.reshape(bsz, total_frames, self.num_patches, self.config.hidden_dim)

        # Conditioning vector combines timestep embedding and canonical action embedding.
        t_emb = self.timestep_mlp(_sinusoidal_timestep_embedding(t_vec, self.config.hidden_dim))
        a_emb = self.action_embed(action_idx)
        cond = t_emb + a_emb

        # Add spatial + temporal positional embeddings and inject action embedding onto target frame.
        tokens = patches + self.spatial_pos_embed + self.frame_pos_embed[:, :total_frames, :, :]
        tokens[:, -1, :, :] = tokens[:, -1, :, :] + a_emb.unsqueeze(1)
        tokens = tokens.reshape(bsz, total_frames * self.num_patches, self.config.hidden_dim)

        for block in self.blocks:
            tokens = block(tokens, cond)

        target_tokens = tokens[:, -self.num_patches :, :]
        shift, scale = self.final_ada(cond).chunk(2, dim=-1)
        target_tokens = (
            self.final_norm(target_tokens) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        )
        pred = self._unpatchify(self.final_proj(target_tokens))

        return pred.squeeze(0) if unbatched else pred
