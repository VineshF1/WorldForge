"""Unit tests for models.dit.train_consistency."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from models.dit.checkpoint import load_checkpoint, verify_checkpoint_reload_and_actions
from models.dit.refine import refine_latents
from models.dit.train import train_dit
from models.dit.train_consistency import (
    DEFAULT_N_TIMESTEPS,
    consistency_timestep_schedule,
    distill_consistency,
    main,
)
from models.vae.latent_io import save_latents


def _write_synthetic_latent(path: Path, num_frames: int = 8, seed: int = 7) -> Path:
    rng = np.random.default_rng(seed)
    save_latents(
        path,
        rng.standard_normal((num_frames, 4, 16, 16), dtype=np.float32),
        np.arange(num_frames, dtype=np.int64) % 8,
        np.arange(num_frames, dtype=np.int64),
        0.18215,
        "stabilityai/sd-vae-ft-mse",
        path.stem,
    )
    return path


def _tiny_teacher(tmp_path: Path, latents: list[Path]) -> Path:
    summary = train_dit(
        latents,
        steps=2,
        batch_size=2,
        seed=42,
        device="cpu",
        hidden_dim=32,
        depth=1,
        num_heads=4,
        out_dir=tmp_path / "teacher",
        checkpoint_name="teacher.pt",
        log_every=10,
    )
    return Path(str(summary["checkpoint_path"]))


def test_consistency_timestep_schedule() -> None:
    assert consistency_timestep_schedule(4) == [999, 749, 500, 250, 0]
    assert consistency_timestep_schedule(3) == [999, 666, 333, 0]
    assert consistency_timestep_schedule(2) == [999, 500, 0]
    assert consistency_timestep_schedule(1) == [999, 0]
    with pytest.raises(TypeError):
        consistency_timestep_schedule(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        consistency_timestep_schedule(0)


def test_consistency_schedule_convention_matches_four_step_inference() -> None:
    """n_timesteps=N has N transitions / N+1 points; 4-step inference uses 4 points."""
    inference_4step = torch.linspace(999, 0, steps=4, dtype=torch.int64).tolist()
    assert inference_4step == [999, 666, 333, 0]
    assert consistency_timestep_schedule(3) == inference_4step
    assert DEFAULT_N_TIMESTEPS == 3
    assert len(consistency_timestep_schedule(DEFAULT_N_TIMESTEPS)) == 4
    # n_timesteps=4 is a different 5-point / 4-transition training grid.
    assert len(consistency_timestep_schedule(4)) == 5
    assert consistency_timestep_schedule(4) != inference_4step


def test_distill_consistency_saves_production_checkpoint_and_reloads(
    tmp_path: Path,
) -> None:
    latents = [
        _write_synthetic_latent(tmp_path / "ep_1001.npz", seed=1),
        _write_synthetic_latent(tmp_path / "ep_1002.npz", seed=2),
    ]
    teacher_path = _tiny_teacher(tmp_path, latents)

    summary_a = distill_consistency(
        teacher_path,
        latents,
        steps=2,
        batch_size=2,
        lr=1e-3,
        seed=7,
        n_timesteps=4,
        ema_decay=0.9,
        sigma_data=0.55,
        device="cpu",
        out_dir=tmp_path / "cd_a",
        checkpoint_name="student.pt",
        log_every=10,
    )
    ckpt_a = Path(str(summary_a["checkpoint_path"]))
    payload_a = torch.load(ckpt_a, map_location="cpu", weights_only=False)
    assert payload_a["step"] == 2
    assert payload_a["seed"] == 7
    assert payload_a["sampler"] == "consistency"
    assert payload_a["sigma_data"] == pytest.approx(0.55)
    assert payload_a["schedule"] == [999, 749, 500, 250, 0]
    assert payload_a["ema_state_dict"].keys() == payload_a["model_state_dict"].keys()
    assert payload_a["episodes"] == ["ep_1001", "ep_1002"]
    assert summary_a["sampler"] == "consistency"
    assert summary_a["sigma_data"] == pytest.approx(0.55)
    assert summary_a["windows"] == 8
    assert len(summary_a["losses"]) == 2
    assert all(torch.isfinite(torch.tensor(v)) for v in summary_a["losses"])

    model, meta = load_checkpoint(ckpt_a, device="cpu")
    assert meta["sampler"] == "consistency"
    assert meta["sigma_data"] == pytest.approx(0.55)
    assert model.refinement_sampler == "consistency"
    assert model.consistency_sigma_data == pytest.approx(0.55)

    report = verify_checkpoint_reload_and_actions(ckpt_a, latents[0], device="cpu")
    assert report["reload_exact_match"] is True
    assert report["outputs_differ"] is True
    assert report["sampler"] == "consistency"
    assert report["sigma_data"] == pytest.approx(0.55)

    ctx = torch.randn(4, 4, 16, 16)
    obs = torch.randn(4, 16, 16)
    hole = torch.zeros((16, 16), dtype=torch.bool)
    hole[:, 12:] = True
    refined = refine_latents(
        model, ctx, 3, hole, observed_latent=obs, num_inference_steps=2, seed=5
    )
    assert refined["renderer_metadata"]["sampler"] == "consistency"
    assert refined["renderer_metadata"]["sigma_data"] == pytest.approx(0.55)
    assert torch.equal(refined["refined_latent"][:, ~hole], obs[:, ~hole])

    # Same seed and arguments reproduce the saved student weights exactly.
    summary_b = distill_consistency(
        teacher_path,
        latents,
        steps=2,
        batch_size=2,
        lr=1e-3,
        seed=7,
        n_timesteps=4,
        ema_decay=0.9,
        sigma_data=0.55,
        device="cpu",
        out_dir=tmp_path / "cd_b",
        checkpoint_name="student.pt",
        log_every=10,
    )
    payload_b = torch.load(
        Path(str(summary_b["checkpoint_path"])), map_location="cpu", weights_only=False
    )
    assert payload_b["losses"] == pytest.approx(payload_a["losses"])
    for key, value in payload_a["model_state_dict"].items():
        assert torch.equal(value, payload_b["model_state_dict"][key])


def test_distill_consistency_validates_arguments(tmp_path: Path) -> None:
    latent = _write_synthetic_latent(tmp_path / "ep_1001.npz")
    base = {
        "steps": 1,
        "batch_size": 2,
        "lr": 1e-3,
        "n_timesteps": 2,
        "ema_decay": 0.9,
        "sigma_data": 0.7,
        "device": "cpu",
        "out_dir": tmp_path / "out",
    }
    with pytest.raises(ValueError, match="steps"):
        distill_consistency(tmp_path / "missing.pt", [latent], **{**base, "steps": 0})
    with pytest.raises(ValueError, match="batch_size"):
        distill_consistency(
            tmp_path / "missing.pt", [latent], **{**base, "batch_size": 0}
        )
    with pytest.raises(ValueError, match="lr"):
        distill_consistency(tmp_path / "missing.pt", [latent], **{**base, "lr": 0.0})
    with pytest.raises(ValueError, match="ema_decay"):
        distill_consistency(
            tmp_path / "missing.pt", [latent], **{**base, "ema_decay": 1.5}
        )
    with pytest.raises(ValueError, match="sigma_data"):
        distill_consistency(
            tmp_path / "missing.pt", [latent], **{**base, "sigma_data": 0.0}
        )
    with pytest.raises(ValueError, match="n_timesteps"):
        distill_consistency(
            tmp_path / "missing.pt", [latent], **{**base, "n_timesteps": 0}
        )
    with pytest.raises(ValueError, match="At least one"):
        distill_consistency(tmp_path / "missing.pt", [], **base)
    with pytest.raises(FileNotFoundError, match="Latent file"):
        distill_consistency(
            tmp_path / "missing.pt", [tmp_path / "nope.npz"], **base
        )


def test_distill_consistency_cli_reads_split_and_saves_checkpoint(
    tmp_path: Path,
) -> None:
    latents_dir = tmp_path / "latents"
    latents_dir.mkdir()
    latent = _write_synthetic_latent(latents_dir / "ep_1001.npz", seed=3)
    teacher_path = _tiny_teacher(tmp_path, [latent])
    split_path = tmp_path / "split.json"
    split_path.write_text(
        json.dumps({"splits": {"train": {"episode_ids": ["ep_1001"]}}}),
        encoding="utf-8",
    )
    out_dir = tmp_path / "cli_out"

    rc = main(
        [
            "--teacher-checkpoint",
            str(teacher_path),
            "--split-path",
            str(split_path),
            "--latents-dir",
            str(latents_dir),
            "--split",
            "train",
            "--steps",
            "1",
            "--batch-size",
            "2",
            "--lr",
            "0.001",
            "--seed",
            "3",
            "--n-timesteps",
            "2",
            "--ema-decay",
            "0.9",
            "--sigma-data",
            "0.7",
            "--log-every",
            "1",
            "--out-dir",
            str(out_dir),
            "--checkpoint-name",
            "cli_cd.pt",
            "--device",
            "cpu",
        ]
    )

    assert rc == 0
    ckpt_path = out_dir / "cli_cd.pt"
    assert ckpt_path.is_file()
    model, meta = load_checkpoint(ckpt_path, device="cpu")
    assert model.refinement_sampler == "consistency"
    assert meta["sampler"] == "consistency"
    assert meta["sigma_data"] == pytest.approx(0.7)
    assert meta["schedule"] == [999, 500, 0]
    assert meta["step"] == 1
    assert meta["seed"] == 3
