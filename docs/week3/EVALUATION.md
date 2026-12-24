# Week 3 Evaluation Evidence

Committed evidence log for measured Week 3 GPU and data runs.

## Day 15 - 2026-12-24 - Held-out data, checkpoint, 8-step and rollout baseline

### Host and package versions

- Host: WSL2 Ubuntu 22.04, conda environment `worldforge311`
- Python: `3.11.18`
- GPU: NVIDIA GeForce RTX 4060 Laptop GPU, `8187.5 MiB`
- CUDA: `torch.cuda.is_available() = True`, 1 device visible
- Packages: `torch 2.4.1+cu121`, `torchvision 0.19.1+cu121`, `transformers 4.57.6`

### Held-out data inventory

`val` refers to the recorded minival held-out subset (`ep_1022`-`ep_1030`) from
`dataset/metadata/hm3d_split.json`. Official HM3D `val` was not downloaded.

| Split | Scenes | Episodes | Latent files | Raw frames | Frames/episode |
|---|---:|---|---:|---:|---:|
| train | 7 | 21 (`ep_1001`-`ep_1021`) | 21/21 | 1260 | 60 |
| val | 3 | 9 (`ep_1022`-`ep_1030`) | 9/9 | 540 | 60 |
| **Total** | **10** | **30** | **30/30** | **1800** | **60** |

Latents are local/gitignored under `dataset/processed/latents/`; raw frames are
local/gitignored under `dataset/raw/hm3d/`. No HM3D data is committed.

### Checkpoint identity

- Local gitignored path: `models/checkpoints/dit_hm3d.pt`
- Size: `88,881,074` bytes (`84.76 MB`)
- `load_checkpoint` metadata: `step=5000`, `episodes=21`, `seed=42`,
  `final_loss=0.20632047951221466`
- Loaded model parameter device: `cuda:0`
- Config: `in_channels=4`, `latent_size=16`, `patch_size=2`,
  `context_frames=4`, `max_context_frames=16`, `num_actions=8`,
  `hidden_dim=256`, `depth=6`, `num_heads=8`, `mlp_ratio=4.0`,
  `dropout=0.0`, `prediction_type=epsilon`

Checkpoint metadata was read with:

```python
from pathlib import Path
from models.dit.checkpoint import load_checkpoint

p = Path("models/checkpoints/dit_hm3d.pt")
model, meta = load_checkpoint(p, device="cuda")
print("checkpoint_bytes", p.stat().st_size)
print("step", meta.get("step"))
print("episodes", len(meta.get("episodes", [])))
print("seed", meta.get("seed"))
print("final_loss", meta.get("final_loss"))
print("model_device", next(model.parameters()).device)
```

### 8-step held-out evaluation on RTX 4060

Run on `main` after PR #53 merged (`e6b20e5`), using the corrected evaluation
CLI. These values supersede the earlier pre-merge measurement.

Command:

```bash
conda activate worldforge311
python -m models.dit.eval_hm3d \
  --checkpoint models/checkpoints/dit_hm3d.pt \
  --split val --batch-size 16 --eval-refine-samples 9 \
  --steps 8 --device cuda --seed 42
```

Verbatim output:

```text
Checkpoint: models/checkpoints/dit_hm3d.pt (step=5000, train_episodes=21)
Held-out split=val: episodes=9, windows=504, device=cuda:0
Held-out diffusion MSE loss: mean=0.147739, std=0.241669 (2.04s)
Masked hole refinement (9 samples, hole_fraction=25.00%, steps=8): dit_refine_mean=92.12 ms
Full vs VAE-decoded target: PSNR=19.2619 dB | SSIM=0.695431
Hole vs VAE-decoded target: PSNR=13.8064 dB | SSIM=0.220720
Full vs raw HM3D frame:     PSNR=18.5917 dB | SSIM=0.584808
Hole vs raw HM3D frame:     PSNR=13.6508 dB | SSIM=0.213507
```

The MSE is sample-weighted across all 504 held-out windows and is invariant to
`batch_size`; raw-frame lookup uses `episode.frame_indices`. Full-frame and
hole (25% right region) PSNR/SSIM are reported separately.

### Rollout baseline on RTX 4060

Deterministic open-loop rollout on the same 5000-step checkpoint, seed 42, and
recorded minival held-out subset (9 episodes). Start index is `3` (the last
latent of the initial 4-frame context). Episodes have 60 frames, so a 30-step
horizon has 30 grounded steps and a 100-step horizon has 56 grounded steps
followed by 44 unsupervised steps using `repeat_last` action policy.

Command:

```bash
conda activate worldforge311
python -m models.dit.rollout_eval \
  --checkpoint models/checkpoints/dit_hm3d.pt \
  --rollout-horizons 30 100 \
  --split val --steps 8 --device cuda --seed 42
```

Verbatim output:

```text
Checkpoint: models/checkpoints/dit_hm3d.pt (step=5000, host=DESKTOP-OUTK604, device=cuda:0)
Split=val (9 eps), start_idx=3, steps=8, post_gt_policy=repeat_last, seed=42 (105.69s)
[H=30] grounded_steps=30 unsupervised=0 executed_steps=8 | latent_mse=1.845455±0.516533 | drift=1.860918±0.434118
      vs VAE: full=(10.92 dB, 0.0909) | 25%-region=(11.15 dB, 0.1062)
      vs RAW: full=(10.86 dB, 0.0874) | 25%-region=(11.11 dB, 0.1032)
[H=100] grounded_steps=56 unsupervised=44 executed_steps=8 | latent_mse=2.288544±0.409806 | drift=2.958550±0.696026
      vs VAE: full=(9.45 dB, 0.0574) | 25%-region=(9.65 dB, 0.0693)
      vs RAW: full=(9.40 dB, 0.0551) | 25%-region=(9.61 dB, 0.0672)
```

Values are aggregate episode mean ± population std as printed by the CLI.
Latent MSE and decoded PSNR/SSIM are grounded only where ground truth exists
(`pos < T`); drift is the step-to-step latent change across rollout steps.

### Not measured

- Official HM3D `val`: not downloaded; this evidence uses the recorded
  minival held-out subset (`ep_1022`-`ep_1030`).
- Per-episode rollout breakdown: the CLI computes it in memory but prints only
  the aggregate mean ± std; only the printed aggregate values are recorded
  here.

### Artifact and git checks

```text
$ git check-ignore -v models/checkpoints/dit_hm3d.pt
.gitignore:26:models/checkpoints/	models/checkpoints/dit_hm3d.pt

$ git ls-files dataset/processed/latents dataset/raw/hm3d
(empty)

$ git status --short
?? docs/week3/
```
