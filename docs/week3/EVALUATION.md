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

## Day 16 - 2026-12-25 - Few-step sweep and DA3 depth benchmark on RTX 4060

### Host and package versions

- Host: WSL2 Ubuntu 22.04, conda environment `worldforge311`
- Python: `3.11.18`
- GPU: NVIDIA GeForce RTX 4060 Laptop GPU, `8188 MiB` reported by `nvidia-smi`
- CUDA: `torch.cuda.is_available() = True`, 1 device visible
- Packages: `torch 2.4.1+cu121`, `torchvision 0.19.1+cu121`, `transformers 4.57.6`
- Checkpoint: local gitignored `models/checkpoints/dit_hm3d.pt`, `step=5000`,
  `episodes=21`, `seed=42`, `88,881,074` bytes
- Split: recorded minival held-out subset (`val` in `hm3d_split.json`:
  `ep_1022`-`ep_1030`, 9 episodes, 540 frames); official HM3D `val` was not
  downloaded

### Dataset validation

```text
$ python -m dataset.validate --manifest dataset/raw/hm3d/manifest.json --root dataset/raw/hm3d
OK: 30 episode(s), 1800 frame(s), manifest dataset\raw\hm3d\manifest.json, root dataset\raw\hm3d
```

```text
$ python -m pytest dataset/tests -q
78 passed in 3.95s
```

Counts match the recorded split: 21 train episodes (`ep_1001`-`ep_1021`),
9 held-out episodes (`ep_1022`-`ep_1030`), 60 frames per episode.

### Few-step held-out sweep on RTX 4060

Same 5000-step checkpoint, seed 42, split `val`, batch size 16, and 9 refine
samples with the 25% right-region hole mask. Commands:

```bash
conda activate worldforge311
for steps in 8 4 3 2; do
  python -m models.dit.eval_hm3d \
    --checkpoint models/checkpoints/dit_hm3d.pt \
    --split val --batch-size 16 --eval-refine-samples 9 \
    --steps "$steps" --device cuda --seed 42
done
```

Verbatim output for steps 8, 4, 2 (Pavan's requested sweep) and 3 (extra
measurement):

```text
=== steps=8 ===
Checkpoint: models/checkpoints/dit_hm3d.pt (step=5000, train_episodes=21)
Held-out split=val: episodes=9, windows=504, device=cuda:0
Held-out diffusion MSE loss: mean=0.147739, std=0.241669 (2.06s)
Masked hole refinement (9 samples, hole_fraction=25.00%, steps=8): dit_refine_mean=105.64 ms
Full vs VAE-decoded target: PSNR=19.2619 dB | SSIM=0.695431
Hole vs VAE-decoded target: PSNR=13.8064 dB | SSIM=0.220720
Full vs raw HM3D frame:     PSNR=18.5917 dB | SSIM=0.584808
Hole vs raw HM3D frame:     PSNR=13.6508 dB | SSIM=0.213507
=== steps=4 ===
Checkpoint: models/checkpoints/dit_hm3d.pt (step=5000, train_episodes=21)
Held-out split=val: episodes=9, windows=504, device=cuda:0
Held-out diffusion MSE loss: mean=0.147739, std=0.241669 (1.44s)
Masked hole refinement (9 samples, hole_fraction=25.00%, steps=4): dit_refine_mean=55.60 ms
Full vs VAE-decoded target: PSNR=18.0371 dB | SSIM=0.615953
Hole vs VAE-decoded target: PSNR=12.9755 dB | SSIM=0.228667
Full vs raw HM3D frame:     PSNR=17.6665 dB | SSIM=0.551069
Hole vs raw HM3D frame:     PSNR=12.8355 dB | SSIM=0.219445
=== steps=2 ===
Checkpoint: models/checkpoints/dit_hm3d.pt (step=5000, train_episodes=21)
Held-out split=val: episodes=9, windows=504, device=cuda:0
Held-out diffusion MSE loss: mean=0.147739, std=0.241669 (1.39s)
Masked hole refinement (9 samples, hole_fraction=25.00%, steps=2): dit_refine_mean=30.58 ms
Full vs VAE-decoded target: PSNR=12.1606 dB | SSIM=0.235898
Hole vs VAE-decoded target: PSNR=7.2193 dB | SSIM=0.075992
Full vs raw HM3D frame:     PSNR=12.1042 dB | SSIM=0.229274
Hole vs raw HM3D frame:     PSNR=7.1746 dB | SSIM=0.073327
```

Extra steps=3 run:

```text
Checkpoint: models/checkpoints/dit_hm3d.pt (step=5000, train_episodes=21)
Held-out split=val: episodes=9, windows=504, device=cuda:0
Held-out diffusion MSE loss: mean=0.147739, std=0.241669 (2.64s)
Masked hole refinement (9 samples, hole_fraction=25.00%, steps=3): dit_refine_mean=51.18 ms
Full vs VAE-decoded target: PSNR=13.8975 dB | SSIM=0.374343
Hole vs VAE-decoded target: PSNR=8.7443 dB | SSIM=0.063270
Full vs raw HM3D frame:     PSNR=13.7945 dB | SSIM=0.358891
Hole vs raw HM3D frame:     PSNR=8.6873 dB | SSIM=0.063916
```

| Steps | `dit_refine_mean` | Full vs VAE PSNR / SSIM | Hole vs VAE PSNR / SSIM | Full vs raw PSNR / SSIM | Hole vs raw PSNR / SSIM |
|---:|---:|---|---|---|---|
| 8 | 105.64 ms | 19.2619 dB / 0.695431 | 13.8064 dB / 0.220720 | 18.5917 dB / 0.584808 | 13.6508 dB / 0.213507 |
| 4 | 55.60 ms | 18.0371 dB / 0.615953 | 12.9755 dB / 0.228667 | 17.6665 dB / 0.551069 | 12.8355 dB / 0.219445 |
| 3 | 51.18 ms | 13.8975 dB / 0.374343 | 8.7443 dB / 0.063270 | 13.7945 dB / 0.358891 | 8.6873 dB / 0.063916 |
| 2 | 30.58 ms | 12.1606 dB / 0.235898 | 7.2193 dB / 0.075992 | 12.1042 dB / 0.229274 | 7.1746 dB / 0.073327 |

Few-step gate outcome: **none of steps 2/3/4 passes.** Against the 8-step
baseline, steps=4 loses 1.2248 dB full-frame PSNR and 0.8309 dB hole PSNR
(and 0.079478 full-frame SSIM), steps=3 loses 5.3644 dB full-frame PSNR, and
steps=2 loses 7.1013 dB full-frame PSNR. The CLI reports mean refine time only;
median `refine_ms` and total `elapsed_ms` are not emitted by this evaluation
CLI. Keep 8 steps as the default; consistency-distillation scoping belongs to
Pavan/lead.

### Depth benchmark on RTX 4060

Source image: `backend/uploads/sample/source.png`, `2,127,667` bytes,
1280x960, SHA256
`cc134319777671a8efb9d9a4b4e1a402b815ee09f29d2f00d69fa78ac9f78be3`
(team-owned synthetic image; unchanged before and after).

Models requested: V2 Small baseline plus Vinesh's cleared Apache-2.0 DA3
candidates:

```bash
MODELS=(
  depth-anything/Depth-Anything-V2-Small-hf
  depth-anything/DA3-SMALL
  depth-anything/DA3-BASE
  depth-anything/DA3MONO-LARGE
  depth-anything/DA3METRIC-LARGE
)
python -m reconstruction.benchmark_depth \
  --scene-dir backend/uploads/sample \
  --device cuda --runs 3 --warmup 1 \
  --models "${MODELS[@]}"
```

First run confirmed CUDA and cold-loaded V2 Small (`load_ms=8667.0`); console
and JSON lines:

```text
Device set to use cuda:0
  "device": "cuda",
  "cuda_available": true,
  "torch_version": "2.4.1+cu121",
```

Second run JSON (clean `load_ms`; DA3 candidates fail because the optional
`depth-anything-3` package is not installed):

```json
{
  "scene_id": "sample",
  "source": "backend/uploads/sample/source.png",
  "device": "cuda",
  "cuda_available": true,
  "torch_version": "2.4.1+cu121",
  "warmup": 1,
  "runs": 3,
  "models": [
    {
      "model_id": "depth-anything/Depth-Anything-V2-Small-hf",
      "device": "cuda",
      "load_ms": 5696.4,
      "runs_ms": [
        99.5,
        116.4,
        133.6
      ],
      "median_ms": 116.4,
      "mean_ms": 116.5,
      "peak_allocated_mb": 244.0,
      "peak_reserved_mb": 366.0,
      "depth_shape": [
        960,
        1280
      ],
      "raw_min": 0.28822964429855347,
      "raw_max": 5.485027313232422,
      "raw_mean": 1.7999149560928345,
      "preview": "backend/uploads/sample/bench/depth-anything-v2-small.png"
    },
    {
      "model_id": "depth-anything/DA3-SMALL",
      "device": "cuda",
      "error": "RuntimeError: depth-anything/DA3-SMALL requires the optional 'depth-anything-3' package (not in requirements; install only after approval): No module named 'depth_anything_3'"
    },
    {
      "model_id": "depth-anything/DA3-BASE",
      "device": "cuda",
      "error": "RuntimeError: depth-anything/DA3-BASE requires the optional 'depth-anything-3' package (not in requirements; install only after approval): No module named 'depth_anything_3'"
    },
    {
      "model_id": "depth-anything/DA3MONO-LARGE",
      "device": "cuda",
      "error": "RuntimeError: depth-anything/DA3MONO-LARGE requires the optional 'depth-anything-3' package (not in requirements; install only after approval): No module named 'depth_anything_3'"
    },
    {
      "model_id": "depth-anything/DA3METRIC-LARGE",
      "device": "cuda",
      "error": "RuntimeError: depth-anything/DA3METRIC-LARGE requires the optional 'depth-anything-3' package (not in requirements; install only after approval): No module named 'depth_anything_3'"
    }
  ]
}
```

At that point DA3 GPU timings and VRAM were **not measured**: `depth-anything-3`
was absent from `worldforge311` (`pip show depth-anything-3` reports package
not found), and its PyPI release 0.1.1 pulls a large dependency set (including
`open3d`, `pycolmap`, `xformers`, `evo`, and `moviepy`) that is not in
`requirements/reconstruction.txt`. V2 Small baseline measured `load_ms=5696.4`,
`median_ms=116.4`, peak allocated `244.0 MB`, peak reserved `366.0 MB`, raw
range `0.2882`-`5.4850`. After user approval, the optional package was
installed and the benchmark was rerun on a second team-owned image below.

### Second image with DA3 package installed (2026-12-25)

User approved installing the optional package in `worldforge311`. The install
commands used were:

```bash
python -m pip install --no-input depth-anything-3==0.1.1
python -m pip install --no-input addict
```

`addict==2.4.0` was needed because `depth_anything_3.api` imports it without
declaring it. Post-install facts: Python `3.11.18`, `numpy 1.26.4`,
`torch 2.4.1+cu121`, `torchvision 0.19.1+cu121`, `transformers 4.57.6`,
`torch.cuda.is_available() = True`, `depth-anything-3 0.1.1`, `DepthAnything3`
imported successfully. `uv 0.14.0` was installed afterward for future package
installs. `requirements/reconstruction.txt` was not changed; the package stays
an optional evaluation dependency pending Vinesh's Day 17 GO/NO-GO.

Second team-owned synthetic image: `backend/uploads/sample_alt/source.png`,
`1,038,887` bytes, 1280x960 PNG, SHA256
`8d6c0240f4ce67b24938a0bda21d81f68d5d6d7602d722ebc3a78e27a212cb99`
(a distinct synthetic study/room image, gitignored; not a personal photo).
Pre-run `backend/uploads/sample_alt/` contained only `source.png`; there were
no `depth.npy`, `depth.png`, or `normals.png` files.

```bash
MODELS=(
  depth-anything/Depth-Anything-V2-Small-hf
  depth-anything/DA3-SMALL
  depth-anything/DA3-BASE
  depth-anything/DA3MONO-LARGE
  depth-anything/DA3METRIC-LARGE
)
python -m reconstruction.benchmark_depth \
  --scene-dir backend/uploads/sample_alt \
  --device cuda --runs 3 --warmup 1 \
  --models "${MODELS[@]}"
```

First run confirmed CUDA and cold-loaded all models; `load_ms` in the first run
includes cold weight download/cache (V2 Small `6142.8`, DA3-SMALL `204240.8`,
DA3-BASE `584728.0`, DA3MONO-LARGE `114048.6`, DA3METRIC-LARGE `165247.6`):

```text
Device set to use cuda:0
  "device": "cuda",
  "cuda_available": true,
  "torch_version": "2.4.1+cu121",
```

Second run JSON (clean `load_ms`):

```json
{
  "scene_id": "sample_alt",
  "source": "backend/uploads/sample_alt/source.png",
  "device": "cuda",
  "cuda_available": true,
  "torch_version": "2.4.1+cu121",
  "warmup": 1,
  "runs": 3,
  "models": [
    {
      "model_id": "depth-anything/Depth-Anything-V2-Small-hf",
      "device": "cuda",
      "load_ms": 8602.0,
      "runs_ms": [
        104.9,
        147.0,
        121.8
      ],
      "median_ms": 121.8,
      "mean_ms": 124.56,
      "peak_allocated_mb": 244.0,
      "peak_reserved_mb": 366.0,
      "depth_shape": [
        960,
        1280
      ],
      "raw_min": -0.2327917516231537,
      "raw_max": 5.975505352020264,
      "raw_mean": 1.5197080373764038,
      "preview": "backend/uploads/sample_alt/bench/depth-anything-v2-small.png"
    },
    {
      "model_id": "depth-anything/DA3-SMALL",
      "device": "cuda",
      "load_ms": 5641.4,
      "runs_ms": [
        590.3,
        264.8,
        117.6
      ],
      "median_ms": 264.8,
      "mean_ms": 324.22,
      "peak_allocated_mb": 302.1,
      "peak_reserved_mb": 368.0,
      "depth_shape": [
        378,
        504
      ],
      "raw_min": 0.6337374448776245,
      "raw_max": 1.1118345260620117,
      "raw_mean": 0.9425994753837585,
      "preview": "backend/uploads/sample_alt/bench/da3-small.png"
    },
    {
      "model_id": "depth-anything/DA3-BASE",
      "device": "cuda",
      "load_ms": 4066.7,
      "runs_ms": [
        158.9,
        192.7,
        165.8
      ],
      "median_ms": 165.8,
      "mean_ms": 172.48,
      "peak_allocated_mb": 924.5,
      "peak_reserved_mb": 1120.0,
      "depth_shape": [
        378,
        504
      ],
      "raw_min": 0.4568444788455963,
      "raw_max": 1.2560741901397705,
      "raw_mean": 0.9660856127738953,
      "preview": "backend/uploads/sample_alt/bench/da3-base.png"
    },
    {
      "model_id": "depth-anything/DA3MONO-LARGE",
      "device": "cuda",
      "load_ms": 6751.2,
      "runs_ms": [
        133.2,
        153.2,
        128.9
      ],
      "median_ms": 133.2,
      "mean_ms": 138.44,
      "peak_allocated_mb": 2082.6,
      "peak_reserved_mb": 2286.0,
      "depth_shape": [
        378,
        504
      ],
      "raw_min": 0.4639917016029358,
      "raw_max": 1.5825499296188354,
      "raw_mean": 1.2586355209350586,
      "preview": "backend/uploads/sample_alt/bench/da3mono-large.png"
    },
    {
      "model_id": "depth-anything/DA3METRIC-LARGE",
      "device": "cuda",
      "load_ms": 5999.4,
      "runs_ms": [
        139.0,
        122.6,
        119.2
      ],
      "median_ms": 122.6,
      "mean_ms": 126.97,
      "peak_allocated_mb": 2082.6,
      "peak_reserved_mb": 2286.0,
      "depth_shape": [
        378,
        504
      ],
      "raw_min": 1.6110188961029053,
      "raw_max": 2.667841911315918,
      "raw_mean": 2.399454355239868,
      "preview": "backend/uploads/sample_alt/bench/da3metric-large.png"
    }
  ]
}
```

| Model | `load_ms` (2nd run) | `median_ms` | `mean_ms` | Peak alloc / reserved (MB) | `depth_shape` | Raw range |
|---|---:|---:|---:|---|---|---|
| `depth-anything/Depth-Anything-V2-Small-hf` | 8602.0 | 121.8 | 124.56 | 244.0 / 366.0 | 960x1280 | -0.2328 to 5.9755 |
| `depth-anything/DA3-SMALL` | 5641.4 | 264.8 | 324.22 | 302.1 / 368.0 | 378x504 | 0.6337 to 1.1118 |
| `depth-anything/DA3-BASE` | 4066.7 | 165.8 | 172.48 | 924.5 / 1120.0 | 378x504 | 0.4568 to 1.2561 |
| `depth-anything/DA3MONO-LARGE` | 6751.2 | 133.2 | 138.44 | 2082.6 / 2286.0 | 378x504 | 0.4640 to 1.5825 |
| `depth-anything/DA3METRIC-LARGE` | 5999.4 | 122.6 | 126.97 | 2082.6 / 2286.0 | 378x504 | 1.6110 to 2.6678 |

All four DA3 candidates completed on the 4060 without OOM or error. Their
output shape is `378x504` (default DA3 processing resolution) rather than the
source `960x1280` produced by V2 Small; output compatibility with `depth.npy`,
normals, and scene ingest is a Day 17 decision, not claimed here.

### Artifact and git checks

```text
$ sha256sum backend/uploads/sample/source.png
cc134319777671a8efb9d9a4b4e1a402b815ee09f29d2f00d69fa78ac9f78be3  backend/uploads/sample/source.png

$ sha256sum backend/uploads/sample/depth.npy backend/uploads/sample/depth.png backend/uploads/sample/normals.png
(no output; files absent before and after the benchmark)

$ git check-ignore -v backend/uploads/sample/source.png
.gitignore:31:backend/uploads/	backend/uploads/sample/source.png

$ sha256sum backend/uploads/sample_alt/source.png
8d6c0240f4ce67b24938a0bda21d81f68d5d6d7602d722ebc3a78e27a212cb99  backend/uploads/sample_alt/source.png

$ sha256sum backend/uploads/sample_alt/depth.npy backend/uploads/sample_alt/depth.png backend/uploads/sample_alt/normals.png
(no output; files absent before and after the benchmark)

$ git ls-files dataset/raw/hm3d backend/uploads
(empty)

$ git status --short
 M docs/week3/EVALUATION.md
```

Preview PNGs remain under `backend/uploads/sample/bench/`; the existing
`depth-anything-v2-small.png` was refreshed by the benchmark, while
`depth-anything-v2-base.png`, `depth-anything-v2-large.png`, and
`depth-anything-v2-metric-indoor-large.png` remain from Week 2. No
`depth.npy`, `depth.png`, or `normals.png` existed in `backend/uploads/sample/`
before or after the run. For the second image, `backend/uploads/sample_alt/`
contains `source.png` and `bench/` previews (`depth-anything-v2-small.png`,
`da3-small.png`, `da3-base.png`, `da3mono-large.png`, `da3metric-large.png`);
no `depth.npy`, `depth.png`, or `normals.png` were created.

### Not measured

- DA3 timings/VRAM on the original `backend/uploads/sample/source.png`: the
  pre-install run above failed for all four DA3 ids; the post-install DA3
  benchmark was run on `backend/uploads/sample_alt/source.png`.
- Shape compatibility, normals, and scene-ingest behavior for the DA3
  `378x504` output: not evaluated by this benchmark; Vinesh's Day 17 decision.
- Official HM3D `val`: not downloaded; held-out evidence uses the recorded
  minival subset (`ep_1022`-`ep_1030`).
- Median `refine_ms` and total evaluation `elapsed_ms`: not emitted by the
  current `models.dit.eval_hm3d` CLI.
