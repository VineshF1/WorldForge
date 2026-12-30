# Week 3 Evaluation Evidence

Committed evidence log for measured Week 3 GPU and data runs.

## Current status and Day 21 audit summary (2026-12-30)

This is the final data/evidence audit of the Day 15-20 record below. The branch
was synced to `origin/main`
`3bd4a2f1a0d17b8c9ba78ea07d02dae3c819a0b4fce8aa4223c86c6833e5c89e` for the
audit. The only commands re-run on 2026-12-30 were the dataset/test/ruff/
artifact checks and the Day 20 docs-only handoff git checks recorded under
"Day 21 - 2026-12-30" at the end of this file; no GPU measurement was re-taken
for the audit. Unless a section explicitly labels a
Windows CPU host, all measurements used the RTX 4060 WSL2 host recorded in that
day section (WSL2 Ubuntu 22.04, conda `worldforge311`, Python `3.11.18`,
`torch 2.4.1+cu121`, `torchvision 0.19.1+cu121`, `transformers 4.57.6`, NVIDIA
GeForce RTX 4060 Laptop GPU).

### Selected path and config pairing (authoritative)

| Item | Identity / status |
|---|---|
| **Selected student** | Local gitignored `models/checkpoints/dit_hm3d_cd.pt`; `59,237,952` bytes; SHA256 `bd32c7d6050ab25ebcf7afe3c8b5d07442633eff3340aae17a5c2883522e053c`; `step=2000`, `seed=42`, `sampler=consistency`, `sigma_data=0.7`, `n_timesteps=3`, schedule `[999, 666, 333, 0]` (matches the 4-step inference grid) |
| **Paired inference settings** | `WORLDFORGE_NUM_INFERENCE_STEPS=4`, `WORLDFORGE_HISTORY_NOISE_STD=0.0`, `WORLDFORGE_REFINEMENT_SAMPLER=auto` (resolves to `consistency`); `WORLDFORGE_DIT_CHECKPOINT=models/checkpoints/dit_hm3d_cd.pt` |
| **Teacher fallback** | Local gitignored `models/checkpoints/dit_hm3d.pt`; `88,881,074` bytes; SHA256 `554bd9e975ed1affcc6c569661e6659bfa645e971d48a139cbf965fd76bab9be`; `step=5000`, `seed=42`; 8-step DDIM |
| **Not selected** | 3-step consistency student (evaluated; values below); 1-2-step consistency and 4/3/2-step DDIM (quality gate failures); archived mismatched `n_timesteps=4` student `dit_hm3d_cd_n4.pt` (local/gitignored, SHA prefix `0b10461b...`) |
| **Mis-pairing guard** | `RefinementPairingError` rejects the student at `steps=8` (unmeasured) and the teacher at `steps=4` (rejected by quality gate); merged in PR #68 (`e549b33`) |
| **Checkpoint handoff** | Open; both checkpoints stay local/gitignored and are never committed. Reproduce path is the tracked training script plus the recorded metadata/SHA256. |

### Headline measured evidence

| Evidence | Selected 4-step student | 8-step DDIM teacher | Caveat |
|---|---:|---:|---|
| Held-out minival `val` (`ep_1022`-`ep_1030`, 9 episodes/504 windows, seed 42, 25% hole), full PSNR/SSIM | `21.8195 dB / 0.768787` | `19.2619 dB / 0.695431` | Re-confirmed identical on merged main Day 20; not official HM3D `val` |
| Held-out hole PSNR/SSIM | `16.3473 dB / 0.337820` | `13.8064 dB / 0.220720` | Same 25% hole protocol |
| Production-style held-out (real `HoleRefiner`, ~50% right-half hole, 9 samples), full PSNR/SSIM | `11.9645 dB / 0.458313` | `10.0963 dB / 0.448467` | Fidelity under production conditioning, not real-hole GT |
| Production-style hole PSNR/SSIM | `8.9542 dB / -0.058434` | `7.0860 dB / -0.079321` | Hole SSIM negative for all paths; student slightly better than teacher here but still negative |
| Rollout H=30 latent MSE / drift | `0.478557 ± 0.073141 / 0.086535 ± 0.020720` | `1.845455 ± 0.516533 / 1.860918 ± 0.434118` | 30 grounded steps |
| Rollout H=100 latent MSE / drift | `0.618420 ± 0.148316 / 0.156827 ± 0.066466` | `2.288544 ± 0.409806 / 2.958550 ± 0.696026` | 56 grounded + 44 unsupervised `repeat_last` steps; H=100 mixed caveat vs archived n4 (see Day 18) |
| Production-wired latency (warm, 12 rounds/config), median refine / elapsed / wall+sync | `36.85 / 101.68 / 114.76 ms` | `58.28 / 120.70 / 132.78 ms` | ~1.15-1.4x total median speedup across runs, refine loop ~1.6-1.8x, **not 2x** end-to-end |
| 3-step consistency (evaluated, not selected) | held-out `21.6876 / 0.758805` full, `16.2450 / 0.334647` hole; production-style `12.4054 / 0.412763` full, `9.3952 / -0.157345` hole | - | SSIM clearly worse than teacher on production-style; not shipped |
| `history_noise_std` | `0.0` kept | - | `0.05` gives only marginal latent-MSE change and slightly worse drift (exact table in Day 18) |

Depth: `depth-anything/DA3METRIC-LARGE` on CUDA RTX 4060 is the selected
production depth path (`depth_target_long_side=1280`), with V2 Small as the
configuration-only fallback; CPU fallback is out of scope. Day 16/17 evidence
and the Day 17 strict-script `KEEP_V2` nuance are recorded below.

### Audit corrections and caveats (2026-12-30)

- Recorded the browser evidence accurately: the Day 19 frontend acceptance
  (PR #69, merged `4855892`) used headless Chrome 159 with explicit `1280x720`,
  `1280x900`, and `1280x1080` viewports, zero console/page/request/HTTP errors,
  zero warnings, zero blockers, `0.0 px` layout shift, and label detail matching
  frame metadata, and manual visual QC was performed on all three screenshots
  (notice text legible, expanded detail wraps cleanly without clipping or
  overlap, no visual regression). The Day 18 capture was automated-only
  (headless Chrome 159), did not record a viewport, and had no manual visual QC;
  the Day 20 15-run matrix (5 approved images x 3 viewports) was also
  automated-only with no manual visual QC. No live headed interactive session
  was recorded.
- Replaced stale Day 17 wording with explicitly superseded historical context;
  no stale current 8-step selection, obsolete pytest count, or distillation
  blocker claim remains.
- Added missing provenance notes: teacher SHA256 cross-references, depth retest
  commands/artifacts and strict-script verdict label, history-noise commands and
  log names, and scratch selection-screen checkpoint provenance.
- No official HM3D `val` claim: all held-out evidence uses the recorded minival
  subset (`ep_1022`-`ep_1030`). No real-hole ground truth exists; production-style
  hole SSIM is negative for all paths.
- No forbidden artifacts are committed (`dataset/raw/hm3d`,
  `dataset/processed/latents`, `models/checkpoints`, `backend/uploads`,
  `weights`, `docs/team` are untracked/empty in `git ls-files`). Scratch
  evidence stays under gitignored `backend/uploads/` and `models/checkpoints/`.
- `docs/dataset/HM3D_STATS.md` was reviewed and already states that `val` is the
  held-out minival scene subset and official HM3D `val` was not downloaded; no
  factual edit was needed. `docs/week3/REPORT.md` was not present at audit.
  Overlapping claims in `docs/models/DIT.md`, `README.md`, and
  `frontend/README.md` were cross-checked and mismatches were reported to their
  owners rather than edited here.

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
- SHA256: `554bd9e975ed1affcc6c569661e6659bfa645e971d48a139cbf965fd76bab9be`
  (recorded on Day 17 and re-verified Day 20 on the same file)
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
  `episodes=21`, `seed=42`, `88,881,074` bytes, SHA256
  `554bd9e975ed1affcc6c569661e6659bfa645e971d48a139cbf965fd76bab9be`
  (re-verified Day 17/Day 20)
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
CLI. At Day 16 this left 8-step DDIM as the interim default; consistency
distillation later became the Day 18 selected path (4-step aligned-grid
student, summarized at the top of this file).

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
  Day 16 `models.dit.eval_hm3d` CLI; median/elapsed telemetry was added in PR
  #59 and is recorded in the Day 17 verification below.

## Day 17 - 2026-12-26 - Interim 8-step DDIM verification on RTX 4060 (superseded by Day 18)

### Selection and checkpoint identity

- **Historical Day 17 interim path (superseded by Day 18; not current):**
  8-step DDIM. The Day 16 sweep rejected steps 4, 3, and 2 against the quality
  gate, so 8-step DDIM remained the interim path pending distillation. At
  verification commit `b777ee8`, consistency-distillation code and checkpoint
  had not yet landed, and Pavan's Day 17 step-default reconciliation was not
  merge-ready (`models/dit/refine.py` callable default was `10` while
  eval/rollout/action-loop/backend defaults were `8`). Model code was not
  modified in the Day 17 pass. Since Day 18 (PR #64), the selected path is the
  aligned-grid 4-step consistency student summarized at the top of this file.
- **Checkpoint:** local gitignored `models/checkpoints/dit_hm3d.pt`,
  `88,881,074` bytes, SHA256
  `554bd9e975ed1affcc6c569661e6659bfa645e971d48a139cbf965fd76bab9be`,
  `step=5000`, `seed=42`, `episodes=21`, config
  `{'in_channels': 4, 'latent_size': 16, 'patch_size': 2, 'context_frames': 4, 'max_context_frames': 16, 'num_actions': 8, 'hidden_dim': 256, 'depth': 6, 'num_heads': 8, 'mlp_ratio': 4.0, 'dropout': 0.0, 'prediction_type': 'epsilon'}`
- **Host / packages:** WSL2 Ubuntu 22.04, conda `worldforge311`, Python
  `3.11.18`, `torch 2.4.1+cu121`, `torchvision 0.19.1+cu121`,
  `transformers 4.57.6`, `torch.cuda.is_available() = True`, NVIDIA GeForce
  RTX 4060 Laptop GPU (`8188 MiB`).
- **Split:** recorded minival held-out subset `val` (`ep_1022`-`ep_1030`,
  9 episodes, 504 windows); no held-out data used for training.

### Commands

```bash
conda activate worldforge311
python -m models.dit.checkpoint \
  --checkpoint models/checkpoints/dit_hm3d.pt \
  --latents dataset/processed/latents/ep_1022.npz \
  --device cuda --seed 42
python -m models.dit.eval_hm3d \
  --checkpoint models/checkpoints/dit_hm3d.pt \
  --split val --batch-size 16 --eval-refine-samples 9 \
  --steps 8 --device cuda --seed 42
python -m models.dit.rollout_eval \
  --checkpoint models/checkpoints/dit_hm3d.pt \
  --rollout-horizons 30 100 \
  --split val --steps 8 --device cuda --seed 42
```

### Verbatim output

Checkpoint reload and CUDA identity:

```text
NVIDIA GeForce RTX 4060 Laptop GPU, 0 MiB, 8188 MiB, 0 %
python 3.11.18
torch 2.4.1+cu121
torchvision 0.19.1+cu121
transformers 4.57.6
cuda_available True
device NVIDIA GeForce RTX 4060 Laptop GPU
-rwxrwxrwx 1 root root 88881074 Dec 23 08:36 models/checkpoints/dit_hm3d.pt
554bd9e975ed1affcc6c569661e6659bfa645e971d48a139cbf965fd76bab9be  models/checkpoints/dit_hm3d.pt
Checkpoint: models/checkpoints/dit_hm3d.pt (88,881,074 bytes)
Metadata: step=5000, seed=42, episodes=21
Config: {'in_channels': 4, 'latent_size': 16, 'patch_size': 2, 'context_frames': 4, 'max_context_frames': 16, 'num_actions': 8, 'hidden_dim': 256, 'depth': 6, 'num_heads': 8, 'mlp_ratio': 4.0, 'dropout': 0.0, 'prediction_type': 'epsilon'}
Reload check: exact_match=True, eval_shape=(1, 4, 16, 16), eval_mean=0.004321
Action swap (3 vs 4): out_a_mean=0.004321, out_b_mean=0.017081, max_abs_diff=0.160766, mean_abs_diff=0.043111, l2_diff=1.767613
```

Held-out 8-step evaluation:

```text
Checkpoint: models/checkpoints/dit_hm3d.pt (step=5000, train_episodes=21)
Held-out split=val: episodes=9, windows=504, device=cuda:0
Held-out diffusion MSE loss: mean=0.147739, std=0.241669 (1.49s)
Masked hole refinement (9 samples, hole_fraction=25.00%, steps=8): dit_refine_mean=108.32 ms | dit_refine_median=91.49 ms | total_elapsed=8613.94 ms
Full vs VAE-decoded target: PSNR=19.2619 dB | SSIM=0.695431
Hole vs VAE-decoded target: PSNR=13.8064 dB | SSIM=0.220720
Full vs raw HM3D frame:     PSNR=18.5917 dB | SSIM=0.584808
Hole vs raw HM3D frame:     PSNR=13.6508 dB | SSIM=0.213507
```

30/100-step rollout:

```text
Checkpoint: models/checkpoints/dit_hm3d.pt (step=5000, host=DESKTOP-OUTK604, device=cuda:0)
Split=val (9 eps), start_idx=3, steps=8, post_gt_policy=repeat_last, seed=42 (110.23s)
[H=30] grounded_steps=30 unsupervised=0 executed_steps=8 | latent_mse=1.845455±0.516533 | drift=1.860918±0.434118
      vs VAE: full=(10.92 dB, 0.0909) | 25%-region=(11.15 dB, 0.1062)
      vs RAW: full=(10.86 dB, 0.0874) | 25%-region=(11.11 dB, 0.1032)
[H=100] grounded_steps=56 unsupervised=44 executed_steps=8 | latent_mse=2.288544±0.409806 | drift=2.958550±0.696026
      vs VAE: full=(9.45 dB, 0.0574) | 25%-region=(9.65 dB, 0.0693)
      vs RAW: full=(9.40 dB, 0.0551) | 25%-region=(9.61 dB, 0.0672)
```

### Reproducibility and quality delta

| Metric (checkpoint `dit_hm3d.pt`, step 5000, 8 steps, seed 42) | Day 16 | Day 17 | Delta |
|---|---:|---:|---:|
| Held-out diffusion MSE mean | 0.147739 | 0.147739 | 0.000000 |
| Held-out diffusion MSE std | 0.241669 | 0.241669 | 0.000000 |
| Full vs VAE PSNR / SSIM | 19.2619 dB / 0.695431 | 19.2619 dB / 0.695431 | 0.0000 dB / 0.000000 |
| Hole vs VAE PSNR / SSIM | 13.8064 dB / 0.220720 | 13.8064 dB / 0.220720 | 0.0000 dB / 0.000000 |
| Full vs raw PSNR / SSIM | 18.5917 dB / 0.584808 | 18.5917 dB / 0.584808 | 0.0000 dB / 0.000000 |
| Hole vs raw PSNR / SSIM | 13.6508 dB / 0.213507 | 13.6508 dB / 0.213507 | 0.0000 dB / 0.000000 |
| H=30 latent MSE / drift | 1.845455 / 1.860918 | 1.845455 / 1.860918 | 0.000000 / 0.000000 |
| H=100 latent MSE / drift | 2.288544 / 2.958550 | 2.288544 / 2.958550 | 0.000000 / 0.000000 |

Quality metrics reproduce Day 16 exactly. Latency varied between runs:
eval `dit_refine_mean=108.32 ms`, median `91.49 ms`, total
`8613.94 ms`; rollout elapsed `110.23s` (Day 15 recorded `105.69s`). For the
100-step horizon, 56 steps stay grounded on recorded frames and 44 steps are
unsupervised; no ground-truth metrics are claimed where none exists beyond the
grounded frames. Reload check `exact_match=True`.

### Verification and artifact checks

```text
$ python -m pytest models/dit/tests -q  # re-run 2026-12-27 with review-fix tests
46 passed in 25.17s

$ ruff check models
All checks passed!

$ git check-ignore -v models/checkpoints/dit_hm3d.pt dataset/processed/latents/ep_1022.npz
.gitignore:26:models/checkpoints/	models/checkpoints/dit_hm3d.pt
.gitignore:24:dataset/processed/latents/	dataset/processed/latents/ep_1022.npz

$ git ls-files models/checkpoints dataset/processed/latents
(empty)

$ git status --short
 M docs/week3/EVALUATION.md
```

### Blockers / not measured

- Consistency distillation was not run: no distillation training code or
  `dit_hm3d_cd.pt` checkpoint was available on `main` at verification time.
- Pavan's Day 17 step-default reconciliation is not on `main`: `refine_latents`
  still defaults to `10` while eval/rollout/action-loop/backend default to `8`;
  model code was left untouched per the Day 17 constraint.

## Day 17 follow-up - 2026-12-26 - Depth quality re-test, production DA3 loader and V2 sign-bug ownership

Team-facing depth write-up is kept outside the tracked repo; scratch outputs are under gitignored `backend/uploads/depth_quality/retest/`.

Host for this follow-up: WSL2 Ubuntu 22.04, conda `worldforge311`, Python
`3.11.18`, `torch 2.4.1+cu121`, `torchvision 0.19.1+cu121`,
`transformers 4.57.6`, `torch.cuda.is_available() = True`, NVIDIA GeForce RTX
4060 Laptop GPU (`8188 MiB`).

Evidence commands (run on the RTX 4060 host on 2026-12-26; scratch outputs
under gitignored `backend/uploads/depth_quality/retest/`): quality re-test
`python -u backend/uploads/depth_quality/retest/retest_ab.py` -> `run_ab.log` /
`results.json` / `summarize_retest.py` -> `summary_ab.txt` (600 frames across
`ep_1001` + `ep_1022`-`ep_1030`, 5 models); high-resolution probe
`bash backend/uploads/depth_quality/retest/run_highres_probe.sh` ->
`highres_probe.log` / `da3_res_probe.json`; post-merge upload checks used
`retest/retest_prod_upload.py` (`prod_upload_merged_720.json`,
`prod_upload_merged_1080.json`) and V2 production check
`retest/verify_merged_v2.py` (`merged_v2_check.json`).

### Quality re-test verdict (all 600 HM3D frames, RTX 4060)

- **Review confirmed:** V2 Small's raw HF-pipeline depth is direction-inverted (`599/600` negative slope, mean raw rho `-0.9300`; production `depth.run()` saved `depth.npy` rho `-0.8725`, near-quartile mean `0.7774` > far-quartile `0.1233`).
- After sign-correcting V2 (`-raw` only), V2 delta1/AbsRel stay `0.7726/0.2085`; corrected rho becomes `0.9300` (aligned `0.9307`), slightly above DA3 raw rho `0.8860..0.9160`.
- **DA3METRIC-LARGE** wins the scale-shift-aligned error metrics decisively: delta1 `0.9437` vs `0.7726`, AbsRel `0.0721` vs `0.2085`, better on all `10/10` episodes, paired 95% CIs exclude 0 (`delta1 +0.1711 [+0.1584,+0.1840]`, `AbsRel -0.1365 [-0.1490,-0.1246]`), frame wins `90.7%/93.0%`.
- **Final verdict: `DA3METRIC-LARGE` on the RTX 4060** (GPU median latency `122.6 ms` vs V2 `121.8 ms`, peak VRAM `2082.6/2286.0 MB`, fits the 4060). V2 Small is only the fallback (its sign fix is merged via PR #60; verified below). CPU fallback is out of scope per team direction (production/testing is 4060-only).
- **Strict-script label note:** `retest_ab.py` / `summary_ab.txt` print
  `VERDICT: KEEP_V2` because the strict rule additionally requires a corrected
  rank-correlation (rho) win over sign-corrected V2 (V2 corrected rho `0.9300`
  vs DA3METRIC-LARGE `0.9160`, aligned `0.9195`). The team Day 17 decision
  selected `DA3METRIC-LARGE` (GO, GPU-only) on the scale-shift-aligned error
  metrics, where it wins decisively (delta1/AbsRel better on 10/10 episodes,
  paired 95% CIs exclude 0). Both labels are recorded for transparency; the
  selected production depth model is DA3METRIC-LARGE.

### High-resolution probe and production implementation (merged via PR #60)

- DA3 `process_res` is an inference option (default `504`): on the 1280x960 sample, `1288` -> `966x1288` (720p-class, `664 ms`, peak reserved `4880 MB`), `1456` -> `1092x1456` (`922 ms`, `5688 MB`), `1932` -> `1456x1932` (1080p-class, `2796 ms`, `8472 MB` reserved vs `8188 MiB` nominal - borderline). Safe default target is `1280` (`process_res=1288`); `WORLDFORGE_DEPTH_TARGET_LONG_SIDE=1920` selects 1080p-class with automatic OOM step-down.
- Vinesh implemented these production changes in PR #60 (`20421a2`, merged to `main` at `30ec572`): `reconstruction/depth.py` (DA3 loader/adapter, `round_process_res`, 80% OOM step-down ladder to 504, CLI `--process-res`/`--target-long-side`, V2 Small sign flip), `reconstruction/benchmark_depth.py` (shared loader), `backend/app/config.py` (`depth_model_id=depth-anything/DA3METRIC-LARGE`, `depth_device=cuda`, `depth_target_long_side=1280`), `backend/app/scenes.py` (upload path uses configured model/device/target), `requirements/reconstruction.txt` (pinned to tested `torch==2.4.1+cu121`, `transformers==4.57.6`, `depth-anything-3==0.1.1`, `addict==2.4.0`), and `backend/tests/test_depth.py` tests. Bhargav's parallel local implementation was superseded by PR #60 and dropped after fast-forwarding `Bhargav` to `main`; only this evaluation-doc change remains.
- Pre-merge probe `POST /api/scenes` on CUDA: default target `1280` -> HTTP `200`, `scene_ready=true`, depth `966x1288`, forward `1.603 s`, request total `24.957 s`; target `1920` -> HTTP `200`, `scene_ready=true`, depth `1456x1932`, forward `3.246 s`, request total `20.131 s`. Both produced finite normalized depth, unit-length normals and `layered_mesh` artifacts. Post-merge re-run is recorded below.

### V2 sign-bug ownership and resolution (for Vinesh)

- The bug was in Vinesh's production depth code: `reconstruction/depth.py` was created/modified by Vinesh (`bf1b278`, `42df9fb`, `c826350`) and never flipped V2's inverted HF-pipeline output.
- Bhargav's side produced the re-test evidence and scratch `-raw` fix validation (`rho +0.8725`, near `0.2226` < far `0.8767`, scene ready).
- **Resolved in PR #60** (`20421a2`, merged `30ec572`): `_v2_small_needs_flip` negates V2 Small's raw HF output before `normalize_depth`, with regression tests; DA3 output is left unflipped. Post-merge verification below confirms positive rho and near < far on the production path.

### Post-merge verification on `main` (2026-12-26)

- `main` at `d2f5be2` includes PR #60 (Vinesh: DA3 loader/CUDA/process_res, V2 sign flip, selectable DiT step config), PR #62 (Omkar: UI telemetry checks), and PR #61 (Pavan: history-noise stabilization, CLI validation, observed-latent preservation; `models/dit/history_noise.py` + tests). `Bhargav` was fast-forwarded to `d2f5be2`; redundant local DA3 edits dropped; `git status --short` shows only `M docs/week3/EVALUATION.md`.
- Tests: `python -m pytest backend/tests models/dit/tests -q` -> `214 passed, 1 warning in 41.09s` (WSL `worldforge311`, Python `3.11.18`, `torch 2.4.1+cu121`, `transformers 4.57.6`, RTX 4060).
- Post-merge production `POST /api/scenes` upload-to-scene (real DA3METRIC-LARGE on CUDA, `retest/retest_prod_upload.py`):
  - default target `1280`: HTTP `200`, `scene_ready=true`, `depth_shape=966x1288`, `depth_process_res=1288`, finite `0..1`, normals decoded length `1.000015..1.001859`, forward `1.813 s`, request total `24.487 s` (`retest/prod_upload_merged_720.json`).
  - target `1920`: HTTP `200`, `scene_ready=true`, `depth_shape=1456x1932`, `depth_process_res=1932`, finite `0..1`, normals decoded length `0.997367..1.002227`, forward `3.594 s`, request total `28.432 s` (`retest/prod_upload_merged_1080.json`).
- Post-merge V2 production check (`retest/verify_merged_v2.py`, `depth.run()` on HM3D `ep_1001/000000`, `device="cuda"`): saved `depth.npy` shape `128x128`, rho vs GT **`+0.871402`**, fitted slope **`+0.332967`**, near-quartile saved mean **`0.223265`** < far-quartile **`0.875746`** (`retest/merged_v2_check.json`). V2 sign bug is fixed on `main`.
- Day 17 follow-up had two unresolved items, both resolved by PR #64 (merged into `main` as `3688ff8`): consistency-distillation code and checkpoint had not yet landed, and the `models/dit/refine.py` callable default `num_inference_steps` was `10` while its CLI and eval/backend defaults were `8`. Pavan's merged PR #61 is history-noise stabilization, not distillation. PR #64 adds `models/dit/train_consistency.py`, the checkpoint sampler schema, and sets the `refine_latents` default to `8` (while the paired student config uses `steps=4` + `sampler=auto`).

## Day 18 - 2026-12-27 - Consistency distillation productionization and acceptance (review fixes applied)

### Selection and configuration pairing

- **Selected path:** 4-step consistency distillation of the 5,000-step
  `dit_hm3d.pt` teacher. The official student checkpoint was retrained on the
  aligned 4-point training schedule (`--n-timesteps 3`, schedule
  `[999, 666, 333, 0]` = the 4-step inference grid; see the schedule convention
  below), and every official Day 18 number below was re-measured on that
  checkpoint.
- **3-step consistency is not selected.** Official 3-step held-out evaluation
  is slightly below 4-step on full-frame PSNR/SSIM (`21.6876 dB / 0.758805` vs
  `21.8195 dB / 0.768787`) and hole PSNR/SSIM (`16.2450 dB / 0.334647` vs
  `16.3473 dB / 0.337820`). On the production-style ~50% hole check, 3-step
  SSIM is clearly worse than the 8-step teacher (full `0.412763` vs `0.448467`,
  hole `-0.157345` vs `-0.079321`), and its production-wired latency gain is
  small and inconsistent across runs (in the earlier run 3-step was slower;
  in the official re-run it was ~1.08x faster in median wall+sync). 3-step is
  therefore recorded for completeness only — it is **not** a documented
  faster/viable alternative and is not the shipped configuration.
- **Rejected on quality:** 1-2-step consistency and reduced-step DDIM (4/3/2
  steps; see Day 16 sweep and the selection screen below).
- **History noise:** keep `WORLDFORGE_HISTORY_NOISE_STD=0.0`. The 4060 ablation
  showed `0.05` only marginally changes latent MSE and does not reduce drift
  (values below).
- **Checkpoint / step pairing:** the checkpoint and step count ship together.
  Sampler `auto` follows checkpoint metadata (`ddim` for legacy checkpoints,
  `consistency` for the distilled student), while `Settings.num_inference_steps`
  stays `8` as the safe legacy DDIM fallback.

| Checkpoint | `WORLDFORGE_NUM_INFERENCE_STEPS` | `WORLDFORGE_HISTORY_NOISE_STD` | `WORLDFORGE_REFINEMENT_SAMPLER` | Status |
|---|---:|---:|---|---|
| Legacy teacher `dit_hm3d.pt` | 8 | 0.0 | `auto` (-> `ddim`) | Fallback, tested |
| **Consistency student `dit_hm3d_cd.pt`** | **4** | **0.0** | `auto` (-> `consistency`) | **Selected** |
| Consistency student `dit_hm3d_cd.pt` at `steps=3` | 3 | 0.0 | `auto` (-> `consistency`) | Not selected (evaluated; lower held-out quality, worse production-style SSIM than teacher, latency gain small/inconsistent) |

Mis-pairing caveat: the student at `steps=8` was not quality-measured, and the
teacher at `steps=4` fails the quality gate. The `RefinementPairingError`
guard (PR #68) rejects mis-paired sampler/step configurations at load time
rather than running them.

### Schedule convention and aligned-grid retrain (review blocker #2)

Consistency training and inference use different indexing conventions, which
was previously undocumented:

- **Training:** `--n-timesteps N` means **N consistency transitions** over
  **N+1 schedule points** `linspace(999, 0, N+1).round().long()`.
- **Inference:** `--steps S` evaluates `consistency_x0` at **S grid points**
  `linspace(999, 0, S)` (S-1 transitions plus the trivial `t=0` boundary).

| Use | Value | Grid |
|---|---:|---|
| Training (`consistency_timestep_schedule(N)`) | `N=3` (default) | `[999, 666, 333, 0]` — 4 points, matches 4-step inference |
| Training (`consistency_timestep_schedule(N)`) | `N=4` (original mismatched run) | `[999, 749, 500, 250, 0]` — 5 points |
| Inference | `steps=4` | `[999, 666, 333, 0]` |
| Inference | `steps=3` | `[999, 499, 0]` |
| Inference (legacy DDIM) | `steps=8` | `[999, 856, 713, 570, 428, 285, 142, 0]` |

Review resolution: the convention is documented in the
`models/dit/train_consistency.py` module docstring, `consistency_timestep_schedule`
docstring, and `--n-timesteps` CLI help; `models/dit/refine.py` cross-references
it; `DEFAULT_N_TIMESTEPS` is now `3`; and
`test_consistency_schedule_convention_matches_four_step_inference` locks the
equality `consistency_timestep_schedule(3) == linspace(999, 0, steps=4)`.
The student was also retrained on the aligned grid (`n_timesteps=3`, same
2000 steps / batch 32 / lr `3e-5` / seed 42 / EMA `0.995` / `sigma_data=0.7` /
teacher / train episodes) and is now the official `dit_hm3d_cd.pt`; the earlier
`n_timesteps=4` checkpoint is archived locally as `dit_hm3d_cd_n4.pt`.

| Training run (RTX 4060, 2000 steps, seed 42) | Training schedule | Held-out 4-step full PSNR / SSIM | Held-out 4-step hole PSNR / SSIM | Rollout H=30 latent MSE / drift | Rollout H=100 latent MSE / drift | Production-style full / hole SSIM |
|---|---|---|---|---|---|---|
| Mismatched `n_timesteps=4` (archived `dit_hm3d_cd_n4.pt`, SHA `0b10461b...`) | `[999, 749, 500, 250, 0]` | 21.1304 dB / 0.756372 | 15.5344 dB / 0.267235 | `0.492733 ± 0.047553` / `0.177494 ± 0.005143` | `0.521626 ± 0.075691` / `0.182654 ± 0.014270` | 0.446259 / -0.082608 |
| **Aligned `n_timesteps=3` (official `dit_hm3d_cd.pt`, SHA `bd32c7d6...`)** | **`[999, 666, 333, 0]`** | **21.8195 dB / 0.768787** | **16.3473 dB / 0.337820** | **`0.478557 ± 0.073141` / `0.086535 ± 0.020720`** | **`0.618420 ± 0.148316` / `0.156827 ± 0.066466`** | **0.458313 / -0.058434** |

The aligned-grid retrain is better on held-out 4-step eval, production-style
quality, and H=30 rollout latent MSE/drift; the H=100 rollout is mixed (higher
latent MSE/drift and lower full-frame PSNR `13.45` vs `14.56 dB`, but higher
full-frame SSIM `0.3122` vs `0.1781`). Final training losses (`0.363047` for
n3 vs `0.222450` for n4) are not comparable because the schedule grids differ.
Decision: adopt the aligned-grid checkpoint as official and re-run all official
evidence on it (numbers below).

### Host and package versions

- Host: WSL2 Ubuntu 22.04, conda environment `worldforge311`
- Python: `3.11.18`
- GPU: NVIDIA GeForce RTX 4060 Laptop GPU, `8188 MiB`
- Packages: `torch 2.4.1+cu121`, `torchvision 0.19.1+cu121`,
  `transformers 4.57.6`
- Split: recorded minival held-out subset `val` (`ep_1022`-`ep_1030`,
  9 episodes, 504 windows); no held-out data used for training
- Training data for the student: 21 train-split episodes (`ep_1001`-`ep_1021`,
  1,176 `N=4` context windows; `N=4` here is the context length, distinct from
  `n_timesteps=3` transitions)

### Official consistency student checkpoint

The production distillation script is `models/dit/train_consistency.py`
(`python -m models.dit.train_consistency`). Command used for the official
aligned-grid student:

```bash
conda activate worldforge311
python -u -m models.dit.train_consistency \
  --device cuda --steps 2000 --batch-size 32 --lr 3e-5 --seed 42 \
  --n-timesteps 3 --ema-decay 0.995 --sigma-data 0.7 --log-every 100 \
  --out-dir models/checkpoints --checkpoint-name dit_hm3d_cd_n3.pt
```

The saved `dit_hm3d_cd_n3.pt` was then copied to `models/checkpoints/dit_hm3d_cd.pt`
(same bytes/SHA256); the previous `n_timesteps=4` checkpoint was archived as
`dit_hm3d_cd_n4.pt`. Training log excerpt (`retrain_n3.log`, gitignored
scratch):

```text
teacher=models/checkpoints/dit_hm3d.pt step=5000 params=7,395,344 train_windows=1176 episodes=21
CD schedule (4 points): [999, 666, 333, 0]
step=0001/2000 loss=15.097243 elapsed=1.3s (1.257s/step)
step=0100/2000 loss=1.689183 elapsed=22.8s (0.228s/step)
step=1800/2000 loss=0.315234 elapsed=396.0s (0.220s/step)
step=1900/2000 loss=0.425725 elapsed=417.9s (0.220s/step)
step=2000/2000 loss=0.363047 elapsed=440.2s (0.220s/step)
Saved consistency checkpoint: models/checkpoints/dit_hm3d_cd_n3.pt (59,237,952 bytes / 56.49 MB) train_s=440.2
```

Official student identity (local gitignored path
`models/checkpoints/dit_hm3d_cd.pt`; not committed):

- Size: `59,237,952` bytes (`56.49 MB`)
- SHA256:
  `bd32c7d6050ab25ebcf7afe3c8b5d07442633eff3340aae17a5c2883522e053c`
- Metadata: `step=2000`, `seed=42`, `episodes=21`, `sampler=consistency`,
  `sigma_data=0.7`, `teacher_checkpoint=models/checkpoints/dit_hm3d.pt`,
  `teacher_step=5000`, `student_steps=2000`, `n_timesteps=3`,
  `schedule=[999, 666, 333, 0]` (matches the 4-step inference grid),
  `lr=3e-05`, `batch_size=32`, `ema_decay=0.995`,
  `final_loss=0.363046795129776`, `train_s=440.196080742`
- `load_checkpoint(..., device="cuda")` attaches
  `refinement_sampler=consistency` and `consistency_sigma_data=0.7`
- Reload and action swap:

```text
Checkpoint: models/checkpoints/dit_hm3d_cd.pt (59,237,952 bytes)
Metadata: step=2000, seed=42, episodes=21
Config: {'in_channels': 4, 'latent_size': 16, 'patch_size': 2, 'context_frames': 4, 'max_context_frames': 16, 'num_actions': 8, 'hidden_dim': 256, 'depth': 6, 'num_heads': 8, 'mlp_ratio': 4.0, 'dropout': 0.0, 'prediction_type': 'epsilon'}
Reload check: exact_match=True, eval_shape=(1, 4, 16, 16), eval_mean=-0.014898
Action swap (3 vs 4): out_a_mean=-0.014898, out_b_mean=-0.018008, max_abs_diff=0.156218, mean_abs_diff=0.038561, l2_diff=1.566666
```

Legacy checkpoints without `sampler`/`sigma_data` default to `ddim`/`0.7`;
training checkpoints written by `models/dit/train.py` record
`"sampler": "ddim"`.

### Held-out HM3D evaluation on RTX 4060

Official student, 4-step consistency:

```bash
python -m models.dit.eval_hm3d \
  --checkpoint models/checkpoints/dit_hm3d_cd.pt \
  --split val --batch-size 16 --eval-refine-samples 9 \
  --steps 4 --device cuda --seed 42
```

Verbatim output:

```text
Checkpoint: models/checkpoints/dit_hm3d_cd.pt (step=2000, train_episodes=21)
Held-out split=val: episodes=9, windows=504, device=cuda:0, history_noise_std=0.0
Held-out diffusion MSE loss: mean=0.176459, std=0.280961 (1.10s)
Masked hole refinement (9 samples, hole_fraction=25.00%, steps=4, sampler=consistency): dit_refine_mean=40.93 ms | dit_refine_median=27.20 ms | total_elapsed=4926.80 ms
Full vs VAE-decoded target: PSNR=21.8195 dB | SSIM=0.768787
Hole vs VAE-decoded target: PSNR=16.3473 dB | SSIM=0.337820
Full vs raw HM3D frame:     PSNR=20.4381 dB | SSIM=0.637942
Hole vs raw HM3D frame:     PSNR=16.2068 dB | SSIM=0.324169
```

Official student, 3-step consistency (recorded for completeness; not selected):

```bash
python -m models.dit.eval_hm3d \
  --checkpoint models/checkpoints/dit_hm3d_cd.pt \
  --split val --batch-size 16 --eval-refine-samples 9 \
  --steps 3 --device cuda --seed 42
```

Verbatim output:

```text
Checkpoint: models/checkpoints/dit_hm3d_cd.pt (step=2000, train_episodes=21)
Held-out split=val: episodes=9, windows=504, device=cuda:0, history_noise_std=0.0
Held-out diffusion MSE loss: mean=0.176459, std=0.280961 (1.01s)
Masked hole refinement (9 samples, hole_fraction=25.00%, steps=3, sampler=consistency): dit_refine_mean=30.27 ms | dit_refine_median=21.77 ms | total_elapsed=4330.81 ms
Full vs VAE-decoded target: PSNR=21.6876 dB | SSIM=0.758805
Hole vs VAE-decoded target: PSNR=16.2450 dB | SSIM=0.334647
Full vs raw HM3D frame:     PSNR=20.3985 dB | SSIM=0.632668
Hole vs raw HM3D frame:     PSNR=16.0860 dB | SSIM=0.321117
```

Selection screen (scratch student, same protocol and seed, before the official
retrain) and official confirmation:

| Path | Full vs VAE PSNR / SSIM | Hole vs VAE PSNR / SSIM | Hole vs raw PSNR / SSIM |
|---|---:|---:|---:|
| Day 16 8-step DDIM teacher | 19.2619 dB / 0.695431 | 13.8064 dB / 0.220720 | 13.6508 dB / 0.213507 |
| Day 16 4-step DDIM teacher | 18.0371 dB / 0.615953 | 12.9755 dB / 0.228667 | 12.8355 dB / 0.219445 |
| Scratch 4-step consistency student | 21.1558 dB / 0.756575 | 15.5602 dB / 0.268365 | 15.4495 dB / 0.257811 |
| Scratch 3-step consistency student | 20.6978 dB / 0.746756 | 15.0666 dB / 0.236823 | 14.8961 dB / 0.226949 |
| **Official 4-step consistency student (aligned grid)** | **21.8195 dB / 0.768787** | **16.3473 dB / 0.337820** | **16.2068 dB / 0.324169** |
| Official 3-step consistency student (not selected) | 21.6876 dB / 0.758805 | 16.2450 dB / 0.334647 | 16.0860 dB / 0.321117 |

Checkpoint/config identity and provenance for the table: teacher rows use
`models/checkpoints/dit_hm3d.pt` (step 5000) at 8-step or 4-step DDIM, seed 42;
consistency rows use `models/checkpoints/dit_hm3d_cd.pt` (step 2000,
`sampler=consistency`, aligned schedule `[999, 666, 333, 0]`) at 4 or 3 steps;
scratch rows are the pre-retrain scratch student run with the original 5-point
schedule `[999, 749, 500, 250, 0]` (2000 steps, seed 42, `sampler=consistency`,
not a deliverable, recorded in gitignored
`backend/uploads/distill_test/n4_2000/cd_eval_2000steps.json` and
`prod_wired_eval_4step.log` for scratch checkpoint
`prod_cd_student_2000steps.pt`; the 1-2-step gate best values are the EMA
1-step row in the same JSON and are distinct from the archived official
mismatched n4 checkpoint row in the retrain comparison above). Commands are
the `eval_hm3d` commands above and the Day 16 sweep (`--steps 8/4/3`, same
split, seed, and 9-sample hole protocol), all on the RTX 4060 host and date
recorded in this Day 18 section.

The official 4-step student beats the 8-step DDIM teacher by `+2.5576 dB`
full-frame PSNR / `+0.073356` SSIM and `+2.5409 dB` hole PSNR / `+0.117100`
hole SSIM on this protocol. Scratch 1-2-step students failed the gate (best
1-step full PSNR `17.03 dB`, hole PSNR `11.56 dB`, hole SSIM `0.0957`) and are
not part of the shipped path.

### Production-style held-out check (real `HoleRefiner`)

Protocol: 9 held-out `val` samples, target VAE frame at `128x128` with the right
half painted renderer background `(12, 13, 14)`, through real `HoleRefiner`
(`128` resize -> SDVAE encode -> refine -> SDVAE decode -> hole-only composite),
seed 42, action `TURN_LEFT`. This is fidelity under production conditioning on
held-out latents, **not** ground-truth quality on real rendered holes.
Checkpoint/config pairing: teacher rows use `models/checkpoints/dit_hm3d.pt`
(step 5000) at `steps=8` or `steps=4` DDIM; student rows use official
aligned-grid `models/checkpoints/dit_hm3d_cd.pt` (step 2000, SHA256
`bd32c7d6050ab25ebcf7afe3c8b5d07442633eff3340aae17a5c2883522e053c`) at
`steps=4` or `steps=3` (`sampler=consistency`, `history_noise_std=0.0`).
Command: `python -u backend/uploads/distill_test/run_quality_official.py`
(gitignored scratch wrapper around real `HoleRefiner`; output
`official_prod_hm3d_quality_results.json`).

| Path (official aligned-grid student for consistency rows) | Full vs VAE PSNR / SSIM | Hole vs VAE PSNR / SSIM |
|---|---:|---:|
| 8-step DDIM teacher | 10.0963 dB / 0.448467 | 7.0860 dB / -0.079321 |
| 4-step DDIM teacher | 9.7326 dB / 0.431530 | 6.7223 dB / -0.110008 |
| **4-step consistency student** | **11.9645 dB / 0.458313** | **8.9542 dB / -0.058434** |
| 3-step consistency student (not selected) | 12.4054 dB / 0.412763 | 9.3952 dB / -0.157345 |

Hole SSIM remains negative for every path under this ~50% hole protocol; the
4-step student's full and hole SSIM are slightly better (less negative for the
hole) than the 8-step teacher, while 3-step SSIM is clearly worse than the
teacher despite higher hole PSNR. Do not claim good production hole SSIM or
ground-truth real-hole quality.

### 30/100-step rollout on RTX 4060

Commands:

```bash
python -m models.dit.rollout_eval \
  --checkpoint models/checkpoints/dit_hm3d_cd.pt \
  --rollout-horizons 30 100 --split val --steps 4 --device cuda --seed 42
python -m models.dit.rollout_eval \
  --checkpoint models/checkpoints/dit_hm3d.pt \
  --rollout-horizons 30 100 --split val --steps 8 --device cuda --seed 42
```

Verbatim output (student 4-step consistency):

```text
Checkpoint: models/checkpoints/dit_hm3d_cd.pt (step=2000, host=DESKTOP-OUTK604, device=cuda:0)
Split=val (9 eps), start_idx=3, steps=4, sampler=consistency, post_gt_policy=repeat_last, history_noise_std=0.0, seed=42 (47.17s)
[H=30] grounded_steps=30 unsupervised=0 executed_steps=4 | latent_mse=0.478557±0.073141 | drift=0.086535±0.020720
      vs VAE: full=(14.93 dB, 0.2955) | 25%-region=(15.87 dB, 0.3676)
      vs RAW: full=(14.75 dB, 0.2805) | 25%-region=(15.73 dB, 0.3539)
[H=100] grounded_steps=56 unsupervised=44 executed_steps=4 | latent_mse=0.618420±0.148316 | drift=0.156827±0.066466
      vs VAE: full=(13.45 dB, 0.3122) | 25%-region=(14.19 dB, 0.3595)
      vs RAW: full=(13.30 dB, 0.2963) | 25%-region=(14.06 dB, 0.3442)
```

Verbatim output (teacher 8-step DDIM):

```text
Checkpoint: models/checkpoints/dit_hm3d.pt (step=5000, host=DESKTOP-OUTK604, device=cuda:0)
Split=val (9 eps), start_idx=3, steps=8, sampler=ddim, post_gt_policy=repeat_last, history_noise_std=0.0, seed=42 (65.80s)
[H=30] grounded_steps=30 unsupervised=0 executed_steps=8 | latent_mse=1.845455±0.516533 | drift=1.860918±0.434118
      vs VAE: full=(10.92 dB, 0.0909) | 25%-region=(11.15 dB, 0.1062)
      vs RAW: full=(10.86 dB, 0.0874) | 25%-region=(11.11 dB, 0.1032)
[H=100] grounded_steps=56 unsupervised=44 executed_steps=8 | latent_mse=2.288544±0.409806 | drift=2.958550±0.696026
      vs VAE: full=(9.45 dB, 0.0574) | 25%-region=(9.65 dB, 0.0693)
      vs RAW: full=(9.40 dB, 0.0551) | 25%-region=(9.61 dB, 0.0672)
```

Teacher quality metrics reproduce Day 15/17 exactly; wall-clock varies between
runs. On this rollout protocol the 4-step consistency student is far closer to
the recorded trajectory than the 8-step DDIM teacher.

### History-noise ablation on RTX 4060

Teacher `models/checkpoints/dit_hm3d.pt` (step 5000), 8-step DDIM,
`history_noise_std` `0.0`/`0.05`, `val`, seed 42, same rollout protocol as
above. Commands (RTX 4060, 2026-12-27; scratch wrapper
`backend/uploads/depth_quality/retest/run_history_noise_4060.sh`, logs
`history_noise_4060_0.0.log` and `history_noise_4060_0.05.log`):

```bash
python -u -m models.dit.rollout_eval \
  --checkpoint models/checkpoints/dit_hm3d.pt \
  --rollout-horizons 30 100 --split val --steps 8 \
  --history-noise-std 0.0 --device cuda --seed 42
python -u -m models.dit.rollout_eval \
  --checkpoint models/checkpoints/dit_hm3d.pt \
  --rollout-horizons 30 100 --split val --steps 8 \
  --history-noise-std 0.05 --device cuda --seed 42
```

| `history_noise_std` | H=30 latent MSE | H=30 drift | H=100 latent MSE | H=100 drift |
|---:|---:|---:|---:|---:|
| `0.0` | `1.845455 ± 0.516533` | `1.860918 ± 0.434118` | `2.288544 ± 0.409806` | `2.958550 ± 0.696026` |
| `0.05` | `1.835543 ± 0.503137` | `1.861266 ± 0.440735` | `2.268622 ± 0.380464` | `2.960844 ± 0.724381` |

Conclusion: keep `history_noise_std=0.0`; `0.05` gives only marginal latent-MSE
change and slightly worse drift.

### Production-wired latency on RTX 4060

Interleaved benchmark, 12 rounds per config, real uploaded production scene
`turn_left` frame (`512x512`, pixel hole fraction `0.4766`), real `HoleRefiner`
+ production `refine_latents` (no monkeypatch), device CUDA, seed 42, warm-up
before timing. Config pairing: teacher rows use `models/checkpoints/dit_hm3d.pt`
(step 5000; 8-step or 4-step DDIM); consistency rows use official aligned-grid
`models/checkpoints/dit_hm3d_cd.pt` (step 2000, SHA256
`bd32c7d6050ab25ebcf7afe3c8b5d07442633eff3340aae17a5c2883522e053c`; 4-step
selected, 3-step not selected; `history_noise_std=0.0`). Command:
`python -u backend/uploads/distill_test/run_official_bench.py` (gitignored
scratch; output `official_prod_bench_wired_results.json`).

| Config | `refine_ms` median (mean) | `elapsed_ms` median (mean) | Wall+sync median (mean) |
|---|---:|---:|---:|
| 8-step DDIM teacher | 58.28 ms (60.46) | 120.70 ms (126.83) | 132.78 ms (141.19) |
| 4-step DDIM teacher | 34.72 ms (37.48) | 91.15 ms (99.08) | 104.19 ms (113.19) |
| **4-step consistency student** | **36.85 ms (38.45)** | **101.68 ms (104.31)** | **114.76 ms (117.40)** |
| 3-step consistency student (not selected) | 28.43 ms (33.12) | 92.79 ms (96.31) | 106.34 ms (110.46) |

Versus the 8-step DDIM teacher in this run, the 4-step consistency student
reduces median `refine_ms` by `36.8%`, median `elapsed_ms` by `15.8%`, and
median wall+sync by `13.6%` (`~1.16x` median wall speedup; mean wall reduction
`16.9%` / `~1.20x`). An earlier official run with the mismatched `n_timesteps=4`
checkpoint measured `38.79 ms` refine median / `107.37 ms` elapsed median /
`120.81 ms` wall vs `75.62 ms` / `154.93 ms` / `168.68 ms` for the teacher
(`~1.40x` median wall), and an even earlier scratch-student run measured
`~1.21x` wall. Laptop 4060 timings are noisy across runs (even the teacher's
median `refine_ms` moved from `75.62` to `58.28 ms`); the honest summary is
**~1.15-1.4x total median speedup**, with the refine loop roughly `1.6-1.8x`
faster, **not 2x end-to-end**. The 3-step vs 4-step difference is small and
inconsistent across runs (earlier run: 3-step slower at `139.16` vs `120.81 ms`
median wall; this run: `106.34` vs `114.76 ms`), so 4-step is selected on
quality.

### Live WebRTC acceptance on RTX 4060

Scratch script `backend/uploads/distill_test/live_webrtc_acceptance.py` (gitignored)
starts a real `uvicorn backend.app.main:app` subprocess with the paired env
config (`WORLDFORGE_DIT_CHECKPOINT=models/checkpoints/dit_hm3d_cd.pt`,
`WORLDFORGE_NUM_INFERENCE_STEPS=4`, `WORLDFORGE_HISTORY_NOISE_STD=0.0`,
`WORLDFORGE_REFINEMENT_SAMPLER=auto`), activates an uploaded scene via
`GET /api/scenes/{id}/scene`, negotiates a real aiortc offer/video/DataChannel,
receives frames, sends `TURN_LEFT`, and checks ack, metadata, and observed-region
geometry against the rendered turned frame. Command:
`python backend/uploads/distill_test/live_webrtc_acceptance.py` (RTX 4060,
2026-12-27; output JSON below). Re-run with the aligned-grid official
checkpoint (SHA256 `bd32c7d6...`).

Key fields from `backend/uploads/distill_test/live_webrtc_acceptance.json`
(device `NVIDIA GeForce RTX 4060 Laptop GPU`; omitted fields include port,
scene id, and frame indices):

```json
{
  "settings": {
    "checkpoint": "models/checkpoints/dit_hm3d_cd.pt",
    "num_inference_steps": 4,
    "history_noise_std": 0.0,
    "refinement_sampler": "auto"
  },
  "probe": {
    "health": {"status": "ok", "service": "worldforge-backend", "version": "0.1.0"},
    "active_scene_http_status": 200,
    "scene_ready": true,
    "frames_received": 30,
    "ack_accepted": true,
    "initial_pending_seen": true,
    "last_frame_metadata": {
      "action": "TURN_LEFT",
      "pixel_shape": [512, 512],
      "generated": {
        "filled": true,
        "reason": "refined",
        "pixel_fraction": 0.4766082763671875,
        "latent_fraction": 0.546875,
        "bbox": [0, 0, 389, 512]
      },
      "elapsed_ms": 2502.812,
      "refine_ms": 881.794,
      "num_inference_steps": 4,
      "sampler": "consistency",
      "seed": 42
    },
    "refined_metadata_contract_ok": true,
    "frame_shape": [512, 512, 3],
    "observed_mean_abs_diff_vs_render": 1.838622294782465,
    "geometry_observed_region_sanity_ok": true,
    "json_serializable": true
  },
  "ok": true
}
```

The live probe was the first refined turn after upload/activation, so its
`refine_ms=881.794` is not steady-state latency; use the warm production-wired
benchmark above for latency. Refined frame saved to
`backend/uploads/distill_test/live_turn_frame.png`.

### Browser acceptance (headless Chrome via Playwright)

Scratch script `backend/uploads/distill_test/browser_acceptance.py` uploaded
`backend/uploads/sample/source.png` through the real Vite frontend
(`http://localhost:5173`) talking to the real backend configured with the same
paired student env config; Chrome `159.0.0.0` headless on Windows. Key fields
from `backend/uploads/distill_test/browser_acceptance.json` (browser shown as
the user-agent version string; `photoStatus` omitted for brevity):

```json
{
  "browser": "HeadlessChrome/159.0.0.0",
  "upload_ok": true,
  "initial": {
    "connectionState": "connected",
    "status": {"Sequence": "0", "Last acknowledgement": "waiting", "Stream": "receiving"},
    "canvasVisibility": "visible",
    "videoReadyState": 4,
    "stats": "FPS\n10 FPS\nLATENCY\n16 ms\nCONNECTION\nconnected\nACTION\n—\nFRAMES\n211"
  },
  "action_sent": "a -> TURN_LEFT",
  "after_turn_left": {
    "connectionState": "connected",
    "status": {"Sequence": "1", "Last acknowledgement": "accepted", "Stream": "receiving"},
    "canvasVisibility": "visible",
    "videoReadyState": 4,
    "stats": "FPS\n10 FPS\nLATENCY\n23 ms\nCONNECTION\nconnected\nACTION\n—\nFRAMES\n611",
    "generatedLabel": "Generated region · 48% of view\ngenerated (DiT hole refinement; unobserved regions synthesized, not ground truth)",
    "generatedState": "generated",
    "alerts": []
  },
  "page_errors": [],
  "console_errors": [],
  "ok": true
}
```

Screenshots captured in that run:
`backend/uploads/distill_test/browser_acceptance_connected.png` (initial
streaming canvas) and `backend/uploads/distill_test/browser_acceptance_turn_left.png`
(after `TURN_LEFT` with generated-region label). The Vite dev server used
`VITE_SIGNALING_URL` pointing at the WSL backend; both servers were stopped
after the capture. The capture had no page or console errors. Browser
acceptance is automated-only (headless Chrome 159); no manual visual QC was
performed and the viewport was not recorded in that capture.

### Review fixes applied for PR #64

1. **Stale/false doc claims:** the Day 17 interim 8-step path is marked
   superseded by Day 18; the outdated Day 17 pytest count is replaced with the
   current re-run; the external depth-quality link is removed; the Day 17
   follow-up blocker note is marked resolved by PR #64; and this section no
   longer says "uncommitted / no push/PR update".
2. **Schedule convention mismatch:** documented above and in
   `models/dit/train_consistency.py` / `models/dit/refine.py`, locked by a unit
   test, and resolved by retraining on the aligned `n_timesteps=3` schedule and
   re-running official evidence on that checkpoint.
3. **3-step overclaim:** all "documented faster alternative" / "viable
   alternative" wording is removed from tracked docs and the team brief;
   official 3-step held-out and production-style results are recorded above and
   3-step is explicitly not selected.

### Verification and artifact checks

```text
$ python -m pytest models/dit/tests -q
46 passed in 25.17s

$ python -m pytest backend/tests models/dit/tests -q
229 passed, 1 warning in 25.97s

$ ruff check models backend/app backend/tests
All checks passed!

$ python -m models.dit.checkpoint --checkpoint models/checkpoints/dit_hm3d_cd.pt --latents dataset/processed/latents/ep_1022.npz --device cuda --seed 42
Checkpoint: models/checkpoints/dit_hm3d_cd.pt (59,237,952 bytes)
Metadata: step=2000, seed=42, episodes=21
Config: {'in_channels': 4, 'latent_size': 16, 'patch_size': 2, 'context_frames': 4, 'max_context_frames': 16, 'num_actions': 8, 'hidden_dim': 256, 'depth': 6, 'num_heads': 8, 'mlp_ratio': 4.0, 'dropout': 0.0, 'prediction_type': 'epsilon'}
Reload check: exact_match=True, eval_shape=(1, 4, 16, 16), eval_mean=-0.014898
Action swap (3 vs 4): out_a_mean=-0.014898, out_b_mean=-0.018008, max_abs_diff=0.156218, mean_abs_diff=0.038561, l2_diff=1.566666
```

Artifact checks:

```text
$ git check-ignore -v models/checkpoints/dit_hm3d_cd.pt
.gitignore:26:models/checkpoints/	models/checkpoints/dit_hm3d_cd.pt

$ git ls-files models/checkpoints dataset/processed/latents backend/uploads
(empty)
```

Scratch evidence under gitignored `backend/uploads/distill_test/` includes the
official checkpoint verification, 4-step and 3-step eval/rollout logs,
production-style quality JSON, wired latency JSON, live WebRTC JSON/frame,
browser JSON/screenshots, and the aligned-grid training log. The checkpoint
remains local/gitignored and is not committed; checkpoint
distribution/handoff is still an open team item. The Day 18 productionization
commit `2f5d930` and its review fixes in `6150302` were merged into `main` via
PR #64 (`3688ff8`); PR #66 (observed context anchor) merged later as
`e1eec05`. The merged-tree rerun is recorded under Day 19 below.

### Not measured

- Official HM3D `val` split: not downloaded; evidence uses the recorded minival
  held-out subset (`ep_1022`-`ep_1030`).
- Real rendered-hole ground-truth quality: not measured (no ground truth exists
  for real disocclusion holes); production-style held-out hole SSIM is negative
  for every method.
- Student at non-paired settings such as `steps=8`: not measured. 3-step
  consistency rollout (30/100-step) was not measured; its held-out eval and
  production-style quality were measured and are recorded above. Teacher at
  `steps=4`: fails the quality gate on the 25% hole protocol.
- Rollouts beyond `H=100` and per-episode rollout breakdown: not measured/printed.
- CPU fallback gate: out of scope (production/testing is RTX 4060 only); repo
  tests still use tiny CPU synthetic models.
- A live headed (manual interactive) browser session, non-Chromium browsers,
  mobile/touch, and perceptual quality of generated holes in the browser: not
  measured. Browser acceptance is automation-verified label/metadata/layout
  behavior plus manual visual QC of the captured screenshots where recorded;
  the Day 18 capture was automated-only (headless Chrome 159), viewport was not
  recorded, and no manual visual QC was performed. The Day 19 frontend
  acceptance (PR #69, merged `4855892`) recorded explicit viewport facts and
  manual visual QC of its three screenshots under Day 19 below (headless
  captures, not a live headed session).
- Steady-state live end-to-end action RTT in the browser: not measured; the
  production-wired `HoleRefiner` benchmark is the latency evidence.

## Day 19 - 2026-12-28 - Merged-tree consistency turn probe

### Merged tree and checkpoint identity

`Bhargav` was synced from `6150302` to merged `main` `e1eec05` with
`git fetch origin && git merge origin/main` (fast-forward; includes PR #64
merge `3688ff8` and PR #66). The official student checkpoint was re-verified
from the merged tree on the RTX 4060 (WSL2 Ubuntu 22.04, `worldforge311`,
Python `3.11.18`, `torch 2.4.1+cu121`, CUDA available, NVIDIA GeForce RTX 4060
Laptop GPU):

```text
checkpoint: models/checkpoints/dit_hm3d_cd.pt
bytes: 59237952
sha256: bd32c7d6050ab25ebcf7afe3c8b5d07442633eff3340aae17a5c2883522e053c
payload_step: 2000
payload_seed: 42
sampler: consistency
sigma_data: 0.7
n_timesteps: 3
schedule: [999, 666, 333, 0]
teacher_checkpoint: models/checkpoints/dit_hm3d.pt
teacher_step: 5000
final_loss: 0.363046795129776
train_s: 440.196080742
episodes_count: 21
model_refinement_sampler: consistency
model_consistency_sigma_data: 0.7
reload_report: reload_exact_match=True, eval_mean=-0.014897901564836502,
  action_a=3, action_b=4, max_abs_diff=0.15621840953826904,
  mean_abs_diff=0.03856140375137329, outputs_differ=True
```

### Merged-tree live WebRTC turn probe

Re-ran the live turn probe (`backend/uploads/distill_test/live_webrtc_acceptance.py`,
gitignored) against the merged tree with the paired env config
`WORLDFORGE_DIT_CHECKPOINT=models/checkpoints/dit_hm3d_cd.pt`,
`WORLDFORGE_NUM_INFERENCE_STEPS=4`, `WORLDFORGE_HISTORY_NOISE_STD=0.0`,
`WORLDFORGE_REFINEMENT_SAMPLER=auto`. Key output from
`backend/uploads/distill_test/live_webrtc_acceptance_merged.json`:

```json
{
  "device": "NVIDIA GeForce RTX 4060 Laptop GPU",
  "settings": {
    "checkpoint": "models/checkpoints/dit_hm3d_cd.pt",
    "num_inference_steps": 4,
    "history_noise_std": 0.0,
    "refinement_sampler": "auto"
  },
  "probe": {
    "health": {"status": "ok", "service": "worldforge-backend", "version": "0.1.0"},
    "active_scene_http_status": 200,
    "scene_ready": true,
    "frames_received": 40,
    "ack_accepted": true,
    "initial_pending_seen": true,
    "frame_messages_count": 40,
    "last_frame_metadata": {
      "frame_index": 37,
      "action": "TURN_LEFT",
      "pixel_shape": [512, 512],
      "generated": {
        "label": "generated (DiT hole refinement; unobserved regions synthesized, not ground truth)",
        "filled": true,
        "reason": "refined",
        "pixel_fraction": 0.4766082763671875,
        "latent_fraction": 0.546875,
        "bbox": [0, 0, 389, 512]
      },
      "elapsed_ms": 3432.005,
      "refine_ms": 1133.168,
      "num_inference_steps": 4,
      "sampler": "consistency",
      "seed": 42
    },
    "refined_metadata_contract_ok": true,
    "frame_shape": [512, 512, 3],
    "render_shape": [512, 512, 3],
    "hole_fraction": 0.4766082763671875,
    "observed_mean_abs_diff_vs_render": 3.4699401377996755,
    "geometry_observed_region_sanity_ok": true,
    "json_serializable": true
  },
  "ok": true
}
```

The metadata contract is unchanged from Day 18 (`num_inference_steps=4`,
`sampler=consistency`, `filled=true`, `reason=refined`,
`pixel_fraction=0.4766`, same generated-region label, `seed=42`,
`geometry_observed_region_sanity_ok=true`). Timing and lossy VP8 frame counts
differ from the Day 18 run (`frames_received` `40` vs `30`, `refine_ms`
`1133.168` vs `881.794`, `elapsed_ms` `3432.005` vs `2502.812`,
`observed_mean_abs_diff_vs_render` `3.46994` vs `1.83862`); this remains the
first refined turn after activation, not steady-state latency, so use the warm
production-wired benchmark for latency.

The paired action-stream probe on the same merged tree:

```text
$ python scripts/check_actions.py --video
PASS: acks=100 accepted=100 p50=1.67ms p95=2.25ms max=2.94ms
SCENE: frames=23 resolution=512x512 fps=10.2 action_to_frame_ms(count=3,p50=102.2,p95=115.0,max=115.0) probe_ack_max=6.52ms labels=["no generated region (mask empty; observed geometry preserved)", "unobserved renderer region (refinement pending; observed geometry shown)"]
```

`check_actions.py --video` stops at the first matching frame per probe, so its
labels can be the pending/empty-mask states; refined metadata and the generated
label are verified by the live turn probe above.

### Merged-tree verification and artifact checks

```text
$ python -m pytest backend/tests models/dit/tests -q
236 passed, 1 warning in 44.08s

$ ruff check models backend/app backend/tests
All checks passed!

$ git status --short
(empty)

$ git ls-files models/checkpoints dataset/processed/latents backend/uploads
(empty)

$ git check-ignore -v models/checkpoints/dit_hm3d_cd.pt backend/uploads/distill_test/merged_tree_check_actions.log
.gitignore:26:models/checkpoints/	models/checkpoints/dit_hm3d_cd.pt
.gitignore:31:backend/uploads/	backend/uploads/distill_test/merged_tree_check_actions.log
```

Checkpoint handoff remains open: the official checkpoint stays local and
gitignored and is not committed; scratch probe outputs remain under gitignored
`backend/uploads/distill_test/`. Browser acceptance for the Day 18 capture was
automated-only (headless Chrome 159) and did not record a viewport. The Day 19
frontend acceptance (PR #69, merged `4855892`; gitignored scratch JSON
`omk_day19_browser_acceptance.json`) did record explicit `1280x720`,
`1280x900`, and `1280x1080` viewports, headless Chrome 159, paired metadata
`num_inference_steps=4`, `sampler=consistency`, `seed=42`, zero console
errors/warnings, zero page errors, zero request failures, zero HTTP errors,
zero blockers, `0.0 px` layout shift, label inside the stage frame/viewport
without clipping or overlap, pending then `Generated region · 48% of view` with
detail `generated (DiT hole refinement; unobserved regions synthesized, not
ground truth) · 4 steps · 156.602/260.895/374.444 ms` matching each viewport's
frame metadata, and three screenshots (`omk_day19_1280x720.png`,
`omk_day19_1280x900.png`, `omk_day19_1280x1080.png`) at the requested pixel
dimensions. That acceptance used headless Chrome 159 captures; manual visual QC
was performed on all three screenshots: notice text is legible, the expanded
detail wraps cleanly without clipping or overlap, and no visual regression was
observed. This was not a live headed interactive session.

### Post-merge PR #68 re-verification (RTX 4060, `e549b33`)

Bhargav re-ran the Day 19 checks on the RTX 4060 WSL host after fast-forwarding
to merged `main` `e549b330810e9d4dd6e8343543b17b757dce25360e9369ada15d4fe485bd8ad0`
(PR #68); `git status --short` stayed empty and only the gitignored team-owned
synthetic `backend/uploads/sample/source.png` was uploaded. Host: Python
`3.11.18`, `torch 2.4.1+cu121`, CUDA available, NVIDIA GeForce RTX 4060 Laptop
GPU. Checkpoint identity re-confirmed: `models/checkpoints/dit_hm3d_cd.pt`
`59,237,952` bytes,
SHA256 `bd32c7d6050ab25ebcf7afe3c8b5d07442633eff3340aae17a5c2883522e053c`;
legacy teacher `models/checkpoints/dit_hm3d.pt` `88,881,074` bytes present.

```text
paired config accepted {'checkpoint': 'models/checkpoints/dit_hm3d_cd.pt', 'steps': 4, 'noise': 0.0, 'configured_sampler': 'auto', 'resolved_sampler': 'consistency'}
student + steps=8 + auto  -> RefinementPairingError: mis-paired refinement config: the consistency student requires num_inference_steps=4, got 8
teacher + steps=4 + auto  -> RefinementPairingError: mis-paired refinement config: the legacy DDIM teacher cannot use num_inference_steps=4 (fails the quality gate); use 8 steps
$ python -m pytest backend/tests models/dit/tests -q
243 passed, 1 warning in 44.97s
$ ruff check backend reconstruction
All checks passed!
```

Default DA3 CUDA `POST /api/scenes` on the same host returned HTTP `200` with
the frozen keys `['height', 'scene_id', 'warnings', 'width']`, scene ready
(`triangles 37842`), and wrote `source.png` `2,127,667` B, `depth.npy`
`4,976,960` B, `depth.png` `101,751` B, `normals.png` `172,712` B,
`scene/scene.json` `2,479` B. `python scripts/check_actions.py --video`:

```text
PASS: acks=100 accepted=100 p50=1.74ms p95=2.80ms max=3.42ms
SCENE: frames=22 resolution=512x512 fps=10.2 action_to_frame_ms(count=3,p50=64.4,p95=108.4,max=108.4) probe_ack_max=5.87ms labels=["no generated region (mask empty; observed geometry preserved)", "unobserved renderer region (refinement pending; observed geometry shown)"]
```

Live WebRTC probe (`TURN_LEFT` on a fresh synthetic upload) received refined
metadata: `frame_index=11`, `action=TURN_LEFT`, `pixel_shape=[512,512]`,
`filled=true`, `reason=refined`, `pixel_fraction=0.4766082763671875`,
`elapsed_ms=879.856`, `refine_ms=97.623`, `num_inference_steps=4`,
`sampler=consistency`, `seed=42`,
`observed_mean_abs_diff_vs_render=2.1497308144563325`,
`geometry_observed_region_sanity_ok=true`,
`refined_metadata_contract_ok=true`. Note: `check_actions.py --video` after
closing the last scene viewer fails by design because cleanup deletes the active
scene upload; fresh uploads before each probe passed.

## Day 20 - 2026-12-29 - Full 4060 regression and evidence audit

### Merged tree and host

`Bhargav` was synced with `git fetch origin && git merge origin/main`
(fast-forward from `e549b33` to `4855892`, including PR #69 `9962b00`
`UI: surface refinement steps`). Host: WSL2 Ubuntu 22.04, conda
`worldforge311`, Python `3.11.18`, `torch 2.4.1+cu121`,
`torchvision 0.19.1+cu121`, `transformers 4.57.6`,
`torch.cuda.is_available() = True`, NVIDIA GeForce RTX 4060 Laptop GPU
(`8187 MiB`). Checkpoints re-verified from the merged tree: official student
`models/checkpoints/dit_hm3d_cd.pt`, `59,237,952` bytes, SHA256
`bd32c7d6050ab25ebcf7afe3c8b5d07442633eff3340aae17a5c2883522e053c`;
legacy teacher `models/checkpoints/dit_hm3d.pt`, `88,881,074` bytes, SHA256
`554bd9e975ed1affcc6c569661e6659bfa645e971d48a139cbf965fd76bab9be`.

### Full regression and dataset validation

Commands:

```bash
python -m dataset.validate --manifest dataset/raw/hm3d/manifest.json --root dataset/raw/hm3d
python -m pytest backend/tests models/dit/tests models/vae/tests training/tests -q
```

Output:

```text
OK: 30 episode(s), 1800 frame(s), manifest dataset/raw/hm3d/manifest.json, root dataset/raw/hm3d
294 passed, 2 skipped, 3 warnings in 34.60s
dataset_validate_exit=0
pytest_exit=0
```

The 3 warnings are the existing `pytest_asyncio` loop-scope deprecation
warning and warning-summary entries for Starlette `httpx` deprecation and
unknown `integration` marks in `models/vae/tests`; no failures.

### Merged-tree held-out re-confirmation

Commands (student selected 4-step consistency; teacher 8-step DDIM; seed 42;
recorded minival held-out subset `val`, `ep_1022`-`ep_1030`):

```bash
python -u -m models.dit.eval_hm3d \
  --checkpoint models/checkpoints/dit_hm3d_cd.pt \
  --split val --batch-size 16 --eval-refine-samples 9 \
  --steps 4 --device cuda --seed 42
python -u -m models.dit.eval_hm3d \
  --checkpoint models/checkpoints/dit_hm3d.pt \
  --split val --batch-size 16 --eval-refine-samples 9 \
  --steps 8 --device cuda --seed 42
python -u -m models.dit.rollout_eval \
  --checkpoint models/checkpoints/dit_hm3d_cd.pt \
  --rollout-horizons 30 100 --split val --steps 4 --device cuda --seed 42
python -u -m models.dit.rollout_eval \
  --checkpoint models/checkpoints/dit_hm3d.pt \
  --rollout-horizons 30 100 --split val --steps 8 --device cuda --seed 42
```

All quality and drift numbers matched the official Day 18 values exactly (the
full Day 18 tables above are not re-pasted); real merged-tree output excerpt:

```text
Checkpoint: models/checkpoints/dit_hm3d_cd.pt (step=2000, train_episodes=21)
Held-out split=val: episodes=9, windows=504, device=cuda:0, history_noise_std=0.0
Masked hole refinement (9 samples, hole_fraction=25.00%, steps=4, sampler=consistency): dit_refine_mean=69.51 ms | dit_refine_median=55.59 ms | total_elapsed=5790.89 ms
Full vs VAE-decoded target: PSNR=21.8195 dB | SSIM=0.768787
Hole vs VAE-decoded target: PSNR=16.3473 dB | SSIM=0.337820
Full vs raw HM3D frame:     PSNR=20.4381 dB | SSIM=0.637942
Hole vs raw HM3D frame:     PSNR=16.2068 dB | SSIM=0.324169
Checkpoint: models/checkpoints/dit_hm3d.pt (step=5000, train_episodes=21)
Held-out split=val: episodes=9, windows=504, device=cuda:0, history_noise_std=0.0
Masked hole refinement (9 samples, hole_fraction=25.00%, steps=8, sampler=ddim): dit_refine_mean=92.36 ms | dit_refine_median=93.01 ms | total_elapsed=5948.90 ms
Full vs VAE-decoded target: PSNR=19.2619 dB | SSIM=0.695431
Hole vs VAE-decoded target: PSNR=13.8064 dB | SSIM=0.220720
Full vs raw HM3D frame:     PSNR=18.5917 dB | SSIM=0.584808
Hole vs raw HM3D frame:     PSNR=13.6508 dB | SSIM=0.213507
Split=val (9 eps), start_idx=3, steps=4, sampler=consistency, post_gt_policy=repeat_last, history_noise_std=0.0, seed=42 (45.15s)
[H=30] grounded_steps=30 unsupervised=0 executed_steps=4 | latent_mse=0.478557±0.073141 | drift=0.086535±0.020720
      vs VAE: full=(14.93 dB, 0.2955) | 25%-region=(15.87 dB, 0.3676)
      vs RAW: full=(14.75 dB, 0.2805) | 25%-region=(15.73 dB, 0.3539)
[H=100] grounded_steps=56 unsupervised=44 executed_steps=4 | latent_mse=0.618420±0.148316 | drift=0.156827±0.066466
      vs VAE: full=(13.45 dB, 0.3122) | 25%-region=(14.19 dB, 0.3595)
      vs RAW: full=(13.30 dB, 0.2963) | 25%-region=(14.06 dB, 0.3442)
Split=val (9 eps), start_idx=3, steps=8, sampler=ddim, post_gt_policy=repeat_last, history_noise_std=0.0, seed=42 (76.20s)
[H=30] grounded_steps=30 unsupervised=0 executed_steps=8 | latent_mse=1.845455±0.516533 | drift=1.860918±0.434118
      vs VAE: full=(10.92 dB, 0.0909) | 25%-region=(11.15 dB, 0.1062)
      vs RAW: full=(10.86 dB, 0.0874) | 25%-region=(11.11 dB, 0.1032)
[H=100] grounded_steps=56 unsupervised=44 executed_steps=8 | latent_mse=2.288544±0.409806 | drift=2.958550±0.696026
      vs VAE: full=(9.45 dB, 0.0574) | 25%-region=(9.65 dB, 0.0693)
      vs RAW: full=(9.40 dB, 0.0551) | 25%-region=(9.61 dB, 0.0672)
exit_codes eval_student=0 eval_teacher=0 rollout_student=0 rollout_teacher=0
```

Only wall-clock timing varied from Day 18 (student eval `dit_refine_mean` /
median / total elapsed `69.51 / 55.59 / 5790.89 ms` vs `40.93 / 27.20 /
4926.80 ms`; teacher eval `92.36 / 93.01 / 5948.90 ms`; rollout elapsed
`45.15s` / `76.20s` vs `47.17s` / `65.80s`). 3-step was not re-run because the
code and official checkpoint are unchanged; official 3-step remains evaluated
and not selected (held-out `21.6876 / 0.758805` full and `16.2450 / 0.334647`
hole; production-style `12.4054 / 0.412763` full and `9.3952 / -0.157345`
hole, SSIM clearly worse than the 8-step teacher).

### Live paired-config acceptance on merged main

Paired env config: `WORLDFORGE_DIT_CHECKPOINT=models/checkpoints/dit_hm3d_cd.pt`,
`WORLDFORGE_NUM_INFERENCE_STEPS=4`, `WORLDFORGE_HISTORY_NOISE_STD=0.0`,
`WORLDFORGE_REFINEMENT_SAMPLER=auto`; DA3 depth left on its CUDA default.
Preflight output excerpt (real run, absolute checkpoint path omitted):

```text
python 3.11.18
torch 2.4.1+cu121
cuda_available True
cuda_device NVIDIA GeForce RTX 4060 Laptop GPU
settings_dit_checkpoint models/checkpoints/dit_hm3d_cd.pt
settings_num_inference_steps 4
settings_history_noise_std 0.0
settings_refinement_sampler auto
settings_depth_device cuda
settings_depth_model_id depth-anything/DA3METRIC-LARGE
checkpoint_bytes 59237952
checkpoint_sha256 bd32c7d6050ab25ebcf7afe3c8b5d07442633eff3340aae17a5c2883522e053c
refiner_resolved_device cuda
refiner_num_inference_steps 4
refiner_sampler auto
refiner_resolved_sampler consistency
refiner_history_noise_std 0.0
depth_adapter_type _Da3Adapter
depth_adapter_device cuda
depth_model_param_devices ['cuda:0']
cuda_allocated_mib 1626.1
preflight_exit=0
```

Real upload -> scene check on the same backend (`POST /api/scenes` with
team-owned synthetic `backend/uploads/sample/source.png`, then
`GET /api/scenes/{id}/scene`):

```text
UPLOAD_STATUS 200
UPLOAD_KEYS ['height', 'scene_id', 'warnings', 'width']
UPLOAD_KEYS_EXACT_MATCH True
SCENE_GET_STATUS 200
SCENE_READY True triangles 37842
SCENE_ARTIFACT source.png exists=True bytes=2127667
SCENE_ARTIFACT depth.npy exists=True bytes=4976960
SCENE_ARTIFACT depth.png exists=True bytes=101751
SCENE_ARTIFACT normals.png exists=True bytes=172712
SCENE_ARTIFACT scene/scene.json exists=True bytes=2479
upload_check_exit=0
```

Action probes on the same paired backend:

```text
$ python -m scripts.check_actions
PASS: acks=100 accepted=100 p50=1.54ms p95=1.79ms max=2.03ms
check_actions_exit=0

$ python scripts/check_actions.py --video
PASS: acks=100 accepted=100 p50=1.59ms p95=2.02ms max=3.03ms
SCENE: frames=22 resolution=512x512 fps=10.2 action_to_frame_ms(count=3,p50=87.2,p95=96.1,max=96.1) probe_ack_max=5.66ms labels=["no generated region (mask empty; observed geometry preserved)", "unobserved renderer region (refinement pending; observed geometry shown)"]
check_actions_video_exit=0
```

`check_actions.py --video` stops at the first matching frame per probe, so its
labels are the pending/empty-mask states; the refined metadata and generated
label are verified by a fresh upload + live WebRTC `TURN_LEFT` probe:

```json
{
  "frame_index": 8,
  "action": "TURN_LEFT",
  "generated": {
    "label": "generated (DiT hole refinement; unobserved regions synthesized, not ground truth)",
    "filled": true,
    "reason": "refined",
    "pixel_fraction": 0.4766082763671875,
    "latent_fraction": 0.546875,
    "bbox": [0, 0, 389, 512]
  },
  "elapsed_ms": 555.944,
  "refine_ms": 213.035,
  "num_inference_steps": 4,
  "sampler": "consistency",
  "seed": 42
}
```

Live probe checks all true: `num_inference_steps=4`, `sampler=consistency`,
`filled=true`, `reason=refined`, generated label present,
`seed=42`, `refined_metadata_contract_ok=true`,
`geometry_observed_region_sanity_ok=true`, `initial_pending_seen=true`,
`hole_fraction=0.4766082763671875`,
`observed_mean_abs_diff_vs_render=2.382177876252393`. This is the first
refined turn after activation, not steady-state latency; use the Day 18 warm
production-wired benchmark for latency. Server log for the real uploads shows
DA3 inference at `torch.Size([1, 3, 966, 1288])` and scene build artifacts
written. Depth benchmark was not re-run because the selected DA3 model/code
(PR #60) is unchanged.

### Artifact audit and docs hygiene

```text
$ git status --short
(empty)

$ git ls-files dataset/raw/hm3d dataset/processed/latents models/checkpoints backend/uploads weights docs/team
(empty)

$ git check-ignore -v models/checkpoints/dit_hm3d_cd.pt backend/uploads/distill_test/day20_pytest.log backend/uploads/distill_test/day20_live_webrtc_acceptance.json
.gitignore:26:models/checkpoints/	models/checkpoints/dit_hm3d_cd.pt
.gitignore:31:backend/uploads/	backend/uploads/distill_test/day20_pytest.log
.gitignore:31:backend/uploads/	backend/uploads/distill_test/day20_live_webrtc_acceptance.json
```

Scratch Day 20 logs/JSON/frame remain under gitignored
`backend/uploads/distill_test/`; no checkpoint, upload, latent, raw frame,
weight, or internal team doc is tracked. Earlier metric tables were audited for
checkpoint identity (file/step/SHA256 where applicable), config pairing, and
commands; explicit provenance notes were added to the Day 18 selection-screen,
production-style quality, history-noise, and production-wired latency sections.
Tracked docs contain no internal team-folder or external file-hosting links
and no personal/absolute paths; Day 17's interim 8-step choice appears only as
an explicitly superseded historical note and no obsolete Day 17 pytest count or
distillation-default blocker language remains. Schedule convention is resolved
in `6150302` by the aligned-grid retrain (`--n-timesteps 3`, schedule
`[999, 666, 333, 0]`, official student SHA `bd32c7d6...053c`).

### 4060 selected-path browser matrix (clean `origin/main` `4855892`)

Bhargav ran the Day 20 selected-path browser verification on the RTX 4060 WSL
host against clean `origin/main`
`4855892d7d596479de9684461a28f72b8cb31cb364d9fd0a64dc624591eacd35`
(detached; `git status --short` empty before and after). Host: WSL2 Ubuntu
22.04.5 LTS, conda env `worldforge311`, Python `3.11.18`, `torch 2.4.1+cu121`,
`torchvision 0.19.1+cu121`, `transformers 4.57.6`, CUDA available (`12.1`),
NVIDIA GeForce RTX 4060 Laptop GPU `8188 MiB`; `nvidia-smi` with the backend
loaded reported `560.94` driver, `8188 MiB` total, `6105 MiB` used, `0 %` GPU
utilisation.

Runner env: `WORLDFORGE_DIT_CHECKPOINT=models/checkpoints/dit_hm3d_cd.pt`
(`59,237,952` bytes, SHA256
`bd32c7d6050ab25ebcf7afe3c8b5d07442633eff3340aae17a5c2883522e053c`),
`WORLDFORGE_NUM_INFERENCE_STEPS=4`, `WORLDFORGE_REFINEMENT_SAMPLER=auto`,
`WORLDFORGE_HISTORY_NOISE_STD=0.0`; resolved settings: steps `4`,
sampler `consistency`, history noise `0.0`, depth model
`depth-anything/DA3METRIC-LARGE` on `cuda`, target long side `1280` (no V2
Small or CPU depth overrides). Services: Vite `8.4.2` on `127.0.0.1:5173`,
uvicorn on `0.0.0.0:8000`, `GET /health` `200`
`{"status":"ok","service":"worldforge-backend","version":"0.1.0"}`.
Browser: Chrome `159.0.8154.113`, headless via Playwright. The five approved
licensed demo images were extracted unchanged to gitignored
`backend/uploads/day20_demo/`; dimensions, byte sizes and SHA256 values matched
`IMAGES.txt`.

All 15 runs (5 images x 1280x720 / 1280x900 / 1280x1080) passed: every
`POST /api/scenes` returned `200`, every `/offer` returned `200`, every
`TURN_LEFT` ack was `accepted=true` at `seq=1`, every run had `0` console
errors, warnings, page errors, failed requests and HTTP errors
(`C/W/P/F/H = 0/0/0/0/0`), and every run passed the layout checks. Every upload
returned the same warning: `FOV assumed: no usable EXIF focal length and sensor
width; using ~65° horizontal field of view.` Every refined frame metadata
check passed: `num_inference_steps=4`, `sampler=consistency`, `seed=42`,
`filled=true`, `reason=refined`. `pixel_fraction` was
`0.4733734130859375` for `warehouse_1`, `house_5` and `house_6`,
`0.473297119140625` for `warehouse_2`, and `0.4766082763671875` for `house_7`.

| Image | Viewport | `refine_ms` | `elapsed_ms` | FPS / latency | Layout | Result |
|---|---|---:|---:|---|---|---|
| `warehouse_1_kin4519` | 1280x720 | 381.918 | 914.334 | 10 FPS / 10 ms | pass | PASS |
| `warehouse_1_kin4519` | 1280x900 | 196.676 | 536.642 | 10 FPS / 14 ms | pass | PASS |
| `warehouse_1_kin4519` | 1280x1080 | 209.359 | 577.27 | 10 FPS / 11 ms | pass | PASS |
| `warehouse_2_wollschlager` | 1280x720 | 209.762 | 605.325 | 11 FPS / 11 ms | pass | PASS |
| `warehouse_2_wollschlager` | 1280x900 | 211.792 | 612.772 | 11 FPS / 11 ms | pass | PASS |
| `warehouse_2_wollschlager` | 1280x1080 | 42.268 | 135.769 | 11 FPS / 10 ms | pass | PASS |
| `house_5_ossian_sweet` | 1280x720 | 240.813 | 659.255 | 11 FPS / 17 ms | pass | PASS |
| `house_5_ossian_sweet` | 1280x900 | 203.212 | 593.003 | 11 FPS / 12 ms | pass | PASS |
| `house_5_ossian_sweet` | 1280x1080 | 240.741 | 611.122 | 11 FPS / 10 ms | pass | PASS |
| `house_6_knaut_rhuland` | 1280x720 | 223.364 | 594.471 | 11 FPS / 11 ms | pass | PASS |
| `house_6_knaut_rhuland` | 1280x900 | 223.877 | 588.125 | 11 FPS / 18 ms | pass | PASS |
| `house_6_knaut_rhuland` | 1280x1080 | 132.984 | 356.759 | 10 FPS / 11 ms | pass | PASS |
| `house_7_lvg_living_room` | 1280x720 | 219.374 | 612.858 | 10 FPS / 14 ms | pass | PASS |
| `house_7_lvg_living_room` | 1280x900 | 110.876 | 330.797 | 11 FPS / 14 ms | pass | PASS |
| `house_7_lvg_living_room` | 1280x1080 | 125.754 | 350.761 | 11 FPS / 10 ms | pass | PASS |

Every generated label title was `Generated region · 47% of view` except
`house_7_lvg_living_room` (`Generated region · 48% of view`); every detail was
exactly `generated (DiT hole refinement; unobserved regions synthesized, not
ground truth) · 4 steps · <refine_ms> ms` with the run's `refine_ms` from the
table, matching frame metadata. The pending state was captured in every run:
`Refining unobserved region · 47%/48% of view` with detail `Observed geometry
shown while the fill is generated.` and no steps/ms/sampler text. All 15
layout checks found no horizontal overflow; the generated label, stats overlay
and Reset button were inside `.stage-frame`, with no clipping or overlaps and
a maximum layout shift of `0.0 px`. The label box was `320 x 62.84 px` with a
one-line title and two-line detail at all viewports; every screenshot had the
exact requested pixel dimensions.

QC was **automated-only**: DOM/layout assertions, browser-event capture,
metadata/label verification and screenshots; no manual visual inspection of
rendered pixels was performed. Headless Chrome was used, not an interactive
headed session.

Raw metadata excerpts from the run:

`warehouse_1_kin4519.jpg` at `1280x720`:

```json
{
  "upload_response": {
    "scene_id": "2d2434a5b0a640dfb99cdceebf3c8f95",
    "width": 3840,
    "height": 2571,
    "warnings": [
      "FOV assumed: no usable EXIF focal length and sensor width; using ~65° horizontal field of view."
    ]
  },
  "refined_metadata": {
    "type": "frame",
    "frame_index": 32,
    "action": "TURN_LEFT",
    "action_index": 3,
    "latent_grid": [16, 16],
    "pixel_shape": [512, 512],
    "generated": {
      "label": "generated (DiT hole refinement; unobserved regions synthesized, not ground truth)",
      "filled": true,
      "reason": "refined",
      "pixel_fraction": 0.4733734130859375,
      "latent_fraction": 0.54296875,
      "bbox": [0, 0, 476, 512],
      "latent_cells": 139,
      "detail": null
    },
    "elapsed_ms": 914.334,
    "refine_ms": 381.918,
    "num_inference_steps": 4,
    "sampler": "consistency",
    "seed": 42
  },
  "label_title": "Generated region · 47% of view",
  "label_detail": "generated (DiT hole refinement; unobserved regions synthesized, not ground truth) · 4 steps · 381.918 ms",
  "ack": {"type": "ack", "seq": 1, "server_t": 1798522909410, "accepted": true},
  "stats": "FPS\n10 FPS\nLATENCY\n10 ms\nCONNECTION\nconnected\nACTION\n—\nFRAMES\n462"
}
```

`house_5_ossian_sweet.jpg` at `1280x720`:

```json
{
  "upload_response": {
    "scene_id": "b8875295038b4e8083e4193009afda52",
    "width": 3840,
    "height": 2560,
    "warnings": [
      "FOV assumed: no usable EXIF focal length and sensor width; using ~65° horizontal field of view."
    ]
  },
  "refined_metadata": {
    "type": "frame",
    "frame_index": 31,
    "action": "TURN_LEFT",
    "action_index": 3,
    "latent_grid": [16, 16],
    "pixel_shape": [512, 512],
    "generated": {
      "label": "generated (DiT hole refinement; unobserved regions synthesized, not ground truth)",
      "filled": true,
      "reason": "refined",
      "pixel_fraction": 0.4733734130859375,
      "latent_fraction": 0.54296875,
      "bbox": [0, 0, 476, 512],
      "latent_cells": 139,
      "detail": null
    },
    "elapsed_ms": 659.255,
    "refine_ms": 240.813,
    "num_inference_steps": 4,
    "sampler": "consistency",
    "seed": 42
  },
  "label_title": "Generated region · 47% of view",
  "label_detail": "generated (DiT hole refinement; unobserved regions synthesized, not ground truth) · 4 steps · 240.813 ms",
  "ack": {"type": "ack", "seq": 1, "server_t": 1798522936414, "accepted": true},
  "stats": "FPS\n11 FPS\nLATENCY\n17 ms\nCONNECTION\nconnected\nACTION\n—\nFRAMES\n425"
}
```

Caveats: headless Chrome was used, not an interactive headed browser; all five
images lacked usable EXIF focal length/sensor width, so every upload returned
the `~65°` FOV-assumed warning; `house_7_lvg_living_room` reported `48%`
generated view versus `47%` for the others because of its dimensions/aspect
ratio; `warehouse_2_wollschlager@1280x1080` had an unusually fast refinement
(`42.268 ms`) but was fully valid and consistent; and the backend log showed
unrelated `/v1/models` 404 probes from a non-browser client, while per-run
browser HTTP errors were `0`.

Artifacts on the 4060 host, all gitignored under `backend/uploads/` and not
committed: `backend/uploads/day20_browser/day20_browser_matrix.json`,
`day20_host_facts.json`, `day20_browser_matrix.log`, `day20_backend.log`,
`day20_browser_matrix.py`, and 15 viewport screenshots
`<image>_<viewport>.png`; the five unchanged originals plus `IMAGES.txt` remain
in `backend/uploads/day20_demo/`. Cleanup confirmed: all 15 scenes deleted via
`DELETE /api/scenes/{scene_id}` -> `204` with scene directories removed, browser
contexts closed, backend and Vite stopped (ports `8000` and `5173` closed),
`git status --short` empty, HEAD still `4855892`; PR #70 and prior Day 20
regression artifacts were not modified by this run.

### Local host gate and CPU browser smoke (not 4060 evidence)

Local host: Windows CPU only (`Python 3.13.3`, `torch 2.15.0+cpu`, CUDA
unavailable), Chrome `159.0.8154.113`; branch synced to merged `main`
`4855892`. Official `models/checkpoints/dit_hm3d_cd.pt` and
`models/checkpoints/dit_hm3d.pt` are absent on this host, so the local browser
smoke uses the smoke checkpoint and is not selected-path/CUDA evidence.

#### Local full gate (Windows host, not 4060 evidence)

```text
$ .venv/Scripts/python.exe -m pytest -q
372 passed, 2 skipped, 2 warnings in 172.11s (0:02:52)

$ .venv/Scripts/ruff.exe check backend reconstruction models scripts dataset training
All checks passed!

$ cd frontend && npm test -- --run && npm run build && npx tsc --noEmit
Test Files  12 passed (12)
Tests       184 passed (184)
vite build: dist/index.html 0.60 kB, dist/assets/index-fc6NO5xF.css 9.64 kB, dist/assets/index-BsIaE32y.js 241.86 kB, dist/assets/SceneViewer-BR06fue0.js 617.77 kB, built in 878ms
tsc --noEmit: exit 0, no output

$ .venv/Scripts/python.exe -m scripts.check_week1 --full
CHECK               | STATUS | DETAIL
layout:backend      | PASS   | 4 files
layout:dataset      | PASS   | 4 files
layout:models       | PASS   | 3 files
layout:training     | PASS   | 3 files
layout:frontend     | PASS   | 3 files
layout:scripts      | PASS   | 3 files
layout:requirements | PASS   | 2 files
network:health      | PASS   | 200 status=ok
network:video       | PASS   | 10 frames 640x480 10.3fps
network:action      | PASS   | seq=1 accepted=True
network:frontend    | PASS   | frontend\dist\index.html
data:manifest       | PASS   | valid
data:episodes       | PASS   | 2 episode(s) on disk with >=60 frames
data:latents        | PASS   | ep_0001.npz (60, 4, 16, 16)

14 passed, 0 failed

$ .venv/Scripts/python.exe -m scripts.check_actions
PASS: acks=100 accepted=100 p50=2.33ms p95=2.56ms max=3.32ms
```

#### Local CPU browser smoke (not selected-path evidence)

Backend was started with the explicit CPU fallback and smoke checkpoint:
`WORLDFORGE_DEPTH_MODEL_ID=depth-anything/Depth-Anything-V2-Small-hf`,
`WORLDFORGE_DEPTH_DEVICE=cpu`,
`WORLDFORGE_DIT_CHECKPOINT=models/checkpoints/dit_hm3d_smoke.pt`,
`WORLDFORGE_NUM_INFERENCE_STEPS=8`,
`WORLDFORGE_HISTORY_NOISE_STD=0.0`,
`WORLDFORGE_REFINEMENT_SAMPLER=auto` (`auto` resolves to `ddim` for this
smoke checkpoint). Vite served `frontend/` on `127.0.0.1:5173`; Chrome 159
headless uploaded the synthetic `backend/uploads/sample/source.png` through
the real file input and UI.

Observed flow: `POST /api/scenes` `200`, `POST /offer` `200`, connection
`connected`, `TURN_LEFT` (`seq=1`) ack `accepted`, frame metadata states
`pending` then `generated`. Generated label rendered:
`Generated region · 48% of view` /
`generated (DiT hole refinement; unobserved regions synthesized, not ground truth) · 8 steps · 3219.716 ms`.
Stats overlay showed `10 FPS`, `Latency 15 ms`, `connected`. Console:
`0` errors, `0` warnings, `0` exceptions. Viewport checks at `1280x720`,
`1280x900`, `1280x1080`: no horizontal overflow; generated label, stats
overlay and Reset button inside the stage frame; stage sticky and no
stage/rail overlap; canvas visible. Captures remain local/gitignored under
`backend/uploads/day20_browser/`.

This smoke used the CPU smoke checkpoint at 8 steps (`ddim`) with the explicit
V2 Small CPU depth fallback; it is not evidence for the official consistency
student, `steps=4`, `sampler=consistency`, DA3 CUDA, or 4060 performance. The
selected-path real-browser acceptance recorded for the Day 19 frontend
acceptance (PR #69, merged `4855892`) used headless Chrome 159 at explicit
`1280x720`, `1280x900`, and `1280x1080` viewports with paired student config
(`steps=4`, `sampler=consistency`, noise `0.0`), 0 console/page/network
errors/warnings/blockers, 0.0 px layout shift, shown `4 steps · <ms> ms` detail
matching frame metadata, and manual visual QC of the three screenshots (notice
text legible, expanded detail wraps cleanly without clipping or overlap, no
visual regression); the fresh Day 20 4060 matrix above covers five approved
images across the same three viewports and was automated-only with no manual
visual QC.

### Final measured vs not-measured list

Measured:

- Merged-tree 4060 regression: `294 passed, 2 skipped, 3 warnings` in
  `34.60s`; `dataset.validate` OK `30 episode(s), 1800 frame(s)`; forbidden
  artifact `git ls-files` empty.
- Windows local gate (CPU host, not 4060 evidence): `372 passed, 2 skipped,
  2 warnings`; ruff clean; frontend `12` files / `184` tests, build OK, `tsc`
  exit 0; `check_week1 --full` `14 passed, 0 failed`; `check_actions` PASS;
  local CPU smoke at 8 steps/ddim verified UI plumbing only.
- Official aligned-grid 4-step consistency student (`dit_hm3d_cd.pt`, step
  2000, SHA `bd32c7d6...053c`, `sampler=consistency`, `history_noise_std=0.0`)
  vs 8-step DDIM teacher (`dit_hm3d.pt`, step 5000, `sampler=ddim`, seed 42,
  recorded minival `val` `ep_1022`-`ep_1030`): held-out full `21.8195 dB /
  0.768787` / hole `16.3473 / 0.337820` vs teacher full `19.2619 dB / 0.695431`
  / hole `13.8064 / 0.220720`; re-confirmed identical on merged main.
- Production-style held-out check (real `HoleRefiner`, ~50% right-half hole,
  no real-hole ground truth): student full `11.9645 dB / 0.458313` / hole
  `8.9542 / -0.058434` vs 8-step teacher `10.0963 / 0.448467` / `7.0860 /
  -0.079321`. Hole SSIM is negative for every path; student SSIM is slightly
  better than teacher here, but still negative.
- 30/100-step rollout: student H=30 `0.478557 / 0.086535` and H=100
  `0.618420 / 0.156827` (latent MSE / drift) vs teacher `1.845455 / 1.860918`
  and `2.288544 / 2.958550`; H=100 has the mixed caveat against archived `n4`
  (higher latent MSE/drift and lower full PSNR `13.45` vs `14.56 dB`, higher
  SSIM `0.3122` vs `0.1781`); 56 grounded + 44 unsupervised steps; no
  object-permanence claim.
- `history_noise_std=0.0` kept over `0.05` (no drift benefit); production-wired
  Student/teacher latency benchmark (Day 18); live 4060 paired turn probe and
  `check_actions` / `--video` on merged main; real upload -> scene with
  DA3METRIC-LARGE on CUDA (default `depth_device=cuda`); generated label and
  observed-region preservation verified.
- 3-step consistency was officially evaluated and is not selected; schedule
  convention resolved in `6150302` by aligned-grid retrain; mis-pairing guard
  merged in PR #68.
- Browser evidence: Day 19/PR #69 acceptance (merged `4855892`) recorded
  explicit `1280x720`, `1280x900`, and `1280x1080` viewports on headless Chrome
  159 with automated checks (0 console/page/network errors/warnings/blockers,
  0.0 px layout shift, label detail matching frame metadata) and manual visual
  QC of the three screenshots (notice text legible, expanded detail wraps
  cleanly without clipping or overlap, no visual regression). The fresh Day 20
  15-run matrix on five approved images across the same viewports was
  automated-only (headless Chrome 159), with no manual visual QC; the Day 18
  automated capture viewport was not recorded and had no manual visual QC.

Not measured / rejected:

- Official HM3D `val` was not downloaded; all evidence uses the recorded
  minival held-out subset (`ep_1022`-`ep_1030`).
- Real rendered-hole ground-truth quality was not measured; production-style
  hole SSIM is negative for all paths (no ground-truth real holes).
- Mis-paired configurations are not quality/latency-measured: the
  `RefinementPairingError` guard rejects them; student at `steps=8` is
  unmeasured and teacher at `steps=4` is rejected by the quality gate.
- 1-2-step consistency and 4/3/2-step DDIM fail the quality gate; 3-step
  student rollout (30/100-step) was not measured; rollouts beyond H=100 and
  per-episode breakdown were not printed/measured.
- CPU fallback gate is out of scope (production/testing is RTX 4060 only;
  repo tests use tiny CPU synthetic models); DA3 depth benchmark was not
  re-run because selected model/code is unchanged.
- Manual human browser session, non-Chromium browsers, mobile/touch, and
  perceptual quality of generated holes in the browser were not measured;
  steady-state live end-to-end action RTT in the browser was not measured (use
  production-wired `HoleRefiner` benchmark latency; live turn probe is first
  refined turn).
- Checkpoint handoff/distribution remains open: `dit_hm3d_cd.pt` stays local
  and gitignored, never committed; the tracked training script plus recorded
  SHA256/metadata is the reproduce path.

## Day 21 - 2026-12-30 - Final data and evidence audit

### Audit result

- Audited the Day 15-20 numbers, commands, checkpoint identities (file/step/SHA
  where recorded), host/date context, and not-measured lists. The authoritative
  selected path is the aligned-grid 4-step consistency student at the top of
  this file; 3-step is evaluated and not selected; the 8-step DDIM teacher is
  the fallback; the archived mismatched n4 checkpoint is not selected.
- Corrected the browser QC wording in the Day 18/19/20 entries: the Day 19
  frontend acceptance (PR #69, merged `4855892`) used headless Chrome 159 with
  explicit viewport facts (`1280x720`, `1280x900`, `1280x1080`) from gitignored
  scratch JSON `omk_day19_browser_acceptance.json` plus manual visual QC of the
  three screenshots; it was not a live headed session. The Day 18 capture
  viewport was not recorded and had no manual visual QC; the Day 20 15-run
  matrix was automated-only with no manual visual QC.
- Removed stale Day 17 interim-selection, obsolete pytest-count, and
  distillation-default blocker wording; the Day 17 interim 8-step path is
  explicitly marked superseded.
- Added missing provenance: teacher SHA256 cross-references on Day 15/16, depth
  re-test commands/artifacts and the strict-script `KEEP_V2` vs team
  `DA3METRIC-LARGE` decision note, history-noise commands/log names, live
  WebRTC command, and scratch selection-screen checkpoint provenance.
- Consistency evidence is complete and matches the recorded raw logs/JSON:
  official student `21.8195 / 0.768787` full and `16.3473 / 0.337820` hole vs
  teacher `19.2619 / 0.695431`, `13.8064 / 0.220720`; production-style
  `11.9645 / 0.458313`, `8.9542 / -0.058434` vs teacher `10.0963 / 0.448467`,
  `7.0860 / -0.079321`; negative hole SSIM for all paths and no real-hole GT;
  3-step `21.6876 / 0.758805`, `16.2450 / 0.334647` held-out and
  `12.4054 / 0.412763`, `9.3952 / -0.157345` production-style, not selected;
  production-wired latency `36.85 / 101.68 / 114.76 ms` vs
  `58.28 / 120.70 / 132.78 ms` (~1.15-1.4x across runs, not 2x); rollout
  `0.478557 / 0.086535`, `0.618420 / 0.156827` vs `1.845455 / 1.860918`,
  `2.288544 / 2.958550` with the H=100 mixed caveat; `history_noise_std=0.0`
  kept over `0.05`; schedule convention resolved in `6150302`.
- Cross-doc audit (mismatches reported to owners, not edited here):
  `docs/models/DIT.md` and `frontend/README.md` match the accepted PR #69
  record: they describe manual visual QC of the three screenshots (headless
  captures, not a live headed session). `README.md` remains Week 2-oriented for
  depth defaults (V2 Small/CPU), old test counts, and performance/summary rows,
  with only a brief Week 3 consistency note. `docs/week3/REPORT.md` was not
  present at audit.
- Day 20 frontend handoff check: `origin/Omkarnadh` at `a805bf8` is already an
  ancestor of `origin/main` `3bd4a2f` (PR #73 merged); Omkarnadh's commits
  `8d458d9` and `a805bf8` changed only `frontend/README.md` (no frontend source
  files changed, so frontend tests/build/tsc and a fresh browser run were not
  required by the docs-only handoff path). `git diff --check` was clean.
  `frontend/README.md` records the accepted PR #69 manual visual QC, consistent
  with this audit; the root `README.md` Week 2-oriented mismatch was reported to
  its owner and Vinesh rather than edited here.
- `docs/dataset/HM3D_STATS.md` reviewed: it already states `val` is the
  held-out scene subset of the recorded 10 minival scenes and official HM3D
  `val` was not downloaded; no factual correction was needed and no diff was
  made. `dataset/metadata/hm3d_split.json` is unchanged (`git diff` empty).
- No forbidden artifacts are tracked; only this documentation file is modified.

### Verification (local Windows audit host, 2026-12-30)

```text
$ python --version
Python 3.11.9

$ ruff --version
ruff 0.17.7

$ python -m pytest dataset/tests -q
........................................................................ [ 92%]
......                                                                   [100%]
78 passed in 2.42s

$ ruff check dataset scripts
All checks passed!

$ python -m dataset.validate --manifest dataset/raw/hm3d/manifest.json --root dataset/raw/hm3d
OK: 30 episode(s), 1800 frame(s), manifest dataset\raw\hm3d\manifest.json, root dataset\raw\hm3d

$ python -m dataset.validate --manifest dataset/manifest.json --root dataset/raw
OK: 2 episode(s), 120 frame(s), manifest dataset\manifest.json, root dataset\raw

$ git ls-files dataset/raw/hm3d dataset/processed/latents models/checkpoints backend/uploads weights docs/team
(empty)

$ git status --short
 M docs/week3/EVALUATION.md
```

Day 20 frontend docs-only handoff:

```text
$ git merge-base --is-ancestor origin/Omkarnadh HEAD
ancestor_exit=0

$ git diff --name-status 9962b00..origin/Omkarnadh -- frontend ':!frontend/README.md'
(empty; only docs changed)

$ git diff --check
diff_check_exit=0

$ git diff -- docs/dataset/HM3D_STATS.md dataset/metadata/hm3d_split.json
(empty; unchanged)
```
