# Week 4 Evaluation Evidence

Committed evidence log for Week 4 measured runs.

## Day 22 - 2026-12-31 - RTX 4060 renderer baseline

This records the Day 22 host/version/checkpoint verification and the first
real renderer baseline for `SceneGeometry.render` + `pixel_hole_mask` at
`512x512`, `768x768`, and `1024x1024` on the RTX 4060 WSL2 host. The renderer
is NumPy CPU code; the RTX 4060 GPU is not used by the renderer. No local
Windows CPU numbers are included here.

### Host and device

```text
Linux 6.18.58.1-microsoft-standard-WSL2 x86_64
PRETTY_NAME="Ubuntu 22.04.5 LTS"
VERSION_ID="22.04"
NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB, 560.94
13th Gen Intel(R) Core(TM) i7-13620H; 16 CPU(s), 8 core(s), 2 threads/core
python=3.11.18
torch=2.4.1+cu121
torchvision=0.19.1+cu121
transformers=4.57.6
cuda_available=True
cuda_version=12.1
device_name=NVIDIA GeForce RTX 4060 Laptop GPU
device_total_memory_bytes=8585216000
device_total_memory_mib=8187.5
numpy=1.26.4
```

Environment: WSL2 Ubuntu 22.04.5, conda environment `worldforge311`,
`/opt/miniconda3/envs/worldforge311/bin/python`.

### Checkpoint identity and paired config (authoritative)

| Item | Identity / status |
|---|---|
| **Official consistency student** | Local gitignored `models/checkpoints/dit_hm3d_cd.pt`; `59,237,952` bytes; SHA256 `bd32c7d6050ab25ebcf7afe3c8b5d07442633eff3340aae17a5c2883522e053c`; loaded via `load_checkpoint(..., device="cuda")` on `cuda:0`; `step=2000`, `seed=42`, `sampler=consistency`, `sigma_data=0.7`, `n_timesteps=3`, `schedule=[999, 666, 333, 0]`, `final_loss=0.363046795129776`, `train_s=440.196080742`, `episodes_count=21` |
| **Paired inference settings** | `WORLDFORGE_DIT_CHECKPOINT=models/checkpoints/dit_hm3d_cd.pt`, `WORLDFORGE_NUM_INFERENCE_STEPS=4`, `WORLDFORGE_HISTORY_NOISE_STD=0.0`, `WORLDFORGE_REFINEMENT_SAMPLER=auto` (resolves to `consistency`); accepted by the backend pairing check |
| **Teacher fallback** | Local gitignored `models/checkpoints/dit_hm3d.pt`; `88,881,074` bytes; SHA256 `554bd9e975ed1affcc6c569661e6659bfa645e971d48a139cbf965fd76bab9be`; loaded on `cuda:0`; `step=5000`, `seed=42`, resolved sampler `ddim`; paired with `steps=8`, `history_noise_std=0.0`, `sampler=auto` |
| **Rejected mis-pairings** | Student + `steps=8` + `auto` rejected with `RefinementPairingError: mis-paired refinement config: the consistency student requires num_inference_steps=4, got 8`; teacher + `steps=4` + `auto` rejected with `RefinementPairingError: mis-paired refinement config: the legacy DDIM teacher cannot use num_inference_steps=4 (fails the quality gate); use 8 steps` |
| **Artifact policy** | Both checkpoints remain local under gitignored `models/checkpoints/` and are never committed. Scratch benchmark scripts/logs remain under gitignored `backend/uploads/week4_render_bench/`. |

### Scene identity

Team-owned synthetic scene copied into gitignored
`backend/uploads/week4_render_bench/scene/` (no personal photo; never
committed). The preserved `source.png` is the team-owned synthetic image
(`2,127,667` bytes, SHA256
`cc134319777671a8efb9d9a4b4e1a402b815ee09f29d2f00d69fa78ac9f78be3`).

```text
representation=layered_mesh ready=true
vertices=19200 grid=[160, 120] layers=6 triangles=37842
vertical_fov_degrees=51.077193
scene.json bytes=2479 sha256=0d70bd1cbefbbd0544a85ec1d2e0257b7bc2b4e78760ddae4b4e1224c77ad1c1
mesh.bin bytes=1068504 sha256=6f70a154b38f7dad5005ea2d5d723cb61e37898587bb1db00ed2a595b265840b
texture.png bytes=262744 sha256=30a37f5e53cf00e551bd2cc7357c07ca1995aa3f830f9413bc787c1f17de93c3
scene.gltf bytes=2240 sha256=30c100855ba3445ca39d05227fa92db7f21e5951ef536a262eae29d0c8079dc2
```

### Exact commands

Run from the repository root inside WSL2 Ubuntu 22.04 with the
`worldforge311` conda environment active. Temporary benchmark/probe scripts
are local only, gitignored, and not committed.

```bash
source /opt/miniconda3/etc/profile.d/conda.sh && conda activate worldforge311
python backend/uploads/week4_render_bench/probe_checkpoint.py | tee backend/uploads/week4_render_bench/host_checkpoint_probe.log
python backend/uploads/week4_render_bench/bench_render.py --scene-dir backend/uploads/week4_render_bench/scene --sizes 512,768,1024 --warmup 3 --rounds 5 | tee backend/uploads/week4_render_bench/render_baseline.log
python -m dataset.validate --manifest dataset/raw/hm3d/manifest.json --root dataset/raw/hm3d
```

The renderer benchmark uses 12 fixed poses spanning the hold pose, forward
steps, turns, lateral offsets, and a 180-degree turn. Each resolution runs 3
untimed warm-up frames, then 5 rounds x 12 poses = 60 timed frames. Each timed
frame measures `SceneGeometry.render(pose, size, size)` followed by
`pixel_hole_mask(frame)` with `time.perf_counter_ns`. Percentiles are
`numpy.percentile` linear interpolation.

### Verbatim checkpoint/config probe output

```text
python=3.11.18
torch=2.4.1+cu121
torchvision=0.19.1+cu121
transformers=4.57.6
cuda_available=True
cuda_version=12.1
device_name=NVIDIA GeForce RTX 4060 Laptop GPU
device_total_memory_bytes=8585216000
device_total_memory_mib=8187.5
student_checkpoint=models/checkpoints/dit_hm3d_cd.pt
student_exists=True
student_bytes=59237952
student_sha256=bd32c7d6050ab25ebcf7afe3c8b5d07442633eff3340aae17a5c2883522e053c
teacher_checkpoint=models/checkpoints/dit_hm3d.pt
teacher_exists=True
teacher_bytes=88881074
teacher_sha256=554bd9e975ed1affcc6c569661e6659bfa645e971d48a139cbf965fd76bab9be
student_device=cuda:0
teacher_device=cuda:0
checkpoint_step=2000
checkpoint_seed=42
sampler=consistency
sigma_data=0.7
n_timesteps=3
schedule=[999, 666, 333, 0]
final_loss=0.363046795129776
train_s=440.196080742
episodes_count=21
model_refinement_sampler=consistency
model_consistency_sigma_data=0.7
teacher_checkpoint=models/checkpoints/dit_hm3d.pt
teacher_step=5000
teacher_seed=42
teacher_sampler=ddim
teacher_sigma_data=0.7
teacher_n_timesteps=None
teacher_schedule=None
teacher_model_refinement_sampler=ddim
paired config accepted {'checkpoint': 'models/checkpoints/dit_hm3d_cd.pt', 'steps': 4, 'noise': 0.0, 'configured_sampler': 'auto', 'resolved_sampler': 'consistency'}
student + steps=8 + auto -> RefinementPairingError: mis-paired refinement config: the consistency student requires num_inference_steps=4, got 8
teacher + steps=4 + auto -> RefinementPairingError: mis-paired refinement config: the legacy DDIM teacher cannot use num_inference_steps=4 (fails the quality gate); use 8 steps
teacher fallback config accepted {'checkpoint': 'models/checkpoints/dit_hm3d.pt', 'steps': 8, 'noise': 0.0, 'configured_sampler': 'auto', 'resolved_sampler': 'ddim'}
```

### Verbatim renderer baseline output

```text
python=3.11.18 numpy=1.26.4
scene=vertices=19200 grid=(160, 120) vertical_fov_degrees=51.077193 layers=6 triangles=37842 source_sha256=cc134319777671a8efb9d9a4b4e1a402b815ee09f29d2f00d69fa78ac9f78be3
poses=12 warmup_iters=3 rounds=5
size=512x512 frames=60 render_p50_ms=20.288 render_p95_ms=26.698 mask_p50_ms=5.7935 mask_p95_ms=7.2352 total_p50_ms=26.117 total_p95_ms=32.888 total_min_ms=10.912 total_max_ms=34.630 hole_fraction_min=0.000000 hole_fraction_max=1.000000
first_round_pose_frame_sha256=58157cfc7fcc6350f3c39e7ecfbd35b76e3cd9e24fe75db901fd165e35a9b981
size=768x768 frames=60 render_p50_ms=37.109 render_p95_ms=60.817 mask_p50_ms=12.9058 mask_p95_ms=15.2093 total_p50_ms=49.642 total_p95_ms=73.120 total_min_ms=19.986 total_max_ms=75.457 hole_fraction_min=0.000000 hole_fraction_max=1.000000
first_round_pose_frame_sha256=aef237e90c7ea642f66669f6c8669da1c035e50b4a13c6f484c0ab5a8c67b6c5
size=1024x1024 frames=60 render_p50_ms=62.991 render_p95_ms=102.196 mask_p50_ms=23.4377 mask_p95_ms=28.1376 total_p50_ms=85.790 total_p95_ms=129.734 total_min_ms=34.908 total_max_ms=146.026 hole_fraction_min=0.000000 hole_fraction_max=1.000000
first_round_pose_frame_sha256=ae9aa441c364a9ee751f3281386e5aded62c1a8bfc260dcbb723f2c5686eee21
```

### Renderer baseline table (RTX 4060 host, CPU NumPy renderer)

| Resolution | Frames | `render` p50 ms | `render` p95 ms | `pixel_hole_mask` p50 ms | `pixel_hole_mask` p95 ms | `render` + mask p50 ms | `render` + mask p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 512x512 | 60 | 20.288 | 26.698 | 5.7935 | 7.2352 | 26.117 | 32.888 |
| 768x768 | 60 | 37.109 | 60.817 | 12.9058 | 15.2093 | 49.642 | 73.120 |
| 1024x1024 | 60 | 62.991 | 102.196 | 23.4377 | 28.1376 | 85.790 | 129.734 |

Scene: `19200` vertices, grid `(160, 120)`, layered mesh, `6` layers,
`37842` triangles, vertical FOV `51.077193` degrees. All three resolutions
include 3 warm-up frames per resolution before the 60 measured frames; total
measured frames = 180.

### Dataset validation

```text
OK: 30 episode(s), 1800 frame(s), manifest dataset/raw/hm3d/manifest.json, root dataset/raw/hm3d
```

### Artifact checks

```text
$ git check-ignore -v models/checkpoints/dit_hm3d_cd.pt backend/uploads/week4_render_bench/bench_render.py backend/uploads/week4_render_bench/render_baseline.log
.gitignore:26:models/checkpoints/	models/checkpoints/dit_hm3d_cd.pt
.gitignore:31:backend/uploads/	backend/uploads/week4_render_bench/bench_render.py
.gitignore:31:backend/uploads/	backend/uploads/week4_render_bench/render_baseline.log

$ git ls-files dataset/processed/latents models/checkpoints backend/uploads
(empty)

$ git status --short --untracked-files=all
?? docs/week4/EVALUATION.md
```

### Not measured yet

Rust renderer extension (not built yet), GPU-accelerated rendering, live
sweep/Agent API rollout, browser/WebRTC integration on this baseline, and
refinement latency on top of these renderer timings.
