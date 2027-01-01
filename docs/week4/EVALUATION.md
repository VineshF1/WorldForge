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

## Day 23 - 2027-01-01 - Headless Agent API scripted rollout

### Tree, host, checkpoint, and pairing

`Bhargav` was fast-forwarded from `9ad0775` to `origin/main`
`1401d254050fb151b990f1b8a498b90172c2446efececbab9fe45764f1268bd7`
(merge of PR #79) which contains Vinesh's Agent API PR #76 head `2124b9b`
(`Feat: scaffold agent api and rust crate`, merge `aaa62cdf`). The tracked
`scripts/check_agent_api.py` script named in the Day 23 task is absent from
this tree and from all remote branches at sync time: running
`python -m scripts.check_agent_api` exits with
`No module named scripts.check_agent_api`. That missing script is reported to
Vinesh in the Week 4 PR for this run; no tracked code was edited here. The
rollout below therefore drives the
merged `backend.app.agent_api.WorldForgeEnv` directly from a temporary
gitignored harness, `backend/uploads/week4_render_bench/agent_rollout.py`,
which is not committed.

Headless import was re-checked with `fastapi`, `aiortc`, `av`, and `uvicorn`
blocked by a `sys.meta_path` guard and no server/browser running:

```text
WorldForgeEnv=backend.app.agent_api.WorldForgeEnv
server_browser_modules_loaded=none
headless-import-ok
```

Host: WSL2 Ubuntu 22.04.5 LTS (`Linux 6.18.58.1-microsoft-standard-WSL2
x86_64`), NVIDIA GeForce RTX 4060 Laptop GPU (`8188 MiB`, driver `560.94`),
conda environment `worldforge311`, Python `3.11.18`, `torch 2.4.1+cu121`,
`torchvision 0.19.1+cu121`, `transformers 4.57.6`, `numpy 1.26.4`.
`gymnasium 1.4.0` was missing from the pre-existing conda environment even
though it is in `requirements/base.txt`; it was installed into `worldforge311`
for this run and recorded here.

Checkpoint identity re-verified on this host: local gitignored
`models/checkpoints/dit_hm3d_cd.pt`, `59,237,952` bytes, SHA256
`bd32c7d6050ab25ebcf7afe3c8b5d07442633eff3340aae17a5c2883522e053c`,
`step=2000`, `seed=42`, `sampler=consistency`, `sigma_data=0.7`,
`n_timesteps=3`, `schedule=[999, 666, 333, 0]`. Paired env:
`WORLDFORGE_DIT_CHECKPOINT=models/checkpoints/dit_hm3d_cd.pt`,
`WORLDFORGE_NUM_INFERENCE_STEPS=4`, `WORLDFORGE_HISTORY_NOISE_STD=0.0`,
`WORLDFORGE_REFINEMENT_SAMPLER=auto` (resolves to `consistency` after model
load). No student+8 or teacher+4 pairing was used.

Scene: gitignored team-owned synthetic fixture
`backend/uploads/week4_render_bench/agent_uploads/rollout_synthetic/scene`
(copy of the same `19200`-vertex, `(160, 120)` grid synthetic scene used on
Day 22; no user photos; never committed).

### Exact commands

Run from the repository root in WSL2 Ubuntu 22.04 with `worldforge311` active:

```bash
source /opt/miniconda3/etc/profile.d/conda.sh && conda activate worldforge311
python -m scripts.check_agent_api
python backend/uploads/week4_render_bench/agent_import_probe.py
WORLDFORGE_DIT_CHECKPOINT=models/checkpoints/dit_hm3d_cd.pt \
WORLDFORGE_NUM_INFERENCE_STEPS=4 \
WORLDFORGE_HISTORY_NOISE_STD=0.0 \
WORLDFORGE_REFINEMENT_SAMPLER=auto \
python backend/uploads/week4_render_bench/agent_rollout.py --mode both --device auto \
  | tee backend/uploads/week4_render_bench/agent_rollout_4060.log
```

The temporary harness resets the env at seed `42`, runs the fixed action
sequence `[1, 3, 1, 5, 0, 7, 4, 2, 6]` (`MOVE_FORWARD`, `TURN_LEFT`,
`MOVE_FORWARD`, `PICK_OBJECT`, `NONE`, `RESET`, `TURN_RIGHT`,
`MOVE_BACKWARD`, `STOP`) twice per mode at `512x512` with `max_steps=60`, and
runs a `max_steps=3` truncation probe. Stable-info and frame-byte determinism
ignore only `elapsed_ms` and `refine_ms`.

### Verbatim RTX 4060 scripted rollout output (paired student, both modes)

```text
python=3.11.18 numpy=1.26.4 torch=2.4.1+cu121 transformers=4.57.6 gymnasium=1.4.0
requested_device=auto torch_cuda_available=True cuda_version=12.1
device_name=NVIDIA GeForce RTX 4060 Laptop GPU device_total_memory_mib=8187.5
settings: checkpoint=models/checkpoints/dit_hm3d_cd.pt num_inference_steps=4 history_noise_std=0.0 refinement_sampler=auto
checkpoint_bytes=59237952 checkpoint_sha256=bd32c7d6050ab25ebcf7afe3c8b5d07442633eff3340aae17a5c2883522e053c
uploads_dir=backend/uploads/week4_render_bench/agent_uploads scene_id=rollout_synthetic
action_sequence=[1, 3, 1, 5, 0, 7, 4, 2, 6] (MOVE_FORWARD, TURN_LEFT, MOVE_FORWARD, PICK_OBJECT, NONE, RESET, TURN_RIGHT, MOVE_BACKWARD, STOP)
seed=42 width=512 height=512 max_steps=60 repeat=2
=== mode=refined refine=True ===
run=1
  frame=0 action=RESET action_index=7 step=0 pose={"x": 0.0, "y": 0.0, "yaw": 0.0, "z": 0.0} reward=reset terminated=reset truncated=reset label=None generated_label='no generated region (mask empty; observed geometry preserved)' filled=False reason=mask_empty pixel_fraction=0.000000 latent_fraction=0.000000 bbox=None num_inference_steps=4 sampler=ddim seed=42 refine=True refine_ms=None elapsed_ms=24.606 imagined_picks=0 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=b1402da70fa23e6d1678f26e7d9c8048501145a6268e0dfe6e030352b12d45e0
  frame=1 action=MOVE_FORWARD action_index=1 step=1 pose={"x": 0.0, "y": 0.0, "yaw": 0.0, "z": -0.25} reward=0.0 terminated=False truncated=False label=None generated_label='no generated region (mask empty; observed geometry preserved)' filled=False reason=mask_empty pixel_fraction=0.000000 latent_fraction=0.000000 bbox=None num_inference_steps=4 sampler=ddim seed=42 refine=True refine_ms=None elapsed_ms=24.108 imagined_picks=0 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=70739f1a0a1b02d502c809732a56d1ee9845db533a2c492a0489d16e2564b5e5
  frame=2 action=TURN_LEFT action_index=3 step=2 pose={"x": 0.0, "y": 0.0, "yaw": 30.0, "z": -0.25} reward=0.0 terminated=False truncated=False label=None generated_label='generated (DiT hole refinement; unobserved regions synthesized, not ground truth)' filled=True reason=refined pixel_fraction=0.339710 latent_fraction=0.386719 bbox=[0, 0, 261, 512] num_inference_steps=4 sampler=consistency seed=42 refine=True refine_ms=459.8 elapsed_ms=9958.233 imagined_picks=0 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=74f11a18babe8bb564f3ed9315b303f513f40e3de354d510a690f4d54e4fb78a
  frame=3 action=MOVE_FORWARD action_index=1 step=3 pose={"x": -0.12499999999999999, "y": 0.0, "yaw": 30.0, "z": -0.4665063509461097} reward=0.0 terminated=False truncated=False label=None generated_label='generated (DiT hole refinement; unobserved regions synthesized, not ground truth)' filled=True reason=refined pixel_fraction=0.301067 latent_fraction=0.312500 bbox=[0, 0, 159, 512] num_inference_steps=4 sampler=consistency seed=42 refine=True refine_ms=34.335 elapsed_ms=122.529 imagined_picks=0 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=fa869d3960ab91a40c2ac36b2e9142fdecf0d8dcaceb10a5cb6f7cc21eba4a14
  frame=4 action=PICK_OBJECT action_index=5 step=4 pose={"x": -0.12499999999999999, "y": 0.0, "yaw": 30.0, "z": -0.4665063509461097} reward=0.0 terminated=False truncated=False label='PICK_OBJECT (imagined; no object state persisted)' generated_label='generated (DiT hole refinement; unobserved regions synthesized, not ground truth)' filled=True reason=refined pixel_fraction=0.301067 latent_fraction=0.312500 bbox=[0, 0, 159, 512] num_inference_steps=4 sampler=consistency seed=42 refine=True refine_ms=45.569 elapsed_ms=114.611 imagined_picks=1 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=9db10355808fb9ec0f519240ab6be772b33280613f8cb8b7de6fa04d610667ed
  frame=5 action=NONE action_index=0 step=5 pose={"x": -0.12499999999999999, "y": 0.0, "yaw": 30.0, "z": -0.4665063509461097} reward=0.0 terminated=False truncated=False label=None generated_label='generated (DiT hole refinement; unobserved regions synthesized, not ground truth)' filled=True reason=refined pixel_fraction=0.301067 latent_fraction=0.312500 bbox=[0, 0, 159, 512] num_inference_steps=4 sampler=consistency seed=42 refine=True refine_ms=32.401 elapsed_ms=102.383 imagined_picks=1 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=ea2acbd523a8db4592d39871516904b32835cde45dfcad83547e41cbd944323d
  frame=6 action=RESET action_index=7 step=6 pose={"x": 0.0, "y": 0.0, "yaw": 0.0, "z": 0.0} reward=0.0 terminated=False truncated=False label=None generated_label='no generated region (mask empty; observed geometry preserved)' filled=False reason=mask_empty pixel_fraction=0.000000 latent_fraction=0.000000 bbox=None num_inference_steps=4 sampler=consistency seed=42 refine=True refine_ms=None elapsed_ms=23.498 imagined_picks=1 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=b1402da70fa23e6d1678f26e7d9c8048501145a6268e0dfe6e030352b12d45e0
  frame=7 action=TURN_RIGHT action_index=4 step=7 pose={"x": 0.0, "y": 0.0, "yaw": -30.0, "z": 0.0} reward=0.0 terminated=False truncated=False label=None generated_label='generated (DiT hole refinement; unobserved regions synthesized, not ground truth)' filled=True reason=refined pixel_fraction=0.476608 latent_fraction=0.546875 bbox=[123, 0, 512, 512] num_inference_steps=4 sampler=consistency seed=42 refine=True refine_ms=31.496 elapsed_ms=93.391 imagined_picks=1 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=4eeb54d858160ce4423f1c0ae08eae7db5fff4d12c159bed9608a2a1fb66114c
  frame=8 action=MOVE_BACKWARD action_index=2 step=8 pose={"x": -0.12499999999999999, "y": 0.0, "yaw": -30.0, "z": 0.21650635094610968} reward=0.0 terminated=False truncated=False label=None generated_label='generated (DiT hole refinement; unobserved regions synthesized, not ground truth)' filled=True reason=refined pixel_fraction=0.522224 latent_fraction=0.593750 bbox=[0, 0, 512, 512] num_inference_steps=4 sampler=consistency seed=42 refine=True refine_ms=30.135 elapsed_ms=95.002 imagined_picks=1 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=a2e0dbb9db92fb6a49d61a715ad929a279d8ab765d6a1bcee4085db56967f758
  frame=9 action=STOP action_index=6 step=9 pose={"x": -0.12499999999999999, "y": 0.0, "yaw": -30.0, "z": 0.21650635094610968} reward=0.0 terminated=True truncated=False label=None generated_label='generated (DiT hole refinement; unobserved regions synthesized, not ground truth)' filled=True reason=refined pixel_fraction=0.522224 latent_fraction=0.593750 bbox=[0, 0, 512, 512] num_inference_steps=4 sampler=consistency seed=42 refine=True refine_ms=34.065 elapsed_ms=107.464 imagined_picks=1 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=2bfa82369c7afe44563fcbba068bdf67615787516ca31de1cb595a25973e3d43
run1_timing: total_elapsed_ms=10675.823 refine_ms=[None, None, 459.8, 34.335, 45.569, 32.401, None, 31.496, 30.135, 34.065] elapsed_ms=[24.606, 24.108, 9958.233, 122.529, 114.611, 102.383, 23.498, 93.391, 95.002, 107.464]
run1_all_frames_sha256=e8dcb687329ac73494894b82265c843dcac181f4fd82afc09dae1dfb9a44b039
run1_resolved_device=cuda
run1_refiner_config={"checkpoint_path": "models/checkpoints/dit_hm3d_cd.pt", "history_noise_std": 0.0, "num_inference_steps": 4, "sampler_configured": "auto", "seed": 42}
run2_all_frames_sha256=e8dcb687329ac73494894b82265c843dcac181f4fd82afc09dae1dfb9a44b039
run2_timing: total_elapsed_ms=858.225 refine_ms=[None, None, 30.385, 31.121, 42.118, 37.368, None, 32.843, 32.196, 30.726] elapsed_ms=[32.522, 21.47, 110.168, 104.583, 142.566, 111.512, 21.771, 102.683, 101.91, 99.414]
run2_resolved_device=cuda
determinism: runs=2 frames=10 identical_frame_bytes=True identical_frame_hashes=True identical_stable_info=True identical_flags=True stable_ignored_fields=elapsed_ms,refine_ms
stop_check: last_action=STOP terminated=True truncated=False
truncation_probe: max_steps=3 action_sequence=[0, 0, 0]
  frame=0 action=RESET frame_index=0 pose={"x": 0.0, "y": 0.0, "yaw": 0.0, "z": 0.0} obs_shape=(512, 512, 3) obs_dtype=uint8
  step=1 action=NONE frame_index=1 pose={"x": 0.0, "y": 0.0, "yaw": 0.0, "z": 0.0} reward=0.0 terminated=False truncated=False obs_shape=(512, 512, 3) obs_dtype=uint8
  step=2 action=NONE frame_index=2 pose={"x": 0.0, "y": 0.0, "yaw": 0.0, "z": 0.0} reward=0.0 terminated=False truncated=False obs_shape=(512, 512, 3) obs_dtype=uint8
  step=3 action=NONE frame_index=3 pose={"x": 0.0, "y": 0.0, "yaw": 0.0, "z": 0.0} reward=0.0 terminated=False truncated=True obs_shape=(512, 512, 3) obs_dtype=uint8
=== mode=observed-only refine=False ===
run=1
  frame=0 action=RESET action_index=7 step=0 pose={"x": 0.0, "y": 0.0, "yaw": 0.0, "z": 0.0} reward=reset terminated=reset truncated=reset label=None generated_label='observed geometry only (refinement disabled; no generated pixels)' filled=False reason=observed_only pixel_fraction=0.000000 latent_fraction=0.000000 bbox=None num_inference_steps=None sampler=None seed=42 refine=False refine_ms=None elapsed_ms=22.891 imagined_picks=0 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=b1402da70fa23e6d1678f26e7d9c8048501145a6268e0dfe6e030352b12d45e0
  frame=1 action=MOVE_FORWARD action_index=1 step=1 pose={"x": 0.0, "y": 0.0, "yaw": 0.0, "z": -0.25} reward=0.0 terminated=False truncated=False label=None generated_label='observed geometry only (refinement disabled; no generated pixels)' filled=False reason=observed_only pixel_fraction=0.000000 latent_fraction=0.000000 bbox=None num_inference_steps=None sampler=None seed=42 refine=False refine_ms=None elapsed_ms=22.573 imagined_picks=0 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=70739f1a0a1b02d502c809732a56d1ee9845db533a2c492a0489d16e2564b5e5
  frame=2 action=TURN_LEFT action_index=3 step=2 pose={"x": 0.0, "y": 0.0, "yaw": 30.0, "z": -0.25} reward=0.0 terminated=False truncated=False label=None generated_label='observed geometry only (refinement disabled; no generated pixels)' filled=False reason=observed_only pixel_fraction=0.339710 latent_fraction=0.386719 bbox=[0, 0, 261, 512] num_inference_steps=None sampler=None seed=42 refine=False refine_ms=None elapsed_ms=22.562 imagined_picks=0 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=6b8a41195603d1d5c95d502dec13a2b8111bb3c2fd84adb9572bf090bf9e2389
  frame=3 action=MOVE_FORWARD action_index=1 step=3 pose={"x": -0.12499999999999999, "y": 0.0, "yaw": 30.0, "z": -0.4665063509461097} reward=0.0 terminated=False truncated=False label=None generated_label='observed geometry only (refinement disabled; no generated pixels)' filled=False reason=observed_only pixel_fraction=0.301067 latent_fraction=0.312500 bbox=[0, 0, 159, 512] num_inference_steps=None sampler=None seed=42 refine=False refine_ms=None elapsed_ms=24.981 imagined_picks=0 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=14fda70b88888a0c1669352ad4f56de07f32403350e42d660db03493f26dff1e
  frame=4 action=PICK_OBJECT action_index=5 step=4 pose={"x": -0.12499999999999999, "y": 0.0, "yaw": 30.0, "z": -0.4665063509461097} reward=0.0 terminated=False truncated=False label='PICK_OBJECT (imagined; no object state persisted)' generated_label='observed geometry only (refinement disabled; no generated pixels)' filled=False reason=observed_only pixel_fraction=0.301067 latent_fraction=0.312500 bbox=[0, 0, 159, 512] num_inference_steps=None sampler=None seed=42 refine=False refine_ms=None elapsed_ms=23.931 imagined_picks=1 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=14fda70b88888a0c1669352ad4f56de07f32403350e42d660db03493f26dff1e
  frame=5 action=NONE action_index=0 step=5 pose={"x": -0.12499999999999999, "y": 0.0, "yaw": 30.0, "z": -0.4665063509461097} reward=0.0 terminated=False truncated=False label=None generated_label='observed geometry only (refinement disabled; no generated pixels)' filled=False reason=observed_only pixel_fraction=0.301067 latent_fraction=0.312500 bbox=[0, 0, 159, 512] num_inference_steps=None sampler=None seed=42 refine=False refine_ms=None elapsed_ms=23.553 imagined_picks=1 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=14fda70b88888a0c1669352ad4f56de07f32403350e42d660db03493f26dff1e
  frame=6 action=RESET action_index=7 step=6 pose={"x": 0.0, "y": 0.0, "yaw": 0.0, "z": 0.0} reward=0.0 terminated=False truncated=False label=None generated_label='observed geometry only (refinement disabled; no generated pixels)' filled=False reason=observed_only pixel_fraction=0.000000 latent_fraction=0.000000 bbox=None num_inference_steps=None sampler=None seed=42 refine=False refine_ms=None elapsed_ms=20.884 imagined_picks=1 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=b1402da70fa23e6d1678f26e7d9c8048501145a6268e0dfe6e030352b12d45e0
  frame=7 action=TURN_RIGHT action_index=4 step=7 pose={"x": 0.0, "y": 0.0, "yaw": -30.0, "z": 0.0} reward=0.0 terminated=False truncated=False label=None generated_label='observed geometry only (refinement disabled; no generated pixels)' filled=False reason=observed_only pixel_fraction=0.476608 latent_fraction=0.546875 bbox=[123, 0, 512, 512] num_inference_steps=None sampler=None seed=42 refine=False refine_ms=None elapsed_ms=18.952 imagined_picks=1 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=74e3923c2adc7c08d06a665cfe7586d412ce1c6722dba7adfadc5797e15051c3
  frame=8 action=MOVE_BACKWARD action_index=2 step=8 pose={"x": -0.12499999999999999, "y": 0.0, "yaw": -30.0, "z": 0.21650635094610968} reward=0.0 terminated=False truncated=False label=None generated_label='observed geometry only (refinement disabled; no generated pixels)' filled=False reason=observed_only pixel_fraction=0.522224 latent_fraction=0.593750 bbox=[0, 0, 512, 512] num_inference_steps=None sampler=None seed=42 refine=False refine_ms=None elapsed_ms=17.547 imagined_picks=1 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=1faec2d185e01537bb4753a369b4619dd40be2b07971532032dfa264534d2711
  frame=9 action=STOP action_index=6 step=9 pose={"x": -0.12499999999999999, "y": 0.0, "yaw": -30.0, "z": 0.21650635094610968} reward=0.0 terminated=True truncated=False label=None generated_label='observed geometry only (refinement disabled; no generated pixels)' filled=False reason=observed_only pixel_fraction=0.522224 latent_fraction=0.593750 bbox=[0, 0, 512, 512] num_inference_steps=None sampler=None seed=42 refine=False refine_ms=None elapsed_ms=17.367 imagined_picks=1 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=1faec2d185e01537bb4753a369b4619dd40be2b07971532032dfa264534d2711
run1_timing: total_elapsed_ms=374.579 refine_ms=[None, None, None, None, None, None, None, None, None, None] elapsed_ms=[22.891, 22.573, 22.562, 24.981, 23.931, 23.553, 20.884, 18.952, 17.547, 17.367]
run1_all_frames_sha256=181cf748145313ddcd42b70e3129955933a9644cdbab0296534db45508fa2d25
run1_resolved_device=None
run1_refiner_config=null
run1_observed_only: refiner=None pixels_match_raw_geometry=True label_ok=True
run2_all_frames_sha256=181cf748145313ddcd42b70e3129955933a9644cdbab0296534db45508fa2d25
run2_timing: total_elapsed_ms=363.022 refine_ms=[None, None, None, None, None, None, None, None, None, None] elapsed_ms=[21.087, 21.653, 21.656, 22.862, 23.111, 23.646, 20.674, 18.051, 18.053, 17.629]
run2_resolved_device=None
determinism: runs=2 frames=10 identical_frame_bytes=True identical_frame_hashes=True identical_stable_info=True identical_flags=True stable_ignored_fields=elapsed_ms,refine_ms
stop_check: last_action=STOP terminated=True truncated=False
truncation_probe: max_steps=3 action_sequence=[0, 0, 0]
  frame=0 action=RESET frame_index=0 pose={"x": 0.0, "y": 0.0, "yaw": 0.0, "z": 0.0} obs_shape=(512, 512, 3) obs_dtype=uint8
  step=1 action=NONE frame_index=1 pose={"x": 0.0, "y": 0.0, "yaw": 0.0, "z": 0.0} reward=0.0 terminated=False truncated=False obs_shape=(512, 512, 3) obs_dtype=uint8
  step=2 action=NONE frame_index=2 pose={"x": 0.0, "y": 0.0, "yaw": 0.0, "z": 0.0} reward=0.0 terminated=False truncated=False obs_shape=(512, 512, 3) obs_dtype=uint8
  step=3 action=NONE frame_index=3 pose={"x": 0.0, "y": 0.0, "yaw": 0.0, "z": 0.0} reward=0.0 terminated=False truncated=True obs_shape=(512, 512, 3) obs_dtype=uint8
```

### Determinism, labels, and observed-only check (RTX 4060)

- Refined mode: two identical runs produced identical frame bytes, frame
  hashes, stable info, and flags (`identical_frame_bytes=True`,
  `identical_frame_hashes=True`, `identical_stable_info=True`,
  `identical_flags=True`); all-frames SHA256
  `e8dcb687329ac73494894b82265c843dcac181f4fd82afc09dae1dfb9a44b039`.
  Observations were `(512, 512, 3)` `uint8` at frame indices `0..9`.
- Refined hole frames reported label `generated (DiT hole refinement;
  unobserved regions synthesized, not ground truth)`, `filled=True`,
  `reason=refined`, `num_inference_steps=4`, and (after model load)
  `sampler=consistency`. Empty-mask frames reported `no generated region (mask
  empty; observed geometry preserved)`, `filled=False`, `reason=mask_empty`.
  `reward=0.0` on every step; `PICK_OBJECT` is an imagined label only
  (`imagined_picks=1`, pose unchanged, no object state).
- Timing: run 1 of refined mode took `10675.823 ms` total (first hole frame
  `elapsed_ms=9958.233`, `refine_ms=459.8`, which includes lazy model/VAE load);
  run 2 took `858.225 ms` total, with steady refined frames `99.414` to
  `142.566 ms` elapsed and `refine_ms=30.385` to `42.118 ms`. Observed-only runs
  took `374.579 ms` and `363.022 ms` total (about `17.4` to `25.0 ms` per
  frame). These are single-process scripted timings, not a 30 FPS claim.
- STOP/truncation: frame 9 action `STOP` returned `terminated=True`,
  `truncated=False`; the separate `max_steps=3` probe returned `truncated=True`
  at step 3 / frame index 3 with `terminated=False`.
- Observed-only mode: `refiner=None`, `pixels_match_raw_geometry=True`,
  `label_ok=True`; every frame reported label `observed geometry only
  (refinement disabled; no generated pixels)`, `filled=False`,
  `reason=observed_only`, `num_inference_steps=None`, `sampler=None`,
  `refine_ms=None`. Two runs had identical hashes/bytes/stable info/flags;
  all-frames SHA256
  `181cf748145313ddcd42b70e3129955933a9644cdbab0296534db45508fa2d25`.
- **Telemetry mismatch to report to Vinesh/Pavan:** in refined mode before the
  first hole-triggered model load, frame 0 (`RESET`) and frame 1
  (`MOVE_FORWARD`) reported `sampler=ddim` even though the checkpoint metadata
  is `consistency` and the configured paired sampler is `auto` (and
  `run1_resolved_device=cuda`). After the model loaded, frame 6 (`RESET`, mask
  empty) reported `sampler=consistency`. The labels/pixel behavior were still
  correct, but the early empty-mask sampler telemetry is wrong; not patched in
  this data/docs PR because backend ownership is Vinesh's.

### Labelled CPU smoke (not RTX 4060 CUDA evidence)

Same command with `--device cpu` on the same WSL machine
(`worldforge311`; `resolved_device=cpu`, GPU unused). This is a smoke check
only and is kept separate from the RTX 4060 CUDA evidence above. Refined frame
bytes differ across devices (CPU all-frames SHA256
`a0f5cc858ff5ba39a044448bdb80c8b08aedf3c44c825c0938a5df55553b54c3`); each
device is internally deterministic. Observed-only frame hashes match the CUDA
observed-only run because rendering is CPU NumPy code.

```bash
WORLDFORGE_DIT_CHECKPOINT=models/checkpoints/dit_hm3d_cd.pt \
WORLDFORGE_NUM_INFERENCE_STEPS=4 \
WORLDFORGE_HISTORY_NOISE_STD=0.0 \
WORLDFORGE_REFINEMENT_SAMPLER=auto \
python backend/uploads/week4_render_bench/agent_rollout.py --mode both --device cpu \
  | tee backend/uploads/week4_render_bench/agent_rollout_cpu_smoke.log
```

```text
python=3.11.18 numpy=1.26.4 torch=2.4.1+cu121 transformers=4.57.6 gymnasium=1.4.0
requested_device=cpu torch_cuda_available=True cuda_version=12.1
device_name=NVIDIA GeForce RTX 4060 Laptop GPU device_total_memory_mib=8187.5
settings: checkpoint=models/checkpoints/dit_hm3d_cd.pt num_inference_steps=4 history_noise_std=0.0 refinement_sampler=auto
checkpoint_bytes=59237952 checkpoint_sha256=bd32c7d6050ab25ebcf7afe3c8b5d07442633eff3340aae17a5c2883522e053c
uploads_dir=backend/uploads/week4_render_bench/agent_uploads scene_id=rollout_synthetic
action_sequence=[1, 3, 1, 5, 0, 7, 4, 2, 6] (MOVE_FORWARD, TURN_LEFT, MOVE_FORWARD, PICK_OBJECT, NONE, RESET, TURN_RIGHT, MOVE_BACKWARD, STOP)
seed=42 width=512 height=512 max_steps=60 repeat=2
=== mode=refined refine=True ===
run=1
  frame=0 action=RESET action_index=7 step=0 pose={"x": 0.0, "y": 0.0, "yaw": 0.0, "z": 0.0} reward=reset terminated=reset truncated=reset label=None generated_label='no generated region (mask empty; observed geometry preserved)' filled=False reason=mask_empty pixel_fraction=0.000000 latent_fraction=0.000000 bbox=None num_inference_steps=4 sampler=ddim seed=42 refine=True refine_ms=None elapsed_ms=23.769 imagined_picks=0 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=b1402da70fa23e6d1678f26e7d9c8048501145a6268e0dfe6e030352b12d45e0
  frame=1 action=MOVE_FORWARD action_index=1 step=1 pose={"x": 0.0, "y": 0.0, "yaw": 0.0, "z": -0.25} reward=0.0 terminated=False truncated=False label=None generated_label='no generated region (mask empty; observed geometry preserved)' filled=False reason=mask_empty pixel_fraction=0.000000 latent_fraction=0.000000 bbox=None num_inference_steps=4 sampler=ddim seed=42 refine=True refine_ms=None elapsed_ms=24.338 imagined_picks=0 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=70739f1a0a1b02d502c809732a56d1ee9845db533a2c492a0489d16e2564b5e5
  frame=2 action=TURN_LEFT action_index=3 step=2 pose={"x": 0.0, "y": 0.0, "yaw": 30.0, "z": -0.25} reward=0.0 terminated=False truncated=False label=None generated_label='generated (DiT hole refinement; unobserved regions synthesized, not ground truth)' filled=True reason=refined pixel_fraction=0.339710 latent_fraction=0.386719 bbox=[0, 0, 261, 512] num_inference_steps=4 sampler=consistency seed=42 refine=True refine_ms=144.483 elapsed_ms=5563.082 imagined_picks=0 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=ad7b529af93f7d4d8258aa39906f9488d0d2c51a2688950da9f143384a1c3fc1
  frame=3 action=MOVE_FORWARD action_index=1 step=3 pose={"x": -0.12499999999999999, "y": 0.0, "yaw": 30.0, "z": -0.4665063509461097} reward=0.0 terminated=False truncated=False label=None generated_label='generated (DiT hole refinement; unobserved regions synthesized, not ground truth)' filled=True reason=refined pixel_fraction=0.301067 latent_fraction=0.312500 bbox=[0, 0, 159, 512] num_inference_steps=4 sampler=consistency seed=42 refine=True refine_ms=98.547 elapsed_ms=842.461 imagined_picks=0 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=aad60bbaf45160c471a1450bc1de19ce994ef4ee75109bca1342e1755a76adff
  frame=4 action=PICK_OBJECT action_index=5 step=4 pose={"x": -0.12499999999999999, "y": 0.0, "yaw": 30.0, "z": -0.4665063509461097} reward=0.0 terminated=False truncated=False label='PICK_OBJECT (imagined; no object state persisted)' generated_label='generated (DiT hole refinement; unobserved regions synthesized, not ground truth)' filled=True reason=refined pixel_fraction=0.301067 latent_fraction=0.312500 bbox=[0, 0, 159, 512] num_inference_steps=4 sampler=consistency seed=42 refine=True refine_ms=95.071 elapsed_ms=856.080 imagined_picks=1 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=eefce41322c42e88baf1fed1fa80d8deece08359653897a98bea082a9503a3ef
  frame=5 action=NONE action_index=0 step=5 pose={"x": -0.12499999999999999, "y": 0.0, "yaw": 30.0, "z": -0.4665063509461097} reward=0.0 terminated=False truncated=False label=None generated_label='generated (DiT hole refinement; unobserved regions synthesized, not ground truth)' filled=True reason=refined pixel_fraction=0.301067 latent_fraction=0.312500 bbox=[0, 0, 159, 512] num_inference_steps=4 sampler=consistency seed=42 refine=True refine_ms=89.993 elapsed_ms=840.042 imagined_picks=1 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=33871db6c1e7c9d306ee590130721b4f6affa072a2fa1d5a64cc9ecd272743c1
  frame=6 action=RESET action_index=7 step=6 pose={"x": 0.0, "y": 0.0, "yaw": 0.0, "z": 0.0} reward=0.0 terminated=False truncated=False label=None generated_label='no generated region (mask empty; observed geometry preserved)' filled=False reason=mask_empty pixel_fraction=0.000000 latent_fraction=0.000000 bbox=None num_inference_steps=4 sampler=consistency seed=42 refine=True refine_ms=None elapsed_ms=22.158 imagined_picks=1 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=b1402da70fa23e6d1678f26e7d9c8048501145a6268e0dfe6e030352b12d45e0
  frame=7 action=TURN_RIGHT action_index=4 step=7 pose={"x": 0.0, "y": 0.0, "yaw": -30.0, "z": 0.0} reward=0.0 terminated=False truncated=False label=None generated_label='generated (DiT hole refinement; unobserved regions synthesized, not ground truth)' filled=True reason=refined pixel_fraction=0.476608 latent_fraction=0.546875 bbox=[123, 0, 512, 512] num_inference_steps=4 sampler=consistency seed=42 refine=True refine_ms=104.304 elapsed_ms=863.962 imagined_picks=1 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=cbcd6f1b3a5f8321432cb6d98d9dbc431e334052b28b6ce854f2d399850a4a6b
  frame=8 action=MOVE_BACKWARD action_index=2 step=8 pose={"x": -0.12499999999999999, "y": 0.0, "yaw": -30.0, "z": 0.21650635094610968} reward=0.0 terminated=False truncated=False label=None generated_label='generated (DiT hole refinement; unobserved regions synthesized, not ground truth)' filled=True reason=refined pixel_fraction=0.522224 latent_fraction=0.593750 bbox=[0, 0, 512, 512] num_inference_steps=4 sampler=consistency seed=42 refine=True refine_ms=93.001 elapsed_ms=859.876 imagined_picks=1 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=106abcc3654f9959d69194c8499691a2a402b9c1872c182adbd43caaaa765177
  frame=9 action=STOP action_index=6 step=9 pose={"x": -0.12499999999999999, "y": 0.0, "yaw": -30.0, "z": 0.21650635094610968} reward=0.0 terminated=True truncated=False label=None generated_label='generated (DiT hole refinement; unobserved regions synthesized, not ground truth)' filled=True reason=refined pixel_fraction=0.522224 latent_fraction=0.593750 bbox=[0, 0, 512, 512] num_inference_steps=4 sampler=consistency seed=42 refine=True refine_ms=107.015 elapsed_ms=840.760 imagined_picks=1 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=af5bee5f1058d2ef723f51454379717f906381c0390fc457e9daf2b7a36491bf
run1_timing: total_elapsed_ms=10747.194 refine_ms=[None, None, 144.483, 98.547, 95.071, 89.993, None, 104.304, 93.001, 107.015] elapsed_ms=[23.769, 24.338, 5563.082, 842.461, 856.08, 840.042, 22.158, 863.962, 859.876, 840.76]
run1_all_frames_sha256=a0f5cc858ff5ba39a044448bdb80c8b08aedf3c44c825c0938a5df55553b54c3
run1_resolved_device=cpu
run1_refiner_config={"checkpoint_path": "models/checkpoints/dit_hm3d_cd.pt", "history_noise_std": 0.0, "num_inference_steps": 4, "sampler_configured": "auto", "seed": 42}
run2_all_frames_sha256=a0f5cc858ff5ba39a044448bdb80c8b08aedf3c44c825c0938a5df55553b54c3
run2_timing: total_elapsed_ms=5933.979 refine_ms=[None, None, 89.426, 102.328, 86.901, 93.105, None, 77.723, 88.825, 81.362] elapsed_ms=[20.357, 22.221, 886.47, 866.747, 837.781, 835.679, 21.695, 811.343, 823.715, 799.627]
run2_resolved_device=cpu
determinism: runs=2 frames=10 identical_frame_bytes=True identical_frame_hashes=True identical_stable_info=True identical_flags=True stable_ignored_fields=elapsed_ms,refine_ms
stop_check: last_action=STOP terminated=True truncated=False
truncation_probe: max_steps=3 action_sequence=[0, 0, 0]
  frame=0 action=RESET frame_index=0 pose={"x": 0.0, "y": 0.0, "yaw": 0.0, "z": 0.0} obs_shape=(512, 512, 3) obs_dtype=uint8
  step=1 action=NONE frame_index=1 pose={"x": 0.0, "y": 0.0, "yaw": 0.0, "z": 0.0} reward=0.0 terminated=False truncated=False obs_shape=(512, 512, 3) obs_dtype=uint8
  step=2 action=NONE frame_index=2 pose={"x": 0.0, "y": 0.0, "yaw": 0.0, "z": 0.0} reward=0.0 terminated=False truncated=False obs_shape=(512, 512, 3) obs_dtype=uint8
  step=3 action=NONE frame_index=3 pose={"x": 0.0, "y": 0.0, "yaw": 0.0, "z": 0.0} reward=0.0 terminated=False truncated=True obs_shape=(512, 512, 3) obs_dtype=uint8
=== mode=observed-only refine=False ===
run=1
  frame=0 action=RESET action_index=7 step=0 pose={"x": 0.0, "y": 0.0, "yaw": 0.0, "z": 0.0} reward=reset terminated=reset truncated=reset label=None generated_label='observed geometry only (refinement disabled; no generated pixels)' filled=False reason=observed_only pixel_fraction=0.000000 latent_fraction=0.000000 bbox=None num_inference_steps=None sampler=None seed=42 refine=False refine_ms=None elapsed_ms=20.432 imagined_picks=0 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=b1402da70fa23e6d1678f26e7d9c8048501145a6268e0dfe6e030352b12d45e0
  frame=1 action=MOVE_FORWARD action_index=1 step=1 pose={"x": 0.0, "y": 0.0, "yaw": 0.0, "z": -0.25} reward=0.0 terminated=False truncated=False label=None generated_label='observed geometry only (refinement disabled; no generated pixels)' filled=False reason=observed_only pixel_fraction=0.000000 latent_fraction=0.000000 bbox=None num_inference_steps=None sampler=None seed=42 refine=False refine_ms=None elapsed_ms=20.017 imagined_picks=0 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=70739f1a0a1b02d502c809732a56d1ee9845db533a2c492a0489d16e2564b5e5
  frame=2 action=TURN_LEFT action_index=3 step=2 pose={"x": 0.0, "y": 0.0, "yaw": 30.0, "z": -0.25} reward=0.0 terminated=False truncated=False label=None generated_label='observed geometry only (refinement disabled; no generated pixels)' filled=False reason=observed_only pixel_fraction=0.339710 latent_fraction=0.386719 bbox=[0, 0, 261, 512] num_inference_steps=None sampler=None seed=42 refine=False refine_ms=None elapsed_ms=20.782 imagined_picks=0 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=6b8a41195603d1d5c95d502dec13a2b8111bb3c2fd84adb9572bf090bf9e2389
  frame=3 action=MOVE_FORWARD action_index=1 step=3 pose={"x": -0.12499999999999999, "y": 0.0, "yaw": 30.0, "z": -0.4665063509461097} reward=0.0 terminated=False truncated=False label=None generated_label='observed geometry only (refinement disabled; no generated pixels)' filled=False reason=observed_only pixel_fraction=0.301067 latent_fraction=0.312500 bbox=[0, 0, 159, 512] num_inference_steps=None sampler=None seed=42 refine=False refine_ms=None elapsed_ms=21.144 imagined_picks=0 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=14fda70b88888a0c1669352ad4f56de07f32403350e42d660db03493f26dff1e
  frame=4 action=PICK_OBJECT action_index=5 step=4 pose={"x": -0.12499999999999999, "y": 0.0, "yaw": 30.0, "z": -0.4665063509461097} reward=0.0 terminated=False truncated=False label='PICK_OBJECT (imagined; no object state persisted)' generated_label='observed geometry only (refinement disabled; no generated pixels)' filled=False reason=observed_only pixel_fraction=0.301067 latent_fraction=0.312500 bbox=[0, 0, 159, 512] num_inference_steps=None sampler=None seed=42 refine=False refine_ms=None elapsed_ms=21.149 imagined_picks=1 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=14fda70b88888a0c1669352ad4f56de07f32403350e42d660db03493f26dff1e
  frame=5 action=NONE action_index=0 step=5 pose={"x": -0.12499999999999999, "y": 0.0, "yaw": 30.0, "z": -0.4665063509461097} reward=0.0 terminated=False truncated=False label=None generated_label='observed geometry only (refinement disabled; no generated pixels)' filled=False reason=observed_only pixel_fraction=0.301067 latent_fraction=0.312500 bbox=[0, 0, 159, 512] num_inference_steps=None sampler=None seed=42 refine=False refine_ms=None elapsed_ms=21.396 imagined_picks=1 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=14fda70b88888a0c1669352ad4f56de07f32403350e42d660db03493f26dff1e
  frame=6 action=RESET action_index=7 step=6 pose={"x": 0.0, "y": 0.0, "yaw": 0.0, "z": 0.0} reward=0.0 terminated=False truncated=False label=None generated_label='observed geometry only (refinement disabled; no generated pixels)' filled=False reason=observed_only pixel_fraction=0.000000 latent_fraction=0.000000 bbox=None num_inference_steps=None sampler=None seed=42 refine=False refine_ms=None elapsed_ms=19.439 imagined_picks=1 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=b1402da70fa23e6d1678f26e7d9c8048501145a6268e0dfe6e030352b12d45e0
  frame=7 action=TURN_RIGHT action_index=4 step=7 pose={"x": 0.0, "y": 0.0, "yaw": -30.0, "z": 0.0} reward=0.0 terminated=False truncated=False label=None generated_label='observed geometry only (refinement disabled; no generated pixels)' filled=False reason=observed_only pixel_fraction=0.476608 latent_fraction=0.546875 bbox=[123, 0, 512, 512] num_inference_steps=None sampler=None seed=42 refine=False refine_ms=None elapsed_ms=16.292 imagined_picks=1 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=74e3923c2adc7c08d06a665cfe7586d412ce1c6722dba7adfadc5797e15051c3
  frame=8 action=MOVE_BACKWARD action_index=2 step=8 pose={"x": -0.12499999999999999, "y": 0.0, "yaw": -30.0, "z": 0.21650635094610968} reward=0.0 terminated=False truncated=False label=None generated_label='observed geometry only (refinement disabled; no generated pixels)' filled=False reason=observed_only pixel_fraction=0.522224 latent_fraction=0.593750 bbox=[0, 0, 512, 512] num_inference_steps=None sampler=None seed=42 refine=False refine_ms=None elapsed_ms=16.355 imagined_picks=1 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=1faec2d185e01537bb4753a369b4619dd40be2b07971532032dfa264534d2711
  frame=9 action=STOP action_index=6 step=9 pose={"x": -0.12499999999999999, "y": 0.0, "yaw": -30.0, "z": 0.21650635094610968} reward=0.0 terminated=True truncated=False label=None generated_label='observed geometry only (refinement disabled; no generated pixels)' filled=False reason=observed_only pixel_fraction=0.522224 latent_fraction=0.593750 bbox=[0, 0, 512, 512] num_inference_steps=None sampler=None seed=42 refine=False refine_ms=None elapsed_ms=16.136 imagined_picks=1 obs_shape=(512, 512, 3) obs_dtype=uint8 frame_sha256=1faec2d185e01537bb4753a369b4619dd40be2b07971532032dfa264534d2711
run1_timing: total_elapsed_ms=341.935 refine_ms=[None, None, None, None, None, None, None, None, None, None] elapsed_ms=[20.432, 20.017, 20.782, 21.144, 21.149, 21.396, 19.439, 16.292, 16.355, 16.136]
run1_all_frames_sha256=181cf748145313ddcd42b70e3129955933a9644cdbab0296534db45508fa2d25
run1_resolved_device=None
run1_refiner_config=null
run1_observed_only: refiner=None pixels_match_raw_geometry=True label_ok=True
run2_all_frames_sha256=181cf748145313ddcd42b70e3129955933a9644cdbab0296534db45508fa2d25
run2_timing: total_elapsed_ms=344.578 refine_ms=[None, None, None, None, None, None, None, None, None, None] elapsed_ms=[20.75, 20.741, 20.811, 21.554, 21.566, 21.84, 19.468, 16.727, 16.821, 16.05]
run2_resolved_device=None
determinism: runs=2 frames=10 identical_frame_bytes=True identical_frame_hashes=True identical_stable_info=True identical_flags=True stable_ignored_fields=elapsed_ms,refine_ms
stop_check: last_action=STOP terminated=True truncated=False
truncation_probe: max_steps=3 action_sequence=[0, 0, 0]
  frame=0 action=RESET frame_index=0 pose={"x": 0.0, "y": 0.0, "yaw": 0.0, "z": 0.0} obs_shape=(512, 512, 3) obs_dtype=uint8
  step=1 action=NONE frame_index=1 pose={"x": 0.0, "y": 0.0, "yaw": 0.0, "z": 0.0} reward=0.0 terminated=False truncated=False obs_shape=(512, 512, 3) obs_dtype=uint8
  step=2 action=NONE frame_index=2 pose={"x": 0.0, "y": 0.0, "yaw": 0.0, "z": 0.0} reward=0.0 terminated=False truncated=False obs_shape=(512, 512, 3) obs_dtype=uint8
  step=3 action=NONE frame_index=3 pose={"x": 0.0, "y": 0.0, "yaw": 0.0, "z": 0.0} reward=0.0 terminated=False truncated=True obs_shape=(512, 512, 3) obs_dtype=uint8
```

### Artifact checks

Pre-commit check confirming only the evidence doc was modified and no rollout
artifact was tracked:

```text
$ git check-ignore -v models/checkpoints/dit_hm3d_cd.pt backend/uploads/week4_render_bench/agent_rollout.py backend/uploads/week4_render_bench/agent_rollout_4060.log backend/uploads/week4_render_bench/agent_rollout_cpu_smoke.log
.gitignore:26:models/checkpoints/	models/checkpoints/dit_hm3d_cd.pt
.gitignore:31:backend/uploads/	backend/uploads/week4_render_bench/agent_rollout.py
.gitignore:31:backend/uploads/	backend/uploads/week4_render_bench/agent_rollout_4060.log
.gitignore:31:backend/uploads/	backend/uploads/week4_render_bench/agent_rollout_cpu_smoke.log

$ git ls-files models/checkpoints backend/uploads dataset/processed/latents
(empty)

$ git status --short
 M docs/week4/EVALUATION.md
```

### Not measured yet

The tracked `scripts/check_agent_api.py` rollout (script missing at the synced
commit; temporary harness output recorded above), long-horizon or multi-scene
Agent API rollouts, live server/browser WebRTC integration, task
reward/physics/object permanence, 30 FPS refined output, and cross-device
bitwise equality of refined frames.

## Day 24 - 2027-01-01 - RTX 4060 browser comparison-pane capture

This records a real headless-Chrome browser capture of the merged Day 24
two-pane comparison view on the RTX 4060 WSL2 host, using the real Vite UI and
FastAPI WebRTC backend with the paired consistency student config. The capture
was automated-only: DOM/layout/label assertions, PNG screenshots, and screenshot
crop hashes were collected; no manual visual inspection is claimed. The left
pane is the UI pane labelled `Ground Truth` / `Observed geometry /
reconstruction`; it is not real-world ground truth. On this tree it renders the
unavailable-fixture shell rather than observed geometry (defect detailed
below), so the requested observed-pane-follows-camera behavior could not be
observed in the browser.

### Tree, plan files, host, and browser

`Bhargav` was fast-forwarded to `origin/main`
`e058e264f7a4781b2d537ebadcc1feee4d2cb9b7892d85c62d320124fc4fe63e`
(merge of PR #82 after PR #83 and PR #81). `git status --short` was empty before
this evidence edit. This tree includes `ComparisonStage.tsx` in `App.tsx` and
the frontend label tests, but `App.tsx` passes only `imaginedWorld` to
`ComparisonStage`; the `observedFixture` prop is not wired. No
`team/week4/WEEK4_PLAN.md` or `team/week4/prompts/` directory exists in the
shared parent `team/` folder (only `week1`-`week3`, `contracts.md`, and
`WORKFLOW.md` are present), and no `WEEK4_PLAN.md` file was found anywhere in
this checkout (`docs/week4/` contains only `EVALUATION.md`), so this run uses
the task prompt and the Day 20/Day 23 evidence format. No tracked backend or
frontend code was edited.

```text
verification_commit=e058e264f7a4781b2d537ebadcc1feee4d2cb9b7892d85c62d320124fc4fe63e
branch=Bhargav
kernel=6.18.58.1-microsoft-standard-WSL2 x86_64
os=Ubuntu 22.04.5 LTS (WSL2, conda env worldforge311)
device_name=NVIDIA GeForce RTX 4060 Laptop GPU
nvidia_smi=NVIDIA GeForce RTX 4060 Laptop GPU, 560.94, 8188 MiB, 547 MiB, 0 %
device_total_memory_bytes=8585216000
device_total_memory_mib=8187.5
python=3.11.18
torch=2.4.1+cu121
torchvision=0.19.1+cu121
transformers=4.57.6
numpy=1.26.4
cuda_available=True
cuda_version=12.1
browser_path=C:\Program Files\Google\Chrome\Application\chrome.exe
browser_name=Google Chrome
browser_version=159.0.8154.113
browser_headless=True
user_agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) HeadlessChrome/159.0.0.0 Safari/537.36
frontend=Vite 8.4.2 at http://127.0.0.1:5173
backend=uvicorn at http://127.0.0.1:8000
viewport_requested=1280x900 devicePixelRatio=1
actual_viewport=1280x900
qc_mode=automated-only (DOM/layout/label assertions + PNG viewport screenshots + screenshot crop hashes; no manual visual inspection)
```

### Checkpoint identity and paired config

Local gitignored `models/checkpoints/dit_hm3d_cd.pt`, `59,237,952` bytes,
SHA256 `bd32c7d6050ab25ebcf7afe3c8b5d07442633eff3340aae17a5c2883522e053c`.
Backend runner env: `WORLDFORGE_DIT_CHECKPOINT=models/checkpoints/dit_hm3d_cd.pt`,
`WORLDFORGE_NUM_INFERENCE_STEPS=4`, `WORLDFORGE_HISTORY_NOISE_STD=0.0`,
`WORLDFORGE_REFINEMENT_SAMPLER=auto`. Resolved host settings reported
`dit_checkpoint=models/checkpoints/dit_hm3d_cd.pt`,
`num_inference_steps=4`, `history_noise_std=0.0`,
`refinement_sampler=auto`, `depth_device=cuda`,
`depth_model_id=depth-anything/DA3METRIC-LARGE`,
`depth_target_long_side=1280`. Refined WebRTC frame metadata resolved
`sampler=consistency`, `num_inference_steps=4`, `seed=42`; no student+8 or
teacher+4 pairing was used.

### Synthetic photo and local capture files

The uploaded image was the team-owned synthetic PNG already recorded on Day 22
at gitignored `backend/uploads/sample/source.png`: PNG RGB `1280x960`,
`2,127,667` bytes, SHA256
`cc134319777671a8efb9d9a4b4e1a402b815ee09f29d2f00d69fa78ac9f78be3`. No personal
photos were used and photo bytes were not logged by the backend. UI selection
text was `Selected: source.png (2.03 MB)`. Upload response:
`{"scene_id":"4af1a120d0224f0383cb486617097b66","width":1280,"height":960,"warnings":["FOV assumed: no usable EXIF focal length and sensor width; using ~65° horizontal field of view."]}`
(3.64 s). The browser cleanup `DELETE /api/scenes/4af1a120d0224f0383cb486617097b66`
returned `204` and the scene directory was removed; no uploaded scene or
capture artifact is tracked.

All capture outputs are local and gitignored under
`backend/uploads/day24_comparison/`: `day24_capture.py`,
`day24_capture.json`, `day24_capture.log`, `day24_host_facts.json`,
`day24_host_facts.sh`, `day24_checks.sh`, `day24_checks_4060.log`,
`day24_backend.sh`/`.log`/`.pid`, `day24_vite.sh`/`.log`/`.err.log`,
`check_actions_scene_upload.json`, and the PNG capture files below.

| State | Local PNG file (1280x900) | Bytes | SHA256 |
|---|---|---:|---|
| connected initial | `backend/uploads/day24_comparison/day24_00_initial_1280x900.png` | 250704 | `16a05d659d9da37eaf21491382d1c1c24390eb2e744ea87706ae81168d91a440` |
| MOVE_FORWARD | `backend/uploads/day24_comparison/day24_01_move_forward_1280x900.png` | 289857 | `5c97ebdbceb29d3014ac438d018f928152d19afb3f9a3c46e087f9f20b806c88` |
| TURN_LEFT refined | `backend/uploads/day24_comparison/day24_02_turn_left_1280x900.png` | 189701 | `eb1ed463c4df8e285b3178e8c0a549d9def1bac462d63beb93c2069528228ed2` |
| PICK_OBJECT key held | `backend/uploads/day24_comparison/day24_03_pick_object_held_1280x900.png` | 190334 | `3a759f41fca0917b13988bde40727ab4276518c5c187b2414393f8a8bb20e6d5` |
| PICK_OBJECT after release | `backend/uploads/day24_comparison/day24_03_pick_object_1280x900.png` | 237068 | `48108a5453f1e95c04467a164a0828d32334183aea76d41df70e276e47a48d11` |
| TURN_RIGHT (mask empty) | `backend/uploads/day24_comparison/day24_04_turn_right_1280x900.png` | 238449 | `bd574efe66aa9cd1c9fcc55ead223d76c3a8ecb6cb7f44c3a1e94317d149a5d9` |
| TURN_RIGHT again (refined) | `backend/uploads/day24_comparison/day24_05_turn_right_again_1280x900.png` | 242957 | `d347929a981ab663ade803ecf95c6e9156a6b7fb5ab2880e0226d62126f9bdf9` |
| RESET | `backend/uploads/day24_comparison/day24_06_reset_1280x900.png` | 244644 | `d3f694e1edc16e2fd87fc23fef0e2dbcb1a978b7e90ad6d73673684e839b4fbc` |

### Exact commands

Capture runner (Windows Python with Playwright driving installed Chrome against
the WSL2 backend/Vite servers started with the paired env):

```bash
python backend/uploads/day24_comparison/day24_capture.py
```

Backend action checks on the RTX 4060 WSL2 host (the script uploads the same
synthetic PNG for the `--video` active-scene check, then cleans up):

```bash
wsl.exe -d Ubuntu-22.04 -- bash /mnt/c/Users/vasak/OneDrive/Desktop/WordForge/Bhargav/backend/uploads/day24_comparison/day24_checks.sh
```

### Real browser flow and action observations

UI flow: page load -> choose synthetic PNG -> `Upload photo` ->
`POST /api/scenes` `200` -> automatic `POST /offer` `200` -> connection
`connected` -> `Stream` `receiving` -> canvas visible in the `Imagined World`
pane -> scripted actions over the `actions` DataChannel. All six DataChannel
action acks (`seq` 1-6) were `accepted=true` with no rejected acks.

`PICK_OBJECT` (`e`, seq 3) was sent and acked, and while held the UI readout
(`Current action`) showed `PICK OBJECT` and the stats overlay showed
`ACTION | PICK OBJECT`, with status rows `Sequence: 3`,
`Last acknowledgement: accepted`, `Stream: receiving`. No frame metadata
message with `action=PICK_OBJECT` was emitted; the frame metadata action stayed
`TURN_LEFT` (backend `SceneVideoTrack` updates its last action only for camera
actions or `RESET`). This is recorded as a telemetry defect to report to Vinesh
rather than hidden.

| Action (key) | seq / ack | Frame metadata observed | UI generated label |
|---|---|---|---|
| `MOVE_FORWARD` (`w`) | 1 / accepted | frame 19 `action=MOVE_FORWARD`, `reason=mask_empty`, `filled=false`, `pixel_fraction=0`, `num_inference_steps=4`, `sampler=null`, `seed=42` | none (`mask_empty` is not shown) |
| `TURN_LEFT` (`a`) | 2 / accepted | frames 33-44 `refining`/`filled=false`; frame 45 `refined`, `filled=true`, `pixel_fraction=0.3397102355957031`, `refine_ms=155.689`, `elapsed_ms=1064.894`, `steps=4`, `sampler=consistency`, `seed=42` | pending `Refining unobserved region · 34% of view` / `Observed geometry shown while the fill is generated.`, then generated `Generated region · 34% of view` / `generated (DiT hole refinement; unobserved regions synthesized, not ground truth) · 4 steps · 155.689 ms` |
| `PICK_OBJECT` (`e`) | 3 / accepted | held readout `PICK OBJECT`; no `PICK_OBJECT` frame metadata action observed (metadata stayed `TURN_LEFT` refined) | generated label remained `Generated region · 34% of view` with the same detail |
| `TURN_RIGHT` (`d`) | 4 / accepted | frame 73 `action=TURN_RIGHT`, `reason=mask_empty`, `filled=false`, `pixel_fraction=0`, `steps=4`, `sampler=consistency` | none |
| `TURN_RIGHT` (`d`) | 5 / accepted | frame 86 `refining`/`filled=false` `pixel_fraction=0.36432647705078125`; frame 94 `refined`, `filled=true`, `refine_ms=243.423`, `elapsed_ms=718.832`, `steps=4`, `sampler=consistency`, `seed=42` | pending `Refining unobserved region · 36% of view`, then generated `Generated region · 36% of view` / `generated (DiT hole refinement; unobserved regions synthesized, not ground truth) · 4 steps · 243.423 ms` |
| `RESET` (`r`) | 6 / accepted | frame 108 `action=RESET`, `reason=mask_empty`, `filled=false`, `pixel_fraction=0`, `steps=4`, `sampler=consistency` | none |

Backend frame metadata also reported `"no generated region (mask empty;
observed geometry preserved)"` for mask-empty frames and `"unobserved renderer
region (refinement pending; observed geometry shown)"` while refining. The
generated-region notice was present in the `Imagined World` pane only; the
observed pane had zero generated labels, canvas, video, or image elements in all
eight captured states.

### Two-pane layout and automated QC

At 1280x900 the two-pane grid was side by side:
`comparisonStageDisplay=grid`, `comparisonStageColumns="450.25px 450.25px"`,
observed pane `left=38.39 right=488.64`, imagined pane `left=508.64
right=958.89`, both `top=81.80 bottom=871.98`. Pane headings and subtitles were
present in every state:

```text
Ground Truth / Observed geometry / reconstruction
Observed fixture unavailable
Unobserved holes remain unfilled until fixture-based observed content is provided.
Imagined World / Live streamed refinement
```

Observed pane content text was identical in all eight states, its media counts
were `{canvas:0, video:0, img:0, generated_label:0}` in all states, and the
observed-pane screenshot crop pixel SHA256 was unchanged across all states:
`c15d2220662584e53f0f1448fb57a9147449b7b66d320b606f6d929c1d70ee40`
(`unique=1`). The imagined-pane crop changed in all eight states (`unique=8`),
confirming the right pane updated through the actions. The observed pane does
not render observed geometry or follow the camera actions in this tree.

Automated checks per state: panes side by side `true`; panes within viewport
`true`; page horizontal overflow `false`; generated label within imagined pane
and viewport `true`; label not clipped `true`; stats overlay and Reset within
imagined pane `true`; label-vs-Reset and stats-vs-Reset overlap `false`.
However, in all four generated-label states the generated label overlapped the
stats overlay (defect below), so the capture report records `ok=false` with
blockers `02_turn_left`, `03_pick_object_held`, `03_pick_object`, and
`05_turn_right_again` each `overlap_label_stats true`.

Browser diagnostics: `console_errors=[]`, `console_warnings=[]`,
`page_errors=[]`, `request_failures=[]`, `http_errors=[]` (41 captured page
responses, no page HTTP >=400; console contained only Vite debug connecting/
connected messages and a React DevTools info message). Page
network saw `POST /api/scenes 200`, `GET /api/config 200`, scene asset GETs
`200`, and `POST /offer 200`.

### Defects found (owners to notify)

1. **Observed pane is not wired to observed geometry (owner: Omkarnadh frontend
   integration; Vinesh backend/observed stream wiring).** `App.tsx` renders
   `<ComparisonStage imaginedWorld={...} />` without `observedFixture`, so the
   left `Ground Truth` pane only shows `Observed fixture unavailable` /
   `Unobserved holes remain unfilled until fixture-based observed content is
   provided.` It has no canvas/video/image and its crop is pixel-identical
   across all actions. The merged backend test
   `test_observed_pane_separation_and_renderer_only_follower_with_student` only
   exercises a renderer-only geometry follower directly; no signaling/frontend
   observed stream is wired. Therefore the browser capture cannot demonstrate
   unfilled observed holes following the same camera actions; this is a
   blocker for the Day 24 comparison-view acceptance criterion.
2. **Generated-region label overlaps the stats overlay in the imagined pane
   (owner: Omkarnadh frontend).** At 1280x900, the pane width is 450.25px
   (`stageFrame` 448.25px). In `02_turn_left` (and the other generated states),
   generated label rect is `left=525.640625 top=157.796875 right=845.640625
   bottom=220.640625 width=320 height=62.84375`; stats overlay rect is
   `left=525.640625 top=157.796875 right=941.890625 bottom=253.796875
   width=416.25 height=96`. Overlap is the full label
   `320 x 62.84375 = 20110 px²`. Both are anchored at top 14px (`left: 16px`
   for the generated label, `right: 16px` for the stats overlay); the stats
   overlay's `max-width: calc(100% - 32px)` makes it span 416.25px across the
   narrow imagined pane and collide with the generated label.
3. **`PICK_OBJECT` frame metadata action stays the previous camera action
   (owner: Vinesh backend).** `PICK_OBJECT` was acked (`seq=3`,
   `accepted=true`) and the held UI showed `PICK OBJECT`, but no frame metadata
   with `action=PICK_OBJECT` was sent; frames continued reporting
   `action=TURN_LEFT`. Day 23's Agent API reported `action=PICK_OBJECT` on the
   equivalent step, so this is a signaling renderer telemetry gap.

### Backend action checks (RTX 4060, paired config active)

```text
=== check_actions datachannel-only ===
PASS: acks=100 accepted=100 p50=2.50ms p95=3.79ms max=5.88ms
=== upload synthetic scene for check_actions --video ===
{"scene_id":"980bb1baed0543bea2dac0eac46130a3","width":1280,"height":960,"warnings":["FOV assumed: no usable EXIF focal length and sensor width; using ~65° horizontal field of view."]}
scene_id=980bb1baed0543bea2dac0eac46130a3
=== check_actions --video ===
PASS: acks=100 accepted=100 p50=1.24ms p95=2.11ms max=3.02ms
SCENE: frames=22 resolution=512x512 fps=10.2 action_to_frame_ms(count=3,p50=86.3,p95=123.0,max=123.0) probe_ack_max=7.37ms labels=["no generated region (mask empty; observed geometry preserved)", "unobserved renderer region (refinement pending; observed geometry shown)"]
=== cleanup scene ===
delete_status=404
scene_dir_exists_after=false
```

The `--video` cleanup DELETE returned `404` because the backend already removed
the uploaded scene when the check's last peer disconnected; the scene directory
was absent after the check (`scene_dir_exists_after=false`), so this is expected
auto-cleanup, not a check failure.

### Artifact checks

```text
$ git check-ignore -v backend/uploads/day24_comparison/day24_capture.py backend/uploads/day24_comparison/day24_capture.json backend/uploads/day24_comparison/day24_capture.log backend/uploads/day24_comparison/day24_00_initial_1280x900.png backend/uploads/day24_comparison/day24_02_turn_left_1280x900.png backend/uploads/day24_comparison/day24_host_facts.json backend/uploads/day24_comparison/day24_checks_4060.log backend/uploads/sample/source.png models/checkpoints/dit_hm3d_cd.pt
.gitignore:31:backend/uploads/	backend/uploads/day24_comparison/day24_capture.py
.gitignore:31:backend/uploads/	backend/uploads/day24_comparison/day24_capture.json
.gitignore:31:backend/uploads/	backend/uploads/day24_comparison/day24_capture.log
.gitignore:31:backend/uploads/	backend/uploads/day24_comparison/day24_00_initial_1280x900.png
.gitignore:31:backend/uploads/	backend/uploads/day24_comparison/day24_02_turn_left_1280x900.png
.gitignore:31:backend/uploads/	backend/uploads/day24_comparison/day24_host_facts.json
.gitignore:31:backend/uploads/	backend/uploads/day24_comparison/day24_checks_4060.log
.gitignore:31:backend/uploads/	backend/uploads/sample/source.png
.gitignore:26:models/checkpoints/	models/checkpoints/dit_hm3d_cd.pt

$ git ls-files backend/uploads models/checkpoints dataset/processed/latents
(empty)

$ git status --short
 M docs/week4/EVALUATION.md
```

### Blockers and not measured

- Left observed geometry is not rendered or wired to the WebRTC stream in this
  tree; the observed pane only shows the static unavailable-fixture fallback, so
  observed-hole-following-camera behavior remains unverified in the browser
  pending Omkarnadh/Vinesh's fixture/stream integration.
- The generated-region label overlaps the stats overlay at 1280x900 (20110 px²
  overlap), so the clean two-pane label layout is not accepted until fixed.
- `PICK_OBJECT` frame metadata lacks the pick action label despite an accepted
  ack and UI readout.
- No manual visual QC was performed (automated-only capture); no video recording
  was made (PNG viewport screenshots + JSON evidence only); no additional
  viewports were captured; no git push or PR was created for this Day 24 work
  (held per instruction).
