# WorldForge — Action-Conditioned DiT Model Card (Week 3)

## 1. Component Roles & Scope

- **Camera control (`backend/app/render.py`)**: The CPU splat renderer (`SceneGeometry` + `CameraPose`) guarantees exact camera motion (`0.25 m` forward/backward, `30 deg` left/right yaw, `RESET`).
- **Hole refinement (`models/dit/`)**: `ActionConditionedDiT` refines **unobserved regions** (disocclusion and out-of-frustum holes marked by `backend/app/hole_mask.py`). **The DiT does not generate the world alone**; observed pixels from the renderer are preserved verbatim.
- **Selected refinement path (Week 3)**: **4-step consistency distillation** of the 5,000-step `dit_hm3d.pt` teacher (`models/checkpoints/dit_hm3d_cd.pt`, trained on the aligned 4-point schedule `[999, 666, 333, 0]`). Legacy 8-step DDIM with `dit_hm3d.pt` remains the fallback. **3-step consistency is not selected**: its official held-out eval is slightly below 4-step, its production-style SSIM is worse than the 8-step teacher, and its production-wired latency gain is small and inconsistent across runs (see §7). 1-2-step consistency and reduced-step DDIM failed the quality gate.
- **No physics or object-state claims**: Synthesized hole pixels are explicitly labelled as generated (`generated_label` in `models/dit/refine.py` and `backend/app/refinement.py`). `PICK_OBJECT` is an imagined action label only and does not modify object state or simulate physics/robotics.

## 2. Architecture (`models/dit/model.py`)

- **Model class**: `ActionConditionedDiT` configured via `DiTConfig` (pure PyTorch `nn.Module`, zero pretrained DiT download).
- **Parameterisation**: `prediction_type = "epsilon"` (DDPM linear beta schedule `1e-4 -> 0.02`, `1000` timesteps). The consistency student is the same network trained with an EDM-style consistency objective; it is not a separate architecture.
- **Tensor contract** (preserves frozen Week 1 SD VAE latent schema):
  - `context`: `[B, N, 4, 16, 16]` (or unbatched `[N, 4, 16, 16]`, `N=4` default, `float32`)
  - `action`: `[B]` canonical `int64` index in `0..7`
  - `noisy_target`: `[B, 4, 16, 16]` (`float32`), `timestep`: `[B]`
  - Output: predicted noise `[B, 4, 16, 16]` (`[4, 16, 16]` unbatched)
- **Configurations**:
  - Production scaffold (`models/dit/smoke.py`, `train.py`, teacher and student): `hidden_dim=256`, `depth=6`, `num_heads=8`, `patch_size=2` (`7,395,344` parameters).
  - Compact CPU smoke config (`models/dit/train.py` tests): `hidden_dim=128`, `depth=4`, `num_heads=4`, `patch_size=2` (`1,269,008` parameters).
- **Blocks**: Shared `Conv2d(4, hidden_dim, kernel_size=2, stride=2)` patchification across context + target frames (`64` patches/frame), learnable spatial + frame positional embeddings, and `_AdaLNDiTBlock` transformer layers modulated by `timestep_mlp + action_embed`.

## 3. Action Conditioning & Live Loop (`models/dit/action_loop.py`, `backend/app/refinement.py`)

- **Embedding**: `nn.Embedding(8, hidden_dim)` for canonical actions (`NONE/NOOP=0`, `MOVE_FORWARD=1`, `MOVE_BACKWARD=2`, `TURN_LEFT=3`, `TURN_RIGHT=4`, `PICK_OBJECT=5`, `STOP=6`, `RESET=7`), injected into every AdaLN block and added to target-frame tokens. Invalid indices (`< 0` or `>= 8`) and non-integer dtypes are rejected.
- **Live loop wiring**: DataChannel `_action_ack` -> `ActionQueue` (`backend/app/actions.py`) -> `CameraPose` -> `SceneGeometry.render` (`512x512`) -> `pixel_hole_mask` / `latent_hole_mask` (`16x16`) -> `LatentContextBuffer` (`[4, 4, 16, 16]` via `SDVAE`) -> `refine_latents` -> `decode_refined_frame` -> composited `512x512` frame (`backend/app/refinement.py` uses the same `load_checkpoint` / `refine_latents` / `decode_refined_frame` hooks inside `SceneVideoTrack`).
- **Configuration and metadata**:
  - `WORLDFORGE_DIT_CHECKPOINT`: checkpoint path.
  - `WORLDFORGE_NUM_INFERENCE_STEPS`: `4` for the selected consistency student; `8` default for the legacy DDIM teacher. `3` is evaluated but not selected.
  - `WORLDFORGE_HISTORY_NOISE_STD`: keep `0.0` (ablation on RTX 4060 showed `0.05` does not reduce drift).
  - `WORLDFORGE_REFINEMENT_SAMPLER`: `auto` default resolves from checkpoint metadata (`ddim` for legacy teacher, `consistency` for the student); `ddim`/`consistency` can override.
  - `HoleRefiner(sampler="auto"|"ddim"|"consistency")` forwards `history_noise_std` to `refine_latents` and reports `sampler`, `num_inference_steps`, `refine_ms`, `elapsed_ms`, and seed in frame metadata.
- **Action-swap evidence** (reloaded checkpoints on identical `ep_1001.npz` context, `TURN_LEFT=3` vs `TURN_RIGHT=4`):
  - Teacher `dit_hm3d.pt` (`models.dit.checkpoint`): `exact_match=True`, `out_a_mean=0.004321`, `out_b_mean=0.017081`, `max_abs_diff=0.160766`, `mean_abs_diff=0.043111`, `l2_diff=1.767613`.
  - Official student `dit_hm3d_cd.pt` (`models.dit.checkpoint`): `exact_match=True`, `out_a_mean=-0.014898`, `out_b_mean=-0.018008`, `max_abs_diff=0.156218`, `mean_abs_diff=0.038561`, `l2_diff=1.566666`.

## 4. Training Data (`dataset/raw/hm3d`, `dataset/metadata/hm3d_split.json`)

- **Environment**: `habitat/hm3d-minival`, `128x128` RGB frames at `10` FPS, encoded with frozen `stabilityai/sd-vae-ft-mse` (`latent_scale=0.18215`, `(60, 4, 16, 16)` `float32` per episode).
- **Scene-disjoint split** (`30` episodes, `1,800` frames total; latents remain gitignored under `dataset/processed/latents/`):
  - `train`: `7` scenes (`00800-TEEsavR23oF` through `00806-tQ5s4ShP627`), `21` episodes (`ep_1001`-`ep_1021`), `1,260` frames (`1,176` `N=4` context windows).
  - `val` (held-out): `3` scenes (`00807-rsggHU7g7dh`, `00808-y9hTuugGdiq`, `00809-Qpor2mEya8F`), `9` episodes (`ep_1022`-`ep_1030`), `540` frames (`504` `N=4` context windows).
- Official HM3D `val` split was not downloaded; held-out numbers below use the recorded minival subset.

## 5. Local Checkpoints & Training (`models/dit/train.py`, `models/dit/train_consistency.py`)

Checkpoints stay local under gitignored `models/checkpoints/` and are not committed. Training checkpoints store `model_state_dict`, `optimizer_state_dict`, `config`, `step`, `losses`, `final_loss`, `seed`, `episodes`, `data_list`, and `"sampler": "ddim"`; consistency students additionally store `ema_state_dict`, `teacher_checkpoint`, `teacher_step`, `student_steps`, `n_timesteps`, `schedule`, `lr`, `batch_size`, `ema_decay`, `train_s`, `"sampler": "consistency"`, and `sigma_data`. Legacy checkpoints without `sampler`/`sigma_data` load as `ddim`/`0.7`.

| Local Checkpoint (gitignored) | Size | SHA256 | Train Data | Steps | Details |
|---|---|---|---:|---:|---|
| `models/checkpoints/dit_hm3d.pt` (teacher / fallback) | `88,881,074` bytes (`84.76 MB`) | `554bd9e975ed1affcc6c569661e6659bfa645e971d48a139cbf965fd76bab9be` | 21 train episodes (`1,176` windows) | `5,000` | `seed=42`, `final_loss=0.206320`, `sampler` defaults to `ddim`, `sigma_data=0.7`, RTX 4060 training (`0.0415 s/step`) |
| **`models/checkpoints/dit_hm3d_cd.pt`** (official consistency student, aligned grid) | **`59,237,952` bytes (`56.49 MB`)** | **`bd32c7d6050ab25ebcf7afe3c8b5d07442633eff3340aae17a5c2883522e053c`** | 21 train episodes (`1,176` windows) | `2,000` | `seed=42`, `sampler=consistency`, `sigma_data=0.7`, `n_timesteps=3`, `schedule=[999, 666, 333, 0]` (matches 4-step inference), `lr=3e-5`, `batch_size=32`, `ema_decay=0.995`, `final_loss=0.363047`, `train_s=440.2` (~7.3 min) on RTX 4060 |

The earlier mismatched `n_timesteps=4` run (`59,237,502` bytes, SHA256 `0b10461bfb70b2c027cdfa9efd7a9e90576ef691de5641c0a5c42aef6853097f`, schedule `[999, 749, 500, 250, 0]`, `final_loss=0.222450`, `train_s=355.4`) is archived locally as `models/checkpoints/dit_hm3d_cd_n4.pt` and is superseded; see the schedule-convention note in §6 and the comparison in `docs/week3/EVALUATION.md` Day 18.

Command for the official consistency student:

```bash
conda activate worldforge311
python -u -m models.dit.train_consistency \
  --device cuda --steps 2000 --batch-size 32 --lr 3e-5 --seed 42 \
  --n-timesteps 3 --ema-decay 0.995 --sigma-data 0.7 --log-every 100 \
  --out-dir models/checkpoints --checkpoint-name dit_hm3d_cd.pt
```

`models/checkpoints/dit_hm3d_smoke.pt` remains a local Week 2 CPU smoke artifact and is not used by production. Repro check:

```text
Checkpoint: models/checkpoints/dit_hm3d_cd.pt (59,237,952 bytes)
Metadata: step=2000, seed=42, episodes=21
Config: {'in_channels': 4, 'latent_size': 16, 'patch_size': 2, 'context_frames': 4, 'max_context_frames': 16, 'num_actions': 8, 'hidden_dim': 256, 'depth': 6, 'num_heads': 8, 'mlp_ratio': 4.0, 'dropout': 0.0, 'prediction_type': 'epsilon'}
Reload check: exact_match=True, eval_shape=(1, 4, 16, 16), eval_mean=-0.014898
Action swap (3 vs 4): out_a_mean=-0.014898, out_b_mean=-0.018008, max_abs_diff=0.156218, mean_abs_diff=0.038561, l2_diff=1.566666
```

## 6. Refinement Interface (`models/dit/refine.py`)

- `downsample_hole_mask(hole_mask, latent_size=16)`: accepts `[16, 16]` latent boolean masks or pixel masks (`128x128` via `8x` max-pool, `512x512` via `32x` max-pool matching `backend/app/render.py` background `(12, 13, 14)`).
- `consistency_x0(model, context, action, noisy_target, timestep, alphas_cumprod, sigma_data=0.7)`: EDM-style consistency output `f_theta(x_t, t) -> x0` with `c_skip = sigma_data^2 / (sigma^2 + sigma_data^2)` and `c_out = sigma * sigma_data / sqrt(sigma^2 + sigma_data^2)`.
- `refine_latents(model, context, action, hole_mask, *, observed_latent=None, renderer_metadata=None, num_inference_steps=8, seed=42, history_noise_std=0.0, sampler=None, sigma_data=None)`: deterministic masked refinement preserving observed latents verbatim (`Outside-hole max abs diff: 0.00000000`) and tagging outputs with `generated_label`. `sampler=None` follows the checkpoint metadata attached by `load_checkpoint` (`ddim` for legacy checkpoints, `consistency` for distilled students); explicit `sampler="ddim"|"consistency"` overrides; `sigma_data` is validated and defaults to model metadata/`0.7`.
- **Schedules** (inference `torch.linspace(999, 0, steps=num_inference_steps)` int64):
  - 4-step consistency (selected): `[999, 666, 333, 0]`
  - 3-step consistency (not selected): `[999, 499, 0]`
  - 8-step DDIM: `[999, 856, 713, 570, 428, 285, 142, 0]`
  Consistency steps use fresh noise `z` at intermediate steps, observation blending, and preserve observed pixels verbatim; repeated runs with the same seed are deterministic. The CLI accepts `--sampler auto|ddim|consistency`; metadata includes `sampler`, and `sigma_data` for consistency.
- **Training-vs-inference schedule convention:** `models.dit.train_consistency` defines `--n-timesteps N` as **N transitions over N+1 schedule points** `linspace(999, 0, N+1).round().long()`, while inference `--steps S` uses **S grid points** `linspace(999, 0, S)` (the last is the `t=0` boundary). Therefore `n_timesteps=3` (the default) produces `[999, 666, 333, 0]`, exactly matching 4-step inference; `n_timesteps=4` produces the 5-point grid `[999, 749, 500, 250, 0]`, which was the earlier mismatch. This is locked by `test_consistency_schedule_convention_matches_four_step_inference`.

## 7. Measured Quality & Latency (RTX 4060, Week 3)

Hardware: WSL2 Ubuntu 22.04, conda `worldforge311`, Python `3.11.18`, NVIDIA GeForce RTX 4060 Laptop GPU (`8188 MiB`), `torch 2.4.1+cu121`, `torchvision 0.19.1+cu121`, `transformers 4.57.6`, 1 CUDA device.

### Checkpoint / step pairing

| Checkpoint | `WORLDFORGE_NUM_INFERENCE_STEPS` | `WORLDFORGE_HISTORY_NOISE_STD` | `WORLDFORGE_REFINEMENT_SAMPLER` | Status |
|---|---:|---:|---|---|
| Legacy teacher `dit_hm3d.pt` | 8 | 0.0 | `auto` (-> `ddim`) | Fallback, tested |
| **Consistency student `dit_hm3d_cd.pt`** | **4** | **0.0** | `auto` (-> `consistency`) | **Selected** |
| Consistency student `dit_hm3d_cd.pt` at `steps=3` | 3 | 0.0 | `auto` (-> `consistency`) | Not selected (lower held-out quality, worse production-style SSIM than teacher, small/inconsistent latency gain) |

Backend `HoleRefiner` now enforces pairing via `RefinementPairingError` (PR #68): `dit_hm3d_cd.pt` (`consistency`) requires `steps=4` (other step counts rejected) and `dit_hm3d.pt` (`ddim`) rejects `steps=4` (fails the quality gate; use `8`); mis-paired settings are not quality/latency-measured. Direct calls to `models.dit.refine.refine_latents` retain default `num_inference_steps=8` for legacy fallback/eval.

### Held-out HM3D evaluation (`models.dit.eval_hm3d`)

```bash
python -m models.dit.eval_hm3d \
  --checkpoint models/checkpoints/dit_hm3d_cd.pt \
  --split val --batch-size 16 --eval-refine-samples 9 \
  --steps 4 --device cuda --seed 42
```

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

Official 3-step `eval_hm3d` on the same checkpoint (recorded for completeness; **not selected**):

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

Comparison (same protocol, seed 42, 9 refine samples, 25% right-region hole):

| Path | Full vs VAE PSNR / SSIM | Hole vs VAE PSNR / SSIM | Hole vs raw PSNR / SSIM |
|---|---:|---:|---:|
| 8-step DDIM teacher | 19.2619 dB / 0.695431 | 13.8064 dB / 0.220720 | 13.6508 dB / 0.213507 |
| 4-step DDIM teacher | 18.0371 dB / 0.615953 | 12.9755 dB / 0.228667 | 12.8355 dB / 0.219445 |
| **4-step consistency student (official aligned grid)** | **21.8195 dB / 0.768787** | **16.3473 dB / 0.337820** | **16.2068 dB / 0.324169** |
| 3-step consistency student (official, not selected) | 21.6876 dB / 0.758805 | 16.2450 dB / 0.334647 | 16.0860 dB / 0.321117 |
| Scratch 4-step consistency student (selection screen) | 21.1558 dB / 0.756575 | 15.5602 dB / 0.268365 | 15.4495 dB / 0.257811 |
| Scratch 3-step consistency student (selection screen) | 20.6978 dB / 0.746756 | 15.0666 dB / 0.236823 | 14.8961 dB / 0.226949 |

The official aligned-grid 4-step student beats the 8-step DDIM teacher by
`+2.5576 dB` full-frame PSNR / `+0.073356` SSIM and `+2.5409 dB` hole PSNR /
`+0.117100` hole SSIM. Scratch 1-2-step students failed the gate (best 1-step
full PSNR `17.03 dB`, hole PSNR `11.56 dB`, hole SSIM `0.0957`).

**Schedule-mismatch comparison** (same 2000 steps / batch 32 / lr `3e-5` / seed
42 / teacher / train episodes): the mismatched `n_timesteps=4` run measured
held-out 4-step `21.1304 dB / 0.756372` full and `15.5344 dB / 0.267235` hole,
rollout H=30 `0.492733 ± 0.047553` MSE / `0.177494 ± 0.005143` drift, H=100
`0.521626 ± 0.075691` / `0.182654 ± 0.014270`, and production-style full/hole
SSIM `0.446259 / -0.082608`. The aligned `n_timesteps=3` grid is better on
held-out eval, production-style quality and H=30 rollout, mixed on H=100
(worse latent MSE/drift and lower full PSNR, higher SSIM); it was adopted as
official and all evidence was re-run on it.

### Production-style held-out check (real `HoleRefiner`, ~50% right-half hole)

Target = held-out VAE frame at `128x128` with right half painted renderer
background `(12, 13, 14)`, through real `HoleRefiner` (128 resize -> SDVAE
encode -> refine -> SDVAE decode -> hole-only composite), 9 samples, seed 42,
action `TURN_LEFT`, official aligned-grid student:

| Path | Full vs VAE PSNR / SSIM | Hole vs VAE PSNR / SSIM |
|---|---:|---:|
| 8-step DDIM teacher | 10.0963 dB / 0.448467 | 7.0860 dB / -0.079321 |
| 4-step DDIM teacher | 9.7326 dB / 0.431530 | 6.7223 dB / -0.110008 |
| **4-step consistency student** | **11.9645 dB / 0.458313** | **8.9542 dB / -0.058434** |
| 3-step consistency student (not selected) | 12.4054 dB / 0.412763 | 9.3952 dB / -0.157345 |

Caveat: fidelity under production conditioning on held-out latents, not
ground-truth real rendered-hole quality. Hole SSIM is negative for all paths;
the 4-step student's full and hole SSIM are slightly better (less negative for
the hole) than the 8-step teacher on this protocol, while 3-step SSIM is
clearly worse than the teacher despite higher hole PSNR.

### 30/100-step rollout (`models.dit.rollout_eval`)

Seed 42, held-out `val`, start index 3, `post_gt_policy=repeat_last`,
`history_noise_std=0.0`, official aligned-grid checkpoint:

| Horizon | Path | latent MSE | drift | vs VAE full / 25%-region | vs raw full / 25%-region |
|---|---:|---:|---:|---|---|
| H=30 | **4-step consistency student** | `0.478557 ± 0.073141` | `0.086535 ± 0.020720` | `14.93 dB / 0.2955`; `15.87 dB / 0.3676` | `14.75 dB / 0.2805`; `15.73 dB / 0.3539` |
| H=100 | **4-step consistency student** | `0.618420 ± 0.148316` | `0.156827 ± 0.066466` | `13.45 dB / 0.3122`; `14.19 dB / 0.3595` | `13.30 dB / 0.2963`; `14.06 dB / 0.3442` |
| H=30 | 8-step DDIM teacher | `1.845455 ± 0.516533` | `1.860918 ± 0.434118` | `10.92 dB / 0.0909`; `11.15 dB / 0.1062` | `10.86 dB / 0.0874`; `11.11 dB / 0.1032` |
| H=100 | 8-step DDIM teacher | `2.288544 ± 0.409806` | `2.958550 ± 0.696026` | `9.45 dB / 0.0574`; `9.65 dB / 0.0693` | `9.40 dB / 0.0551`; `9.61 dB / 0.0672` |

Episodes have 60 frames, so H=30 has 30 grounded steps and H=100 has 56 grounded
followed by 44 unsupervised steps. 3-step consistency rollout was not measured.

History-noise ablation (teacher `dit_hm3d.pt`, 8-step DDIM, `val`, seed 42):

| `history_noise_std` | H=30 latent MSE | H=30 drift | H=100 latent MSE | H=100 drift |
|---:|---:|---:|---:|---:|
| `0.0` | `1.845455 ± 0.516533` | `1.860918 ± 0.434118` | `2.288544 ± 0.409806` | `2.958550 ± 0.696026` |
| `0.05` | `1.835543 ± 0.503137` | `1.861266 ± 0.440735` | `2.268622 ± 0.380464` | `2.960844 ± 0.724381` |

`history_noise_std=0.0` is kept (`0.05` gives no drift benefit). Re-running all four `eval_hm3d` and `rollout_eval` commands on the merged tree (Day 20) reproduced all quality/drift numbers identically (`dit_refine_mean` / median / elapsed: `69.51 / 55.59 / 5790.89 ms` student eval, `92.36 / 93.01 / 5948.90 ms` teacher eval, `45.15s` / `76.20s` rollout).

### Production-wired latency (`512x512`, uploaded scene, RTX 4060)

Interleaved benchmark, 12 rounds per config, real `HoleRefiner` + production
`refine_latents` (no monkeypatch), pixel hole fraction `0.4766`, official
aligned-grid student:

| Config | `refine_ms` median (mean) | `elapsed_ms` median (mean) | Wall+sync median (mean) |
|---|---:|---:|---:|
| 8-step DDIM teacher | 58.28 ms (60.46) | 120.70 ms (126.83) | 132.78 ms (141.19) |
| 4-step DDIM teacher | 34.72 ms (37.48) | 91.15 ms (99.08) | 104.19 ms (113.19) |
| **4-step consistency student** | **36.85 ms (38.45)** | **101.68 ms (104.31)** | **114.76 ms (117.40)** |
| 3-step consistency student (not selected) | 28.43 ms (33.12) | 92.79 ms (96.31) | 106.34 ms (110.46) |

Versus 8-step DDIM in this run, the 4-step consistency student reduces median
`refine_ms` by `36.8%`, median `elapsed_ms` by `15.8%`, and median wall+sync by
`13.6%` (`~1.16x` median wall; mean wall `~1.20x`). An earlier official run
with the mismatched `n_timesteps=4` checkpoint measured `38.79 ms` / `107.37 ms`
/ `120.81 ms` vs `75.62 ms` / `154.93 ms` / `168.68 ms` for the teacher
(`~1.40x` median wall), and an earlier scratch run measured `~1.21x` wall.
Laptop 4060 timings are noisy across runs (even the teacher median moved from
`75.62` to `58.28 ms`). Honest summary: **~1.15-1.4x total median speedup**,
refine loop roughly `1.6-1.8x` faster, **not 2x end-to-end**. 3-step vs 4-step
is small and inconsistent across runs (earlier run: 3-step slower; this run:
`106.34` vs `114.76 ms` median wall), so 4-step is selected on quality. Turn-step
refinement is still ~100-115 ms median plus rendering/queueing, so it is not a
guaranteed 100 ms / 10 FPS action loop; the browser stream itself runs at 10 FPS.

### Live WebRTC and real browser acceptance

- **Live probe** (real `uvicorn backend:app` + aiortc on RTX 4060, paired env
  config, aligned-grid official checkpoint, scratch
  `backend/uploads/distill_test/live_webrtc_acceptance.py`):
  health `ok`, scene activated, 30 frames received, `TURN_LEFT` ack accepted,
  refined metadata `filled=true`, `reason=refined`, `pixel_fraction=0.4766`,
  `num_inference_steps=4`, `sampler=consistency`, `seed=42`, `refine_ms=881.794`
  (first refined turn, not steady-state); observed-pixel geometry sanity `ok`
  (`observed_mean_abs_diff_vs_render=1.839`).
- **Browser acceptance (RTX 4060 headless Chrome 159 via Playwright)**:
  - Selected-path viewport verification (PR #69, `steps=4`, `sampler=consistency`, `history_noise_std=0.0`): passed across explicit `1280x720`, `1280x900`, and `1280x1080` viewports (`4 steps · <ms> ms` matching metadata, `0` console/page/network errors, `0.0 px` layout shift, plus manual visual QC of those 3 captures).
  - Day 20 automated matrix (PR #71): 15-run matrix across 5 approved images × 3 viewports (`1280x720`, `1280x900`, `1280x1080`) passed automation checks (no manual visual QC of that matrix).
  - Earlier Day 18 capture verified `TURN_LEFT` -> `Generated region · 48% of view` with `generated (DiT hole refinement; unobserved regions synthesized, not ground truth)`. Full evidence in `docs/week3/EVALUATION.md`.

## 8. Explicit Gaps & Unmeasured Items

- **Official HM3D `val` split**: not downloaded; held-out evidence uses the recorded minival subset (`ep_1022`-`ep_1030`).
- **Converged training quality**: 5,000-step teacher and 2,000-step consistency student are finite-budget runs, not full convergence.
- **Real rendered-hole ground truth**: not measured; production-style ~50% hole evaluation has negative hole SSIM for all paths (`-0.058434` student 4-step vs `-0.079321` teacher 8-step). Live/browser acceptance verifies labels, metadata, observed-region preservation, and harness behavior, not perceptual quality of generated holes.
- **Mis-paired steps / rejected configs**: `RefinementPairingError` rejects mis-paired configs; student at `steps=8` is unmeasured; 3-step student was evaluated and **not selected** (rollout unmeasured); 1–2-step consistency and 4/3/2-step DDIM failed the quality gate.
- **Object permanence / ground-truth rollout beyond 60 frames**: recorded episodes have 60 frames (`56` grounded steps); `H=100` uses 44 unsupervised `repeat_last` steps; rollouts beyond `H=100` and per-episode breakdowns are not printed/measured.
- **3D causal VAE / video input**: not started for Week 3 DiT (`CogVideoVAE` remained an isolated Week 1 experiment; DiT still uses 2D framewise SD VAE `latent_scale=0.18215`, `temporal factor = 1`).
- **Depth model scope**: production uses the cleared Apache-2.0 `depth-anything/DA3METRIC-LARGE` on RTX 4060 (`Depth-Anything-V2-Small-hf` fallback).
- **CPU fallback gate**: out of scope (production/testing is RTX 4060 only); repo tests run on tiny CPU synthetic models.
- **Manual visual QC & steady-state RTT**: manual visual QC covers only the 3 PR #69 captures (not a manual human interactive browser session, non-Chromium/mobile browsers, or the Day 20 15-run matrix); steady-state browser RTT uses the wired `HoleRefiner` benchmark rather than the live probe's cold first turn.
- **Checkpoint handoff**: `dit_hm3d.pt` and `dit_hm3d_cd.pt` stay local/gitignored under `models/checkpoints/` and are not committed; distribution remains an open lead decision (`models/dit/train_consistency.py` + metadata is the reproduce path).

## 9. Week 4 Draft Notes — Headless Adapter, Async Cadence & Observed Separation

Week 4 extends the frozen Week 3 consistency-student path without changing the
model architecture, latent contract `(4, 16, 16)`, canonical actions `0..7`, or
checkpoint training recipe.

### Headless Refinement Adapter & Pairing (`models/dit/headless.py`, `backend/app/agent_api.py`)

- `HeadlessRefinementAdapter` wraps `backend.app.refinement.HoleRefiner` and
  `models.dit.refine.refine_latents` for headless `WorldForgeEnv` and offline
  rollout harnesses without duplicating sampler or masking logic.
- **Pairing rules enforced across headless and live paths**:
  - Official consistency student (`dit_hm3d_cd.pt`):
    `WORLDFORGE_NUM_INFERENCE_STEPS=4`, `WORLDFORGE_HISTORY_NOISE_STD=0.0`,
    `WORLDFORGE_REFINEMENT_SAMPLER=auto` -> resolves to `consistency`.
  - Legacy teacher fallback (`dit_hm3d.pt`): `num_inference_steps=8`,
    `history_noise_std=0.0`, `sampler="auto"` -> resolves to `ddim`.
  - `models.dit.refine.refine_latents` and `Settings.num_inference_steps` keep
    the safe `8`-step fallback default; official student paths set `steps=4`
    explicitly. Mis-paired configurations (`student + 8`, `student + 3`,
    `teacher + 4`) raise `RefinementPairingError`.
- **Modes & fallbacks**:
  - `refine=False` (observed-only mode) never instantiates `HoleRefiner` or runs
    `ActionConditionedDiT`; every pixel matches raw `SceneGeometry.render`, holes
    remain painted `(12, 13, 14)`, `generated_mask` is all `False`, and
    metadata records `reason="observed_only"`, `filled=False`,
    `num_inference_steps=None`, `sampler=None`, and
    `label="observed geometry only (refinement disabled; no generated pixels)"`.
  - Absent checkpoints return the observed frame with `filled=False` and
    `reason="model_unavailable"` (`MODEL_UNAVAILABLE_LABEL`) rather than
    crashing or faking fills.
- **Determinism**: fixed `seed`, fixture scene, and action sequence produce
  byte-identical frames, masks, and stable metadata (excluding wall-clock
  `elapsed_ms` and `refine_ms`). Verified on RTX 4060 CUDA and CPU synthetic
  runs in `docs/week4/EVALUATION.md` (CPU and CUDA refined outputs match
  internally per device and are not bitwise equal across devices).

### Async Cadence at Higher Geometry FPS (`backend/app/render.py`)

Measured RTX 4060 facts from `docs/models/DIT.md` §7 and `docs/week4/EVALUATION.md`:

| Path / Component | Host / Resolution | Measured Latency / Cadence | Source |
|---|---|---|---:|
| Geometry `SceneGeometry.render` + `pixel_hole_mask` | 4060 host (CPU NumPy), `512x512` | `26.117 ms` p50, `32.888 ms` p95 (`render` `20.288 ms` p50) | `EVALUATION.md` Day 22 |
| `WorldForgeEnv` (`refine=False`, observed-only) | 4060 host, `512x512` | `17.4`–`25.0 ms` per frame (`363.0`–`374.6 ms` / 10 frames) | `EVALUATION.md` Day 23 |
| `WorldForgeEnv` (`refine=True`, paired student `steps=4`) | RTX 4060 CUDA, `512x512` | Steady `refine_ms=30.385`–`42.118 ms`, `elapsed_ms=93.391`–`142.566 ms` (cold first turn `refine_ms=459.8 ms` / `elapsed_ms=9958.233 ms`) | `EVALUATION.md` Day 23 |
| Wired `HoleRefiner` interleaved bench (4-step student) | RTX 4060 CUDA, `512x512` | `refine_ms=36.85 ms` p50, `elapsed_ms=101.68 ms` p50, `114.76 ms` wall+sync p50 (~8–9 updates/s ceiling) | `DIT.md` §7 |
| Live WebRTC `check_actions --video` (paired student `steps=4`) | RTX 4060 host, `512x512` | `22` frames at `10.2 fps`, `action_to_frame_ms` p50 `86.3 ms` / p95 `123.0 ms`; DataChannel acks `1.24 ms` p50 | `EVALUATION.md` Day 24 |

- **Why refinement stays asynchronous**: at 30 FPS geometry (`33.3 ms` per frame),
  synchronous 4-step refinement (`~100–142 ms` total / `114.76 ms` Week 3 wall+sync
  median) cannot finish inside every geometry frame. `SceneVideoTrack` therefore
  renders geometry on every tick without waiting for DiT and dispatches refinement
  to a single background worker:
  - `_pending_job` holds at most one coalesced latest-pose job while
    `_worker_active` is `True`, preventing unbounded queue growth when camera
    FPS exceeds DiT throughput.
  - `_completed_results` caches at most 16 pose entries and evicts older ones.
  - `_clear_refinement_state()` increments `_refinement_generation` and clears
    `_completed_results` / `_pending_job` on `RESET`, discarding stale in-flight
    fills while allowing post-`RESET` poses to be refined cleanly.
- **Stream config status**: `SceneVideoTrack` and `ObservedGeometryTrack` accept
  explicit `width`, `height`, and `fps` constructor parameters (verified at `30`
  FPS on CPU tests with synthetic scenes/refiners); `backend/app/config.py`
  (`Settings`) currently exposes DiT settings (`WORLDFORGE_DIT_CHECKPOINT`,
  `WORLDFORGE_NUM_INFERENCE_STEPS`, `WORLDFORGE_HISTORY_NOISE_STD`,
  `WORLDFORGE_REFINEMENT_SAMPLER`), while env-configurable stream `width`/`height`/`fps`
  remains pending backend wiring (`GET /api/config` returns `video_fps: 10`).

### Labelled Metadata & Observed Comparison Semantics

- Every `SceneVideoTrack` / `WorldForgeEnv` / `HeadlessRefinementAdapter` frame
  carries explicit `generated` metadata:
  - `mask_empty`: `filled=False`, `label=NO_HOLE_LABEL`, raw observed geometry.
  - `refining`: `filled=False`, `label=PENDING_LABEL`, emitted on geometry ticks
    while the async worker is running so frames never block.
  - `refined`: `filled=True`, `label=GENERATED_REGION_LABEL`, composites only
    `pixel_hole_mask` (`~holes` preserved verbatim), with `num_inference_steps`,
    resolved `sampler`, `refine_ms`, `elapsed_ms`, and `seed`.
  - `refinement_failed` / `model_unavailable`: `filled=False` fallbacks leaving
    observed geometry intact without faking fills.
- **No leakage into observed geometry or history**:
  - `HoleRefiner` encodes only the current observed renderer frame (`~holes` +
    `(12, 13, 14)` holes), never prior refined pixels; `ActionConditionedLoop`
    pushes only raw observed VAE latents into `LatentContextBuffer` and clears on
    `RESET`; `SceneGeometry` arrays are never mutated.
  - `ObservedGeometryTrack` (`mode=compare` in `backend/app/signaling.py`)
    mirrors `primary.camera_pose_snapshot()` at the same `width`/`height`/`fps`
    and calls `SceneGeometry.render` directly without consuming `ActionQueue` or
    touching `HoleRefiner`, leaving `(12, 13, 14)` holes unfilled.
- **Open Day 24 capture defects noted in `docs/week4/EVALUATION.md`**: at the
  Day 24 browser capture commit (before `ObservedGeometryTrack` UI integration),
  the left pane still showed the static `Observed fixture unavailable` fallback,
  the generated-region label overlapped the stats overlay at `1280x900`, and
  `PICK_OBJECT` updated UI readout/ack without updating WebRTC frame metadata `action`.

### Explicit Week 4 Non-Claims

- **No 30 FPS generative refinement**: DiT refinement is asynchronous and runs at
  sub-geometry cadence (`~8–9` updates/s ceiling from `114.76 ms` RTX 4060 wall+sync
  median; `86.3`–`142.6 ms` across Day 23/24 single-process/probe runs). Geometry
  ticks during refinement carry `PENDING_LABEL`, not generated pixels.
- **No real-world ground truth**: the left comparison pane (`Ground Truth` /
  `Observed geometry / reconstruction`) displays unrefined single-photo mesh
  renders with unfilled `(12, 13, 14)` holes, not metric real-world ground truth.
- **No reward, physics, or persistent object state**: `WorldForgeEnv` always
  returns `reward=0.0`, `PICK_OBJECT` is an imagined label only, and unobserved
  fills synthesize visually plausible pixels without causal 3D world permanence.

