# WorldForge — Action-Conditioned DiT Model Card (Week 3)

## 1. Component Roles & Scope

- **Camera control (`backend/app/render.py`)**: The CPU splat renderer (`SceneGeometry` + `CameraPose`) guarantees exact camera motion (`0.25 m` forward/backward, `30 deg` left/right yaw, `RESET`).
- **Hole refinement (`models/dit/`)**: `ActionConditionedDiT` refines **unobserved regions** (disocclusion and out-of-frustum holes marked by `backend/app/hole_mask.py`). **The DiT does not generate the world alone**; observed pixels from the renderer are preserved verbatim.
- **Selected refinement path (Week 3)**: **4-step consistency distillation** of the 5,000-step `dit_hm3d.pt` teacher (`models/checkpoints/dit_hm3d_cd.pt`). **3-step consistency** is the documented faster alternative. Legacy 8-step DDIM with `dit_hm3d.pt` remains the fallback. 1-2-step consistency and reduced-step DDIM failed the quality gate.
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
  - `WORLDFORGE_NUM_INFERENCE_STEPS`: `4` for the selected consistency student, `3` for the faster alternative, `8` default for the legacy DDIM teacher.
  - `WORLDFORGE_HISTORY_NOISE_STD`: keep `0.0` (ablation on RTX 4060 showed `0.05` does not reduce drift).
  - `WORLDFORGE_REFINEMENT_SAMPLER`: `auto` default resolves from checkpoint metadata (`ddim` for legacy teacher, `consistency` for the student); `ddim`/`consistency` can override.
  - `HoleRefiner(sampler="auto"|"ddim"|"consistency")` forwards `history_noise_std` to `refine_latents` and reports `sampler`, `num_inference_steps`, `refine_ms`, `elapsed_ms`, and seed in frame metadata.
- **Action-swap evidence** (reloaded checkpoints on identical `ep_1001.npz` context, `TURN_LEFT=3` vs `TURN_RIGHT=4`):
  - Teacher `dit_hm3d.pt` (`models.dit.checkpoint`): `exact_match=True`, `out_a_mean=0.004321`, `out_b_mean=0.017081`, `max_abs_diff=0.160766`, `mean_abs_diff=0.043111`, `l2_diff=1.767613`.
  - Official student `dit_hm3d_cd.pt` (`models.dit.checkpoint`): `exact_match=True`, `out_a_mean=-0.013483`, `out_b_mean=-0.013071`, `max_abs_diff=0.152683`, `mean_abs_diff=0.032071`, `l2_diff=1.302227`.

## 4. Training Data (`dataset/raw/hm3d`, `dataset/metadata/hm3d_split.json`)

- **Environment**: `habitat/hm3d-minival`, `128x128` RGB frames at `10` FPS, encoded with frozen `stabilityai/sd-vae-ft-mse` (`latent_scale=0.18215`, `(60, 4, 16, 16)` `float32` per episode).
- **Scene-disjoint split** (`30` episodes, `1,800` frames total; latents remain gitignored under `dataset/processed/latents/`):
  - `train`: `7` scenes (`00800-TEEsavR23oF` through `00806-tQ5s4ShP627`), `21` episodes (`ep_1001`-`ep_1021`), `1,260` frames (`1,176` `N=4` windows).
  - `val` (held-out): `3` scenes (`00807-rsggHU7g7dh`, `00808-y9hTuugGdiq`, `00809-Qpor2mEya8F`), `9` episodes (`ep_1022`-`ep_1030`), `540` frames (`504` `N=4` windows).
- Official HM3D `val` split was not downloaded; held-out numbers below use the recorded minival subset.

## 5. Local Checkpoints & Training (`models/dit/train.py`, `models/dit/train_consistency.py`)

Checkpoints stay local under gitignored `models/checkpoints/` and are not committed. Training checkpoints store `model_state_dict`, `optimizer_state_dict`, `config`, `step`, `losses`, `final_loss`, `seed`, `episodes`, `data_list`, and `"sampler": "ddim"`; consistency students additionally store `ema_state_dict`, `teacher_checkpoint`, `teacher_step`, `student_steps`, `n_timesteps`, `schedule`, `lr`, `batch_size`, `ema_decay`, `train_s`, `"sampler": "consistency"`, and `sigma_data`. Legacy checkpoints without `sampler`/`sigma_data` load as `ddim`/`0.7`.

| Local Checkpoint (gitignored) | Size | SHA256 | Train Data | Steps | Details |
|---|---|---|---:|---:|---|
| `models/checkpoints/dit_hm3d.pt` (teacher / fallback) | `88,881,074` bytes (`84.76 MB`) | `554bd9e975ed1affcc6c569661e6659bfa645e971d48a139cbf965fd76bab9be` | 21 train episodes (`1,176` windows) | `5,000` | `seed=42`, `final_loss=0.206320`, `sampler` defaults to `ddim`, `sigma_data=0.7`, RTX 4060 training (`0.0415 s/step`) |
| **`models/checkpoints/dit_hm3d_cd.pt`** (official consistency student) | **`59,237,502` bytes (`56.49 MB`)** | **`0b10461bfb70b2c027cdfa9efd7a9e90576ef691de5641c0a5c42aef6853097f`** | 21 train episodes (`1,176` windows) | `2,000` | `seed=42`, `sampler=consistency`, `sigma_data=0.7`, `n_timesteps=4`, `schedule=[999, 749, 500, 250, 0]`, `lr=3e-5`, `batch_size=32`, `ema_decay=0.995`, `final_loss=0.222450`, `train_s=355.4` (~5.9 min) on RTX 4060 |

Command for the official consistency student:

```bash
conda activate worldforge311
python -u -m models.dit.train_consistency \
  --device cuda --steps 2000 --batch-size 32 --lr 3e-5 --seed 42 \
  --n-timesteps 4 --ema-decay 0.995 --sigma-data 0.7 --log-every 100 \
  --out-dir models/checkpoints --checkpoint-name dit_hm3d_cd.pt
```

`models/checkpoints/dit_hm3d_smoke.pt` remains a local Week 2 CPU smoke artifact and is not used by production. Repro check:

```text
Checkpoint: models/checkpoints/dit_hm3d_cd.pt (59,237,502 bytes)
Metadata: step=2000, seed=42, episodes=21
Config: {'in_channels': 4, 'latent_size': 16, 'patch_size': 2, 'context_frames': 4, 'max_context_frames': 16, 'num_actions': 8, 'hidden_dim': 256, 'depth': 6, 'num_heads': 8, 'mlp_ratio': 4.0, 'dropout': 0.0, 'prediction_type': 'epsilon'}
Reload check: exact_match=True, eval_shape=(1, 4, 16, 16), eval_mean=-0.013483
Action swap (3 vs 4): out_a_mean=-0.013483, out_b_mean=-0.013071, max_abs_diff=0.152683, mean_abs_diff=0.032071, l2_diff=1.302227
```

## 6. Refinement Interface (`models/dit/refine.py`)

- `downsample_hole_mask(hole_mask, latent_size=16)`: accepts `[16, 16]` latent boolean masks or pixel masks (`128x128` via `8x` max-pool, `512x512` via `32x` max-pool matching `backend/app/render.py` background `(12, 13, 14)`).
- `consistency_x0(model, context, action, noisy_target, timestep, alphas_cumprod, sigma_data=0.7)`: EDM-style consistency output `f_theta(x_t, t) -> x0` with `c_skip = sigma_data^2 / (sigma^2 + sigma_data^2)` and `c_out = sigma * sigma_data / sqrt(sigma^2 + sigma_data^2)`.
- `refine_latents(model, context, action, hole_mask, *, observed_latent=None, renderer_metadata=None, num_inference_steps=8, seed=42, history_noise_std=0.0, sampler=None, sigma_data=None)`: deterministic masked refinement preserving observed latents verbatim (`Outside-hole max abs diff: 0.00000000`) and tagging outputs with `generated_label`. `sampler=None` follows the checkpoint metadata attached by `load_checkpoint` (`ddim` for legacy checkpoints, `consistency` for distilled students); explicit `sampler="ddim"|"consistency"` overrides; `sigma_data` is validated and defaults to model metadata/`0.7`.
- **Schedules** (inference `torch.linspace(999, 0, steps=num_inference_steps)` int64):
  - 4-step consistency: `[999, 666, 333, 0]`
  - 3-step consistency: `[999, 499, 0]`
  - 8-step DDIM: `[999, 856, 713, 570, 428, 285, 142, 0]`
  Consistency steps use fresh noise `z` at intermediate steps, observation blending, and preserve observed pixels verbatim; repeated runs with the same seed are deterministic. The CLI accepts `--sampler auto|ddim|consistency`; metadata includes `sampler`, and `sigma_data` for consistency.

## 7. Measured Quality & Latency (RTX 4060, Week 3)

Hardware: WSL2 Ubuntu 22.04, conda `worldforge311`, Python `3.11.18`, NVIDIA GeForce RTX 4060 Laptop GPU (`8188 MiB`), `torch 2.4.1+cu121`, `torchvision 0.19.1+cu121`, `transformers 4.57.6`, 1 CUDA device.

### Checkpoint / step pairing

| Checkpoint | `WORLDFORGE_NUM_INFERENCE_STEPS` | `WORLDFORGE_HISTORY_NOISE_STD` | `WORLDFORGE_REFINEMENT_SAMPLER` | Status |
|---|---:|---:|---|---|
| Legacy teacher `dit_hm3d.pt` | 8 | 0.0 | `auto` (-> `ddim`) | Fallback, tested |
| **Consistency student `dit_hm3d_cd.pt`** | **4** | **0.0** | `auto` (-> `consistency`) | **Selected** |
| Consistency student (faster alternative) | 3 | 0.0 | `auto` (-> `consistency`) | Viable alternative |

Student at default `steps=8` was not quality-measured; teacher at `steps=4` fails the quality gate.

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
Held-out diffusion MSE loss: mean=0.208616, std=0.337357 (1.05s)
Masked hole refinement (9 samples, hole_fraction=25.00%, steps=4, sampler=consistency): dit_refine_mean=38.35 ms | dit_refine_median=29.86 ms | total_elapsed=4708.76 ms
Full vs VAE-decoded target: PSNR=21.1304 dB | SSIM=0.756372
Hole vs VAE-decoded target: PSNR=15.5344 dB | SSIM=0.267235
Full vs raw HM3D frame:     PSNR=20.0193 dB | SSIM=0.624100
Hole vs raw HM3D frame:     PSNR=15.4247 dB | SSIM=0.256736
```

Comparison (same protocol, seed 42, 9 refine samples, 25% right-region hole):

| Path | Full vs VAE PSNR / SSIM | Hole vs VAE PSNR / SSIM | Hole vs raw PSNR / SSIM |
|---|---:|---:|---:|
| 8-step DDIM teacher | 19.2619 dB / 0.695431 | 13.8064 dB / 0.220720 | 13.6508 dB / 0.213507 |
| 4-step DDIM teacher | 18.0371 dB / 0.615953 | 12.9755 dB / 0.228667 | 12.8355 dB / 0.219445 |
| **4-step consistency student** | **21.1304 dB / 0.756372** | **15.5344 dB / 0.267235** | **15.4247 dB / 0.256736** |
| 3-step consistency student (scratch screen) | 20.6978 dB / 0.746756 | 15.0666 dB / 0.236823 | 14.8961 dB / 0.226949 |

The official 4-step student beats the 8-step DDIM teacher by `+1.8685 dB`
full-frame PSNR / `+0.060941` SSIM and `+1.7280 dB` hole PSNR / `+0.046515`
hole SSIM. Scratch 1-2-step students failed the gate (best 1-step full PSNR
`17.03 dB`, hole PSNR `11.56 dB`, hole SSIM `0.0957`).

### Production-style held-out check (real `HoleRefiner`, ~50% right-half hole)

Target = held-out VAE frame at `128x128` with right half painted renderer
background `(12, 13, 14)`, through real `HoleRefiner` (128 resize -> SDVAE
encode -> refine -> SDVAE decode -> hole-only composite), 9 samples, seed 42,
action `TURN_LEFT`, official student:

| Path | Full vs VAE PSNR / SSIM | Hole vs VAE PSNR / SSIM |
|---|---:|---:|
| 8-step DDIM teacher | 10.0963 dB / 0.448467 | 7.0860 dB / -0.079321 |
| 4-step DDIM teacher | 9.7326 dB / 0.431530 | 6.7223 dB / -0.110008 |
| **4-step consistency student** | **11.7554 dB / 0.446259** | **8.7451 dB / -0.082608** |
| 3-step consistency student | 10.3761 dB / 0.424790 | 7.3658 dB / -0.126239 |

Caveat: fidelity under production conditioning on held-out latents, not
ground-truth real rendered-hole quality. Hole SSIM is negative for all paths;
the 4-step student's hole SSIM is slightly below the 8-step teacher on this
protocol.

### 30/100-step rollout (`models.dit.rollout_eval`)

Seed 42, held-out `val`, start index 3, `post_gt_policy=repeat_last`,
`history_noise_std=0.0`:

| Horizon | Path | latent MSE | drift | vs VAE full / 25%-region | vs raw full / 25%-region |
|---|---:|---:|---:|---|---|
| H=30 | **4-step consistency student** | `0.492733 ± 0.047553` | `0.177494 ± 0.005143` | `15.08 dB / 0.1859`; `15.25 dB / 0.2238` | `14.93 dB / 0.1770`; `15.15 dB / 0.2150` |
| H=100 | **4-step consistency student** | `0.521626 ± 0.075691` | `0.182654 ± 0.014270` | `14.56 dB / 0.1781`; `14.64 dB / 0.1963` | `14.44 dB / 0.1709`; `14.56 dB / 0.1893` |
| H=30 | 8-step DDIM teacher | `1.845455 ± 0.516533` | `1.860918 ± 0.434118` | `10.92 dB / 0.0909`; `11.15 dB / 0.1062` | `10.86 dB / 0.0874`; `11.11 dB / 0.1032` |
| H=100 | 8-step DDIM teacher | `2.288544 ± 0.409806` | `2.958550 ± 0.696026` | `9.45 dB / 0.0574`; `9.65 dB / 0.0693` | `9.40 dB / 0.0551`; `9.61 dB / 0.0672` |

Episodes have 60 frames, so H=30 has 30 grounded steps and H=100 has 56 grounded
followed by 44 unsupervised steps.

### Production-wired latency (`512x512`, uploaded scene, RTX 4060)

Interleaved benchmark, 12 rounds per config, real `HoleRefiner` + production
`refine_latents` (no monkeypatch), pixel hole fraction `0.4766`:

| Config | `refine_ms` median (mean) | `elapsed_ms` median (mean) | Wall+sync median (mean) |
|---|---:|---:|---:|
| 8-step DDIM teacher | 75.62 ms (75.31) | 154.93 ms (146.77) | 168.68 ms (161.08) |
| 4-step DDIM teacher | 44.33 ms (45.68) | 112.96 ms (115.84) | 125.63 ms (130.00) |
| **4-step consistency student** | **38.79 ms (44.65)** | **107.37 ms (113.12)** | **120.81 ms (125.36)** |
| 3-step consistency student | 41.47 ms (41.13) | 120.08 ms (116.14) | 139.16 ms (131.78) |

Versus 8-step DDIM, the 4-step consistency student reduces median `refine_ms`
by `48.7%`, median `elapsed_ms` by `30.7%`, and median wall+sync by `28.4%`
(`~1.40x` median wall speedup). An earlier scratch-student benchmark measured
`35.24 ms` / `98.26 ms` vs `61.71 ms` / `119.09 ms` (`~1.21x` wall). Honest
summary: **~1.2-1.4x total median speedup**, refine loop roughly `1.7-2x`
faster, **not 2x end-to-end**; 3-step vs 4-step is inside laptop-GPU noise, so
4-step is selected on quality. Turn-step refinement is still ~100-120 ms median
plus rendering/queueing, so it is not a guaranteed 100 ms / 10 FPS action loop;
the browser stream itself runs at 10 FPS.

### Live WebRTC and real browser acceptance

- **Live probe** (real `uvicorn backend:app` + aiortc on RTX 4060, paired env
  config, scratch `backend/uploads/distill_test/live_webrtc_acceptance.py`):
  health `ok`, scene activated, 27 frames received, `TURN_LEFT` ack accepted,
  refined metadata `filled=true`, `reason=refined`, `pixel_fraction=0.4766`,
  `num_inference_steps=4`, `sampler=consistency`, `seed=42`; observed-pixel
  geometry sanity `ok` (`observed_mean_abs_diff_vs_render=1.904`).
- **Browser acceptance** (headless Chrome 159 via Playwright against the real
  Vite frontend, uploaded `backend/uploads/sample/source.png`): connected at
  10 FPS, `TURN_LEFT` key accepted (`Sequence 1`, `Last acknowledgement accepted`),
  generated label `Generated region · 48% of view` with
  `generated (DiT hole refinement; unobserved regions synthesized, not ground truth)`,
  no console/page errors. Full evidence and caveats are in
  `docs/week3/EVALUATION.md` Day 18.

## 8. Explicit Gaps & Unmeasured Items

- **Official HM3D `val` split**: not downloaded; held-out evidence uses the recorded minival subset (`ep_1022`-`ep_1030`).
- **Real rendered-hole ground truth**: not measured; production-style ~50% hole evaluation has negative hole SSIM for every path, and the 4-step student's hole SSIM is slightly lower than the 8-step teacher there. Live/browser acceptance verifies labels, metadata, observed-region preservation, and harness behavior, not perceptual quality of generated holes.
- **Mis-paired steps**: student at `steps=8` not measured; teacher at `steps=4` fails the quality gate.
- **Longer rollouts / per-episode breakdown**: rollout metrics beyond `H=100` and per-episode means/stds are not recorded.
- **CPU fallback gate**: out of scope (production/testing is RTX 4060 only); repo tests use tiny CPU synthetic models.
- **Browser coverage**: headless Chrome on Windows over Vite dev server only; no manual human session, non-Chromium browsers, mobile/touch, or perceptual visual QC.
- **Checkpoint handoff**: both checkpoints are local/gitignored under `models/checkpoints/` and not committed; distribution/sharing process is unresolved. Scratch evidence stays under gitignored `backend/uploads/distill_test/`.
