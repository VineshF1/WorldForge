# WorldForge — Week 1 Report

Week 1 (implementation phase 1) delivered the two halves of the pipeline and the
integration between them: an action-labelled dataset encoded into VAE latents, a
React canvas streaming a dummy video loop from an `aiortc` backend, and actions
travelling back over a WebRTC DataChannel.

Status: code, data, and integration complete for the Week 1 scope. This report,
the dataset card, the VAE card, the frontend guide, and the release tag
`v0.1.0-week1` are the Day 7 close-out. AI2-THOR is the Week 1 proxy environment;
Week 2 moves to Habitat + HM3D.

## 1. What shipped

| Day | Deliverable | Where |
|---|---|---|
| 1 | Repo, CI, README, latent I/O contract, AI2-THOR config | `.github/workflows/ci.yml`, `README.md`, `models/vae/latent_io.py`, `dataset/configs/ai2thor.yaml` |
| 2 | Episode recorder, SD VAE single-frame encode, FastAPI health, keyboard capture | `dataset/record_episodes.py`, `models/vae/sdvae.py`, `scripts/check_vae.py`, `backend/app/main.py`, `frontend/src/hooks/useKeyboardActions.ts` |
| 3 | Manifest builder + validator, PSNR/SSIM, `/offer` signaling, WebRTC client | `dataset/build_manifest.py`, `dataset/validate.py`, `models/vae/metrics.py`, `models/vae/roundtrip.py`, `backend/app/signaling.py`, `frontend/src/services/signaling.ts` |
| 4 | Action-alignment validator, batch encode, dummy video track, video stage | `dataset/validate_actions.py`, `models/vae/encode_dataset.py`, `backend/app/tracks.py`, `frontend/src/components/VideoStage.tsx` |
| 5 | Context-window loader, 3D causal VAE adapter, action DataChannel, action sending | `training/dataset.py`, `models/vae/cogvideo.py`, `scripts/check_video_vae.py`, `backend/app/actions.py`, `frontend/src/hooks/useWebRTC.ts` |
| 6 | Dataset stats, latent inspection and benchmark, Week 1 smoke script, FPS/latency overlay | `dataset/stats.py`, `models/vae/inspect_latents.py`, `models/vae/benchmark.py`, `scripts/check_week1.py`, `frontend/src/components/StatsOverlay.tsx` |
| 7 | Report, dataset card, VAE card, frontend guide, tag | this file, `docs/dataset/DATASET_CARD.md`, `docs/models/VAE_CARD.md`, `frontend/README.md`, `docs/frontend/week1_ui.png` |

## 2. Evidence

Committed state `4f6ecbf` (merge of PR #22), 17 December 2026.

```text
$ python -m scripts.check_week1 --full
CHECK               | STATUS | DETAIL
layout:backend      | PASS   | 4 files
layout:dataset      | PASS   | 4 files
layout:models       | PASS   | 3 files
layout:training     | PASS   | 3 files
layout:frontend     | PASS   | 3 files
layout:scripts      | PASS   | 3 files
layout:requirements | PASS   | 2 files
network:health      | PASS   | 200 status=ok
network:video       | PASS   | 10 frames 640x480 10.9fps
network:action      | PASS   | seq=1 accepted=True
network:frontend    | PASS   | frontend\dist\index.html
data:manifest       | PASS   | valid
data:episodes       | PASS   | 2 episode(s) on disk with >=60 frames
data:latents        | PASS   | ep_0001.npz (60, 4, 16, 16)

14 passed, 0 failed
```

```text
$ python -m pytest -q
130 passed, 2 skipped, 2 warnings in 33.51s

$ cd frontend && npx tsc --noEmit && npm run lint && npm test -- --run && npm run build
Test Files  8 passed (8)
Tests       64 passed (64)
dist/assets/index-DHQdLs64.js 232.08 kB
✓ built in 843ms

$ ruff check backend models scripts dataset training
All checks passed!

$ python scripts/check_actions.py
PASS: acks=100 accepted=100 p50=3.52ms p95=7.48ms max=9.26ms
```

Dataset, validated against the committed manifest:

```text
$ python -m dataset.validate --manifest dataset/manifest.json --root dataset/raw
OK: 2 episode(s), 120 frame(s), manifest dataset\manifest.json, root dataset\raw
```

Both manifest episodes are encoded locally and inspect clean. Latents are
gitignored, so they are regenerated per clone:

```text
$ python -m models.vae.encode_dataset --manifest dataset/manifest.json --root dataset/raw --out dataset/processed/latents
Skipping ep_0001: dataset\processed\latents\ep_0001.npz already exists (pass --overwrite to replace)
Encoded ep_0002: frames=60, latent_shape=(60, 4, 16, 16), elapsed=164.48s -> dataset\processed\latents\ep_0002.npz

$ python -m models.vae.inspect_latents --path dataset/processed/latents/ep_0001.npz
Path: dataset\processed\latents\ep_0001.npz
File size: 248390 bytes (242.57 KB)
Shape: (60, 4, 16, 16)
Dtype: float32
latent_scale: 0.1821500062942505
vae_model: stabilityai/sd-vae-ft-mse
source_episode: ep_0001
Per-channel stats:
  ch0: mean=0.550136, std=0.732916, min=-2.121271, max=4.394830
  ch1: mean=0.293453, std=0.810597, min=-2.263511, max=5.159004
  ch2: mean=-0.078644, std=0.605881, min=-4.394977, max=1.532063
  ch3: mean=0.009256, std=0.472928, min=-2.349569, max=2.347051
Flags: OK (no NaN/Inf or near-zero variance channels)

$ python -m models.vae.inspect_latents --path dataset/processed/latents/ep_0002.npz
Path: dataset\processed\latents\ep_0002.npz
File size: 248390 bytes (242.57 KB)
Shape: (60, 4, 16, 16)
Dtype: float32
latent_scale: 0.1821500062942505
vae_model: stabilityai/sd-vae-ft-mse
source_episode: ep_0002
Per-channel stats:
  ch0: mean=0.530063, std=0.713230, min=-2.523827, max=5.892384
  ch1: mean=0.264338, std=0.795160, min=-2.877426, max=7.682048
  ch2: mean=-0.066826, std=0.582502, min=-4.570291, max=1.513009
  ch3: mean=0.006200, std=0.469748, min=-2.394497, max=2.669770
Flags: OK (no NaN/Inf or near-zero variance channels)
```

Key-by-key check against the contract (both files):

```text
latents        float32 (60, 4, 16, 16)
actions        int64   (60,)   ep_0001 first=[7 3 3], ep_0002 first=[7 1 4]
frame_indices  int64   (60,)   contiguous 0..59
latent_scale   float32 0.18215
vae_model      stabilityai/sd-vae-ft-mse
source_episode ep_0001 / ep_0002
```

Reconstruction quality on a real recorded frame
(`dataset/raw/ep_0001/frames/000010.png`):

```text
$ python -m models.vae.roundtrip --frame dataset/raw/ep_0001/frames/000010.png
Model ID: stabilityai/sd-vae-ft-mse (device: cpu)
Latent shape: (1, 4, 16, 16)
Encode time: 1878.77 ms
Decode time: 6005.49 ms
PSNR: 28.8518 dB
SSIM: 0.878650
```

## 3. Measured numbers

| Metric | Value | How |
|---|---|---|
| Recorded data | 2 episodes, 120 frames, 128×128 RGB, 10 fps | `dataset.validate` |
| Encode throughput | 164.48 s for 60 frames on CPU | `models.vae.encode_dataset` |
| Latent shape | `(60, 4, 16, 16)` | `.npz` inspection |
| Reconstruction | PSNR 28.85 dB, SSIM 0.8787 | `models.vae.roundtrip` |
| Video stream | 640×480, 10.9 fps, 10 frames sampled | `check_week1 --network` |
| Action round trip | 100/100 acked, p50 3.52 ms, p95 7.48 ms, max 9.26 ms | `scripts/check_actions.py` |
| Python tests | 130 passed, 2 skipped | `pytest -q` |
| Frontend tests | 64 passed (8 files) | `vitest --run` |
| Smoke checks | 14/14 | `check_week1 --full` |

The 9.26 ms maximum is measured inside the ack handler, so it includes the
harness; the WebRTC DataChannel target for Week 2 is under 15 ms.

## 4. Commits by member

| Member | Commits on `main` | Active days |
|---|---|---|
| Vinesh | 41 (20 features/fixes, 21 merges) | 10–17 Dec |
| Bhargav | 19 (15 features/fixes, 4 merges) | 11–16 Dec |
| Omkarnadh | 17 (11 features/fixes, 6 merges; 14 as `OmkarNadh-ai`, 3 as `Omkar`) | 10–17 Dec |
| Pavan | 9 (8 features/fixes, 1 merge) | 10, 11, 13, 14, 17 Dec |

Counted on `main` through `4f6ecbf` (merge of PR #22), 17 December 2026. The
`Omkar` / `OmkarNadh-ai` split is the same person using two author names.
Pavan's Day 5–7 commits landed on 17 December.

## 5. Known limitations

- The dataset is AI2-THOR RoboTHOR, a stylised proxy. Week 2 replaces it with
  photoreal Habitat + HM3D; the numbers above are pipeline evidence, not model
  quality on the target environment.
- Latents are gitignored. Both manifest episodes encode to `(60, 4, 16, 16)` and
  inspect clean on this machine (17 Dec); a fresh clone must run `encode_dataset`
  before `check_week1 --full`'s `data:latents` row passes.
- The dataset contract uses 128×128 frames; the WebRTC stream is 640×480. The
  two are not reconciled in one field yet.
- `STOP` is defined in the enum but never recorded; `RESET` appears once per
  episode; `reset()` zeroes `seq`.
- The action ack carries no client timestamp, so end-to-end latency is measured
  from send to ack, not from keypress.
- Encoding runs on CPU: about 2–3 minutes per 60-frame episode, no GPU in the
  Week 1 environment.
- CI runs backend tests and the Week 1 layout check only. It does not run
  `models/vae` tests, `tsc`/eslint, or the WebRTC check scripts.
- A UI screenshot is committed at `docs/frontend/week1_ui.png` (1920×1080); no
  GIF is committed.
- The `main-lead-merge-only` ruleset is not confirmed active, so merge review
  enforcement is process, not platform.

## 6. Next week

Week 2 = Habitat + HM3D (internal Week 2 plan) with the same action enum, frame
size, manifest schema, and latent schema. The install gate is WSL2 or Docker
with GPU, because `habitat-sim` has no Windows wheel.

Week 2 build: the action-conditioned DiT as specified, plus a reconstruction
branch that turns a photo into a navigable scene. `MOVE_BACKWARD` and
`PICK_OBJECT` are custom actions, never masked; `PICK_OBJECT` keeps AI2-THOR
labels until a Habitat 2.0 Rearrange scene set exists.

## 7. Reproduce

```bash
python -m pytest -q
python -m dataset.validate --manifest dataset/manifest.json --root dataset/raw
python -m models.vae.encode_dataset --manifest dataset/manifest.json --root dataset/raw --out dataset/processed/latents
python -m models.vae.inspect_latents --path dataset/processed/latents/ep_0002.npz
python -m uvicorn backend.app.main:app --port 8000
python -m scripts.check_week1 --full
cd frontend && npm ci && npm run build && npm test -- --run
```
