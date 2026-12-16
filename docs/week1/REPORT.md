# WorldForge — Week 1 Report

Week 1 (implementation phase 1) delivered the two halves of the pipeline and the
integration between them: an action-labelled dataset encoded into VAE latents, a
React canvas streaming a dummy video loop from an `aiortc` backend, and actions
travelling back over a WebRTC DataChannel.

Status: code, data, and integration complete for the Week 1 scope. This report,
the dataset card, the VAE card, the frontend guide, and the release tag are the
Day 7 close-out. AI2-THOR is the Week 1 proxy environment; Week 2 moves to
Habitat + HM3D.

## 1. What shipped

| Day | Deliverable | Where |
|---|---|---|
| 1 | Repo, CI, README, latent I/O contract, AI2-THOR config | `.github/workflows/ci.yml`, `README.md`, `models/vae/latent_io.py`, `dataset/configs/ai2thor.yaml` |
| 2 | Episode recorder, SD VAE single-frame encode, FastAPI health, keyboard capture | `dataset/record_episodes.py`, `models/vae/encode.py`, `backend/app/main.py`, `frontend/src/hooks/useKeyboardActions.ts` |
| 3 | Manifest builder + validator, PSNR/SSIM, `/offer` signaling, WebRTC client | `dataset/build_manifest.py`, `dataset/validate.py`, `models/vae/metrics.py`, `backend/app/signaling.py` |
| 4 | Action-alignment validator, batch encode, dummy video track, video stage | `dataset/align.py`, `models/vae/encode_dataset.py`, `backend/app/tracks.py`, `frontend/src/components/VideoStage.tsx` |
| 5 | Context-window loader, 3D causal VAE adapter, action DataChannel, action sending | `training/dataset.py`, `models/vae/causal3d.py`, `backend/app/actions.py`, `frontend/src/hooks/useWebRTC.ts` |
| 6 | Dataset stats, latent benchmark, Week 1 smoke script, FPS/latency overlay | `dataset/stats.py`, `models/vae/benchmark.py`, `scripts/check_week1.py`, `frontend/src/components/VideoStage.tsx` |
| 7 | Report, dataset card, VAE card, frontend guide, tag | this file, `docs/dataset/DATASET_CARD.md`; VAE card and frontend guide tracked separately |

## 2. Evidence

Committed state `16381cd` (merge of PR #19), 16 December 2026.

```text
$ python -m scripts.check_week1 --full
layout:backend      | PASS | 4 files
layout:dataset      | PASS | 4 files
layout:models       | PASS | 3 files
layout:training     | PASS | 3 files
layout:frontend     | PASS | 3 files
layout:scripts      | PASS | 3 files
layout:requirements | PASS | 2 files
network:health      | PASS | 200 status=ok
network:video       | PASS | 10 frames 640x480 10.2fps
network:action      | PASS | seq=1 accepted=True
network:frontend    | PASS | frontend\dist\index.html
data:manifest       | PASS | valid
data:episodes       | PASS | 2 episode(s) on disk with >=60 frames
data:latents        | PASS | ep_0001.npz (60, 4, 16, 16)

14 passed, 0 failed
```

```text
$ python -m pytest -q
125 passed, 1 skipped, 1 warning in 22.31s

$ cd frontend && npm run build && npm test -- --run
built in 508ms   dist/assets/index-DjpAd8yD.js 227.61 kB
Test Files  4 passed (4)
Tests       32 passed (32)

$ ruff check backend models scripts dataset training
All checks passed!

$ python scripts/check_actions.py
PASS: acks=100 accepted=100 p50=2.04ms p95=4.08ms max=5.25ms
```

Dataset, validated against the committed manifest:

```text
$ python -m dataset.validate --manifest dataset/manifest.json --root dataset/raw
OK: 2 episode(s), 120 frame(s), manifest dataset\manifest.json, root dataset\raw
```

Latent file, checked key by key against the contract:

```text
latents        float32 (60, 4, 16, 16)
actions        int64   (60,)   first=[7 3 3]
frame_indices  int64   (60,)   contiguous 0..59
latent_scale   float32 0.18215
vae_model      stabilityai/sd-vae-ft-mse
source_episode ep_0001
```

Reconstruction quality on a real recorded frame
(`dataset/raw/ep_0001/frames/000010.png`):

```text
$ python -m models.vae.roundtrip --frame dataset/raw/ep_0001/frames/000010.png
Model ID: stabilityai/sd-vae-ft-mse (device: cpu)
Latent shape: (1, 4, 16, 16)
Encode time: 2020.55 ms
Decode time: 6678.46 ms
PSNR: 28.8518 dB
SSIM: 0.878650
```

## 3. Measured numbers

| Metric | Value | How |
|---|---|---|
| Recorded data | 2 episodes, 120 frames, 128×128 RGB, 10 fps | `dataset.validate` |
| Encode throughput | 207.29 s for 60 frames on CPU | `models.vae.encode_dataset` |
| Latent shape | `(60, 4, 16, 16)` | `.npz` inspection |
| Reconstruction | PSNR 28.85 dB, SSIM 0.8787 | `models.vae.roundtrip` |
| Video stream | 640×480, 10.2 fps, 10 frames sampled | `check_week1 --network` |
| Action round trip | 100/100 acked, p50 2.04 ms, p95 4.08 ms, max 5.25 ms | `scripts/check_actions.py` |
| Backend tests | 125 passed, 1 skipped | `pytest -q` |
| Frontend tests | 32 passed | `vitest --run` |
| Smoke checks | 14/14 | `check_week1 --full` |

The 5.25 ms maximum is measured inside the ack handler, so it includes the
harness; the WebRTC DataChannel target for Week 2 is under 15 ms.

## 4. Commits by member

| Member | Commits on `main` | Active days |
|---|---|---|
| Vinesh | 32 (16 features/fixes, 16 merges) | 10–16 Dec |
| Bhargav | 19 | 11–16 Dec |
| Omkarnadh | 10 (7 as `OmkarNadh-ai`, 3 merges as `Omkar`) | 10–14 Dec |
| Pavan | 5 | 10–14 Dec |

One commit per member per working day, plus same-day PR merges by the team lead.
The `Omkar` / `OmkarNadh-ai` split is the same person using two author names.

## 5. Known limitations

- The dataset is AI2-THOR RoboTHOR, a stylised proxy. Week 2 replaces it with
  photoreal Habitat + HM3D; the numbers above are pipeline evidence, not model
  quality on the target environment.
- Only `ep_0001` is encoded. `ep_0002` has frames and actions but no latent.
- The dataset contract uses 128×128 frames; the WebRTC stream is 640×480. The
  two are not reconciled in one field yet.
- `STOP` is defined in the enum but never recorded; `RESET` appears once per
  episode; `reset()` zeroes `seq`.
- The action ack carries no client timestamp, so end-to-end latency is measured
  from send to ack, not from keypress.
- Encoding runs on CPU: 207 s per 60-frame episode, no GPU in the Week 1
  environment.
- CI runs backend tests and the Week 1 layout check only. It does not run
  `models/vae` tests, `tsc`/eslint, or the WebRTC check scripts.
- No screenshot or GIF of the running UI is committed; the browser view is
  verified by the network checks and the frontend test suite.
- The `main-lead-merge-only` ruleset is not confirmed active, so merge review
  enforcement is process, not platform.
- The VAE card and frontend guide are separate Day 7 deliverables and were not
  in the repository when this report was written. The dataset card is.

## 6. Next week

Week 2 = Habitat + HM3D (`docs/team` internal plan) with the same action enum,
frame size, manifest schema, and latent schema. The install gate is WSL2 or
Docker with GPU, because `habitat-sim` has no Windows wheel.

Week 2 build: the action-conditioned DiT as specified, plus a reconstruction
branch that turns a photo into a navigable scene. `MOVE_BACKWARD` and
`PICK_OBJECT` are custom actions; `PICK_OBJECT` keeps AI2-THOR labels until a
Habitat 2.0 Rearrange scene set exists.

## 7. Reproduce

```bash
python -m pytest -q
python -m dataset.validate --manifest dataset/manifest.json --root dataset/raw
python -m models.vae.encode_dataset --limit 1
python -m uvicorn backend.app.main:app --port 8000
python -m scripts.check_week1 --full
cd frontend && npm ci && npm run build && npm test -- --run
```
