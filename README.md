# WorldForge - Action-Conditioned Generative World Model Simulator

> Upload one room photo, walk through a reconstructed 3D scene, and let an action-conditioned DiT refine the regions the photo never saw. The renderer guarantees camera control; a generative model handles disoccluded holes, not the whole world.

## What is WorldForge?

WorldForge explores interactive, action-conditioned world simulation in the browser. Keyboard input from a React canvas travels over WebRTC to a Python backend, which follows the player's actions and streams frames plus frame metadata back. The problem it addresses is the gap between generative video and interactive environments: standard video models are not driven frame-by-frame by actions, and 3D engines require hand-built scenes. WorldForge keeps geometry and generation separate: the renderer guarantees camera control and object permanence, while an action-conditioned Diffusion Transformer learns to predict next latents and refine the regions a photo never saw.

Week 1 built the action-labelled dataset, SD VAE latents, dummy stream, and `actions` DataChannel. Week 2 adds two components behind the same loop:

- **Reconstruction branch** — a photo upload runs CPU monocular depth/normals inference and builds a layered 3D scene; camera motion is deterministic geometry in the CPU splat renderer.
- **Action-conditioned DiT** — a small pure-PyTorch Diffusion Transformer (7,395,344 parameters) refines only unobserved/hole pixels using previous latents and the canonical action index. Synthesized pixels are labelled generated, not ground truth.

Status: code, data, and integration are complete for the Week 2 scope and ready for mid review. Evidence and the exact mid-review statement are in [`docs/week2/REPORT.md`](docs/week2/REPORT.md). No physics, object-state persistence, or robotics-simulator validity is claimed.

## Features

- **Photo upload to walkthrough** — `POST /api/scenes` validates one JPEG/PNG photo (≤15 MB, long side ≥1024 px), writes depth/normals and a layered scene beside it under gitignored `backend/uploads/`, and activates it so the next video offer streams the scene.
- **Deterministic camera control** — WASD/arrow keys send canonical actions over the `actions` DataChannel; `MOVE_FORWARD`/`MOVE_BACKWARD` step `0.25 m`, `TURN_LEFT`/`TURN_RIGHT` yaw `30°`, and `RESET` returns to the shot pose. `TURN_LEFT` and `TURN_RIGHT` are opposite, repeatable directions.
- **Action-conditioned hole refinement** — missing/unobserved pixels form a hole mask; the DiT predicts a refined latent, composites only hole pixels, and preserves observed pixels verbatim. Frame metadata carries `generated` (`filled`, `reason`, `pixel_fraction`) and the UI labels pending/generated/unavailable regions.
- **Week 2 HM3D data** — 30 local episodes (`ep_1001`–`ep_1030`, 1,800 frames at 128×128, 10 FPS) across 10 HM3D minival scenes: 7 train scenes / 21 episodes, 3 held-out scenes / 9 episodes, plus 600 depth maps for 10 episodes. Frames, depth, and latents stay gitignored; the committed Week 1 manifest is unchanged.
- **Frozen contracts preserved** — action enum, latent schema, manifest schema, upload response shape, and WebRTC message shapes are unchanged from Week 1.
- **Verified WebRTC loop** — action acknowledgement median meets the 15 ms target on all tested hosts, and the browser stream, refinement latency, and held-out evaluation are measured in [Evaluation and results](#evaluation-and-results); renderer defaults remain 512×512 at 10 FPS.
- **Optional and experimental components** — photo upload needs `requirements/reconstruction.txt` and the depth-model cache; DiT hole refinement needs `requirements/model.txt` plus a local checkpoint (`WORLDFORGE_DIT_CHECKPOINT`) and uses CUDA when available (depth inference and the renderer stay CPU). Without the model, the backend streams observed geometry labelled `model unavailable`. `models.dit.eval_hm3d` is a one-off evaluation script outside the default runtime and CI.

## Architecture

```mermaid
flowchart LR
  P["POST /api/scenes photo"] --> D["Depth Anything V2 Small (CPU)<br/>depth + normals"]
  D --> G["Layered scene<br/>scene.gltf + mesh"]
  K["Keyboard / WASD"] --> C["React canvas +<br/>actions DataChannel"]
  C --> W["POST /offer<br/>aiortc 512x512 @ 10 FPS"]
  G --> R["CPU splat renderer<br/>CameraPose + SceneGeometry"]
  W --> R
  R --> O["Observed pixels"]
  R --> M["Unobserved hole mask"]
  M --> T["Action-conditioned DiT<br/>masked latent refinement"]
  T --> F["Composited frame +<br/>generated metadata"]
  O --> F
  F --> V["Canvas + labels"]
```

The DiT does not generate the world alone. Camera motion is geometry in `backend/app/render.py`; the DiT refines unobserved regions and returns generated labels. API details are in [`docs/week2/API.md`](docs/week2/API.md), model details in [`docs/models/DIT.md`](docs/models/DIT.md), and dataset facts in [`docs/dataset/HM3D_STATS.md`](docs/dataset/HM3D_STATS.md).

### Model architecture and workflow

1. **Action input** — the React canvas maps W/A/S/D and arrow keys to the canonical action enum (`MOVE_FORWARD`, `MOVE_BACKWARD`, `TURN_LEFT`, `TURN_RIGHT`, `RESET`, plus `PICK_OBJECT` on `E` and `STOP` on `Esc`) and sends sequence-numbered messages over the `actions` DataChannel. `ActionQueue` rejects duplicates and out-of-order sequences, keeps the latest camera move as replaceable state, returns an acknowledgement with latency, and lets `RESET` outrank queued input.
2. **Scene reconstruction (optional)** — `POST /api/scenes` validates one JPEG/PNG, runs `Depth-Anything-V2-Small-hf` on CPU for depth and derived normals, and builds a layered mesh scene (`scene.gltf`, `mesh.bin`, `texture.png`, `scene.json`) beside the source under gitignored `backend/uploads/`.
3. **Camera and render** — `CameraPose` applies the frozen contract steps (`0.25 m` per move, `30°` per turn, `RESET` to the shot pose), and `SceneGeometry.render` (NumPy CPU splat renderer) draws `512×512` frames at `10 FPS`. Camera motion is geometry, not generation.
4. **Latent / VAE role** — the frozen SD VAE (`stabilityai/sd-vae-ft-mse`) encodes `128×128` frames into `4×16×16` latents scaled by `latent_scale=0.18215`. The same VAE is the latent codec for dataset encoding, DiT training/evaluation, and live refinement.
5. **DiT hole refinement (optional)** — unobserved pixels (disocclusion holes and renderer background) form a boolean hole mask that is max-pooled onto the `16×16` latent grid. The live adapter downsamples the `512×512` render to `128×128`, encodes it with the VAE, builds the `N=4` context window from the current observed latent, and calls `refine_latents` with the canonical action index. The DiT runs deterministic masked refinement (4-step consistency for the selected student checkpoint, legacy 8-step DDIM fallback, seed 42 by default), decodes the result, and composites only hole pixels back into the observed frame.
6. **Metadata and streaming** — `SceneVideoTrack` streams the scene over aiortc (or `DummyVideoTrack` at `640×480` when no scene is active). Frame metadata carries the `generated` object (`filled`, `reason`, `pixel_fraction`, `label`) so the UI shows pending/generated/unavailable regions and never labels observed geometry as generated.
7. **Evaluation (optional)** — `models.dit.eval_hm3d` scores held-out HM3D latents, and `scripts/check_actions.py` measures action acknowledgement and action-to-frame latency over the real WebRTC transport.

## Dataset and data pipeline

Week 1 committed data: `dataset/manifest.json` indexes AI2-THOR `FloorPlan_Train1_1` episodes `ep_0001` and `ep_0002` (120 frames total). Each episode has contiguous 6-digit `128×128` RGB PNGs at `10 FPS` under `dataset/raw/<episode>/frames/` plus an aligned `actions.json` (one canonical action per frame; `actions[0]` is `RESET`). `python -m models.vae.encode_dataset --manifest dataset/manifest.json --root dataset/raw --out dataset/processed/latents` batch-encodes frames with the frozen SD VAE into `.npz` files holding `latents` (`float32 [T, 4, 16, 16]` at `128×128`), `actions` (`int64 [T]`), `frame_indices`, `latent_scale`, `vae_model`, and `source_episode`. `training/dataset.py` slices these into context-window samples: `N=4` latent frames plus the action at `t+1` predict the target latent at `t+1`.

Week 2 HM3D data stays local and gitignored: 30 episodes `ep_1001`–`ep_1030` recorded from `habitat/hm3d-minival` across 10 scenes — 7 train scenes / 21 episodes (`ep_1001`–`ep_1021`, 1,176 context windows) and 3 held-out val scenes / 9 episodes (`ep_1022`–`ep_1030`, 504 windows) — 1,800 frames total at `128×128`, `10 FPS`, 60 frames per episode, plus 600 `float32` depth maps for 10 episodes (`record_hm3d.py --save-depth`). Recordings live under `dataset/raw/hm3d/` with manifest `dataset/raw/hm3d/manifest.json`; the split is `dataset/metadata/hm3d_split.json`; latents go to `dataset/processed/latents/ep_10XX.npz`. `PICK_OBJECT` has 0 HM3D navigation labels; `MOVE_BACKWARD` is a real backward step. The committed Week 1 manifest is unchanged.

```bash
python -m dataset.validate --manifest dataset/manifest.json --root dataset/raw
python -m dataset.validate --manifest dataset/raw/hm3d/manifest.json --root dataset/raw/hm3d
```

Episode layout, recorder, and validator commands: [`dataset/README.md`](dataset/README.md); action histogram and HM3D facts: [`docs/dataset/HM3D_STATS.md`](docs/dataset/HM3D_STATS.md).

## Tech stack

| Layer | Stack |
|---|---|
| Backend | Python 3.11+, FastAPI, uvicorn, NumPy splat renderer |
| Frontend | React, TypeScript, Vite, Canvas renderer, Three.js no-stream fallback |
| Communication | WebRTC via aiortc and browser `RTCPeerConnection`, `actions` DataChannel, HTTP JSON API |
| Reconstruction | `depth-anything/Depth-Anything-V2-Small-hf` via PyTorch/transformers on CPU, layered scene builder |
| DiT | Pure PyTorch `ActionConditionedDiT` (DDPM epsilon objective, DDIM masked refinement) |
| VAE | `stabilityai/sd-vae-ft-mse` latents (`4×16×16` at 128×128) |
| Data | Habitat-Sim 0.3.3 + Habitat-Lab 0.3.320260507 / HM3D minival (Week 2); AI2-THOR 5.0.0 (Week 1) |
| Testing and CI | pytest, pytest-asyncio, ruff, vitest, `tsc`, GitHub Actions (`.github/workflows/ci.yml`) |
| Checks and scripts | `scripts/check_week1.py`, `scripts/check_actions.py`, `scripts/check_signaling.py`, `scripts/check_stream.py` |

## Technical decisions log

| Date | Decision | Record |
|---|---|---|
| 2026-12-15 | Week 1: AI2-THOR RoboTHOR episodes, SD VAE latents, canonical action enum, WebRTC DataChannel loop | [`docs/decisions/week1.md`](docs/decisions/week1.md) |
| 2026-12-17 | Week 2 data source: Habitat + HM3D minival recorded locally; RTX 4060 8 GB host for recording, VAE encoding, and DiT runs; artifacts stay gitignored | [`docs/dataset/HM3D_STATS.md`](docs/dataset/HM3D_STATS.md) |
| 2026-12-22 | Depth model: keep `Depth-Anything-V2-Small-hf` on CPU in the upload path; larger/metric models did not improve HM3D depth ordering enough for their latency/VRAM | [`docs/week2/REPORT.md`](docs/week2/REPORT.md) |
| 2026-12-23 | Renderer: keep 512×512 as the default stream size; 1024×1024 fits the 100 ms budget on the 4060 host but the written default is unchanged | [`docs/week2/REPORT.md`](docs/week2/REPORT.md) |
| 2026-12-23 | Component split: camera control is renderer geometry; the DiT refines unobserved holes only and generated regions are labelled | [`docs/models/DIT.md`](docs/models/DIT.md) |

## Repository layout

```text
backend/          FastAPI app, WebRTC signaling, scene renderer, hole refinement, tests, gitignored uploads
frontend/         React + Vite dashboard, canvas/Three.js viewer, action input, scene service
dataset/          Week 1 manifest + sample episodes, local HM3D recordings (ignored), split metadata, stats/validators
models/           SD VAE, DiT model/training/refinement/evaluation, local gitignored checkpoints
reconstruction/   CPU depth/normals inference, layered scene builder, depth benchmark
training/         Context-window dataset loader and tests
scripts/          Week 1 regression, action latency, signaling, stream, and environment checks
docs/             Decisions, dataset card/stats, model cards, Week 1 and Week 2 reports
evaluation/       Empty package placeholder (no evaluation code yet; tooling lives under models/ and scripts/)
requirements/     Base, data, model, reconstruction, and dev Python dependencies
.github/          CI workflow
```

## Run it

### Prerequisites

- Python 3.11 or newer for the backend (CI runs 3.11; local development has been verified on 3.13).
- Node.js 20.19+ or 22.12+ for the Vite dashboard.
- Optional: an NVIDIA GPU with a CUDA-enabled PyTorch build for DiT hole refinement; depth inference and the renderer run on CPU.

```bash
git clone https://github.com/VineshF1/WorldForge.git
cd WorldForge
```

### Base backend and frontend

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements/base.txt
```

Install the Week 2 upload pipeline (CPU depth/normals + scene build; ~99 MB depth weights download to the Hugging Face cache):

```bash
pip install -r requirements/reconstruction.txt
```

Base installs still serve the Week 1 dummy video stream; `POST /api/scenes` returns `503` when the depth dependencies or model cache are unavailable.

Start the backend:

```bash
python -m uvicorn backend.app.main:app --port 8000
```

Start the dashboard in a second terminal:

```bash
cd frontend
npm ci
npm run dev
```

Open `http://localhost:5173`. The backend answers `http://127.0.0.1:8000/health` and `http://127.0.0.1:8000/api/config`. Upload one JPEG/PNG room photo from the UI; it builds the scene and connects the stream without pressing Reset.

### API endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | service status |
| `GET` | `/api/config` | signaling URL, stream FPS, frame size |
| `POST` | `/api/scenes` | multipart `photo` upload; returns `scene_id`, `width`, `height`, `warnings` |
| `DELETE` | `/api/scenes/{scene_id}` | remove an upload; clears it if active |
| `GET` | `/api/scenes/{scene_id}/scene` | built scene descriptor |
| `GET` | `/api/scenes/{scene_id}/scene/{asset}` | whitelisted asset (`scene.gltf`, `mesh.bin`, `texture.png`) |
| `POST` | `/offer` | WebRTC SDP offer to answer |

### Optional GPU / DiT refinement setup

Hole refinement with the trained DiT needs model dependencies and, on an NVIDIA GPU machine such as an RTX 4060, a CUDA-enabled PyTorch build. Install `torch` and `torchvision` from the PyTorch wheel index matching the machine's CUDA version before installing `requirements/model.txt`:

```bash
# Example for CUDA 12.4 (replace cu124 with the installed CUDA version):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements/model.txt
```

`HoleRefiner` defaults to `device="auto"`: it uses CUDA when `torch.cuda.is_available()` is true and falls back to CPU otherwise. Set `WORLDFORGE_DIT_CHECKPOINT` to a local DiT checkpoint to enable refinement; the backend preloads it at startup and refines holes asynchronously. Checkpoints stay in gitignored `models/checkpoints/`.

## Checks and verification

From the repository root (the full backend suite and integration checks assume the backend is running and `frontend/dist` is built):

```bash
python -m pytest -q
ruff check backend reconstruction models scripts dataset training

cd frontend
npm test -- --run
npx tsc --noEmit
npm run build
cd ..

python -m scripts.check_week1 --full
```

With the backend running, the WebRTC scripts exercise the real transport:

```bash
python scripts/check_signaling.py          # DataChannel handshake and ping/pong
python scripts/check_stream.py             # receives 10 frames of the dummy video track
python scripts/check_actions.py            # 100 actions over the DataChannel, ack latency
python scripts/check_actions.py --video    # same loop through the active scene track
```

Verified on the Day 14 merged tree (2026-12-23):

- CPU laptop: `python -m pytest -q` → `277 passed, 2 skipped`; `ruff check backend reconstruction models scripts dataset training` → `All checks passed!`; frontend `12` test files / `123` tests passed, `tsc --noEmit` exit 0, build succeeded; `scripts.check_week1 --full` → `14 passed, 0 failed`.
- RTX 4060 host: `python -m pytest backend/tests models/dit/tests models/vae/tests training/tests -q` → `198 passed, 2 skipped`; `ruff check backend reconstruction models scripts` → `All checks passed!`; `models/dit/tests/test_checkpoint.py` → `4 passed in 6.38s`.
- CI (`.github/workflows/ci.yml`) runs `ruff check backend`, `python -m pytest backend -q`, `scripts.check_week1 --layout`, and frontend `npm ci` / `npm run build` / `npm test -- --run`; model, dataset, and evaluation suites are run locally.

Measured latency, FPS, training, and held-out evaluation results are in [Evaluation and results](#evaluation-and-results). Full command outputs, hardware details, and the not-measured list are in [`docs/week2/REPORT.md`](docs/week2/REPORT.md).

## Evaluation and results

All numbers below were measured on the Week 2 tree (2026-12-23) and recorded with commands, outputs, and caveats in [`docs/week2/REPORT.md`](docs/week2/REPORT.md). They are host-specific measurements, not a benchmark promise.

| Area | Hardware / path | Measured result |
|---|---|---|
| Action acknowledgement latency (target < 15 ms) | RTX 4060, `check_actions.py` (100 actions) | plain run `p50 2.20 ms`, `p95 3.12 ms`, `max 3.53 ms`; with `--video`: `p50 1.63 ms`, `p95 2.64 ms`, `max 5.48 ms`; 100/100 accepted |
| Action acknowledgement latency | Validation host (RTX 3050, CPU checkpoint) | `p50 14.51 ms`, `p95 40.14 ms`, `max 41.49 ms` (p95 exceeds the 15 ms target) |
| Action acknowledgement latency | CPU laptop, smoke checkpoint | `p50 2.1–2.7 ms` |
| Action → frame metadata | RTX 4060, `check_actions.py --video` | `p50 99.6 ms`, `p95 109.9 ms` (includes the 10 FPS frame wait) |
| Action → frame metadata | Validation host / CPU laptop | `p50 119.2 ms`, `p95 122.1 ms` / `p50 144.8 ms`, `p95 164.4 ms` |
| Live browser stream | Real Chrome (headless 159, 1280×900), validation host | overlay `8–11 FPS`, `2–26 ms` latency, connected; frames advanced `2,655 → 10,534`; keypress → first changed canvas frame median `181 ms` (A 179.1, D 161.1, A 189.1, D 147.1, W 183.3, S 351.1 ms) |
| Hole refinement | RTX 4060, trained checkpoint | `refine_ms=157.786`, turn→pending `0.138 s`, turn→refined `1.016 s` (dedicated `TURN_RIGHT` probe); headless-Chrome `TURN_LEFT` showed `Generated region · 48% of view` at yaw +30° (`refine_ms=134.509`) |
| Hole refinement | CPU laptop, smoke checkpoint | `refine_ms=665.173`, turn→refined `8.329 s` |
| Renderer (CPU NumPy splat) | RTX 4060 host CPU | `512×512 21.47 ms`, `768×768 34.05 ms`, `1024×1024 59.07 ms` per frame |
| Renderer (CPU NumPy splat) | CPU laptop | `512×512 30.1 ms`, `768×768 60.2 ms`, `1024×1024 99.3 ms` per frame |
| DiT training | RTX 4060 CUDA | 5,000 steps on 21 train episodes / 1,176 windows, 7,395,344 parameters, `0.0415 s/step`, final loss `0.206320`, checkpoint `88,881,074 bytes` (local, gitignored) |
| Held-out HM3D evaluation | CPU, `models.dit.eval_hm3d` (`val`, 9 episodes / 504 windows, 8 DDIM steps, 9 samples) | diffusion MSE `0.929842 ± 0.016616`; masked hole refinement PSNR `11.17 dB` / SSIM `0.2215` vs VAE-decoded target, PSNR `11.14 dB` / SSIM `0.2161` vs raw HM3D frame (20-step CPU checkpoint, not converged) |
| Turn direction and determinism | Local CPU aiortc probe + real Chrome | `TURN_LEFT` shifts content `+323 px`, `TURN_RIGHT` `−324 px`, first and repeat identical; real-Chrome round-trip object centroid within `0.7 px`, repeated left views within `0.2 px` |
| Object permanence round trip | Real Chrome, validation host | `W` kept the blue object visible during a 4% pending refinement (centroid `271.90, 262.68` vs before `271.05, 262.19`); `S` returned within `0.4 px` |
| 30-frame run and generated labels | RTX 4060 headless Chrome capture | 40 canvas PNG frames over `6,396.2 ms` (63 new stream frames), generated labels on 37 captures and pending on 3; first turn `Generated region · 48% of view`, second (yaw +60°) `100%` |

**Not measured** (full list in REPORT §10 and [`docs/models/DIT.md`](docs/models/DIT.md) §8): a 30-frame open-loop autoregressive DiT-only rollout / object-permanence metric (the 40-frame run above uses renderer geometry plus single-step hole refinement), 100-step rollout drift, multi-photo and video input, the official HM3D `val` split (the local val split is a held-out minival subset), PSNR/SSIM for the 5,000-step CUDA checkpoint, GPU end-to-end upload/depth latency, responsive layout widths, and non-Chromium browsers.

## Known limitations

- The DiT is small and its 5,000-step loss has not converged (final `0.206320`); held-out PSNR/SSIM evaluated a 20-step CPU checkpoint (`~11.2 dB`, SSIM `~0.22`). It refines unobserved regions only; the renderer guarantees camera control.
- CPU live refinement is slow (`~665 ms` refine / `~8.1 s` elapsed on the laptop); CUDA brings this to `~158 ms` / `~0.8 s`, still not interactive real-time. CUDA is required for practical refinement.
- The WebRTC renderer is NumPy CPU code; the GPU does not accelerate it. The default remains 512×512 at 10 FPS.
- One photo gives a room-scale scene; unphotographed areas are generated and labelled, and house-scale reconstruction is not demonstrated. Multi-photo pose estimation, video input, and long-run drift metrics are not measured.
- `PICK_OBJECT` is an imagined action label only and has `0` HM3D navigation labels; AI2-THOR remains the pick-label source. No physics, object-state persistence, or robotics-simulator validity is claimed.
- HM3D recordings use `habitat/hm3d-minival` (30 episodes, 1,800 frames, 10 scenes) locally and are not redistributed; the official HM3D `val` split was not downloaded. The local minival copy lacks semantic descriptors.
- The 4060 CUDA test environment used `torch 2.4.1+cu121` and `transformers 4.57.6`, now pinned in `requirements/reconstruction.txt` (with the PyTorch `cu121` index).
- Depth fallback is configuration-only: set `WORLDFORGE_DEPTH_MODEL_ID=depth-anything/Depth-Anything-V2-Small-hf` and `WORLDFORGE_DEPTH_DEVICE=cpu` to use V2 Small. DA3 or CUDA failures return 503 rather than silently switching models.
- No TURN server or automatic WebRTC reconnection; local connectivity is required. The validated browser is Chrome; responsive layout at 1280×720/900/1080 was not measured in Week 2.
- CI covers backend lint/tests and frontend build/tests only; model, dataset, and evaluation suites are not run in CI and must be run locally.

## Future improvements

These were future goals at the end of Week 2; the consistency-distillation item is now implemented in Week 3:

- Longer-horizon and 30-frame open-loop autoregressive DiT rollouts with a drift metric on held-out HM3D views.
- Four-step consistency distillation is implemented and selected (`models.dit.train_consistency`, local gitignored `models/checkpoints/dit_hm3d_cd.pt`, aligned `n_timesteps=3` schedule); 3-step consistency was evaluated and is not selected. Future work is speeding up the CPU splat renderer and VAE encode/decode that bound end-to-end turn latency, and evaluating longer rollouts or real rendered-hole ground truth.
- Multi-photo pose estimation or phone AR, house-scale scenes, and video input.
- Larger and more diverse training data, full multi-epoch GPU training, and broader held-out evaluation than 9 refinement samples.
- Browser coverage beyond Chrome and responsive layout checks; optional GPU-resident rendering if 512×512 at 10 FPS needs more headroom.

## Documentation

- [`docs/week2/REPORT.md`](docs/week2/REPORT.md) — Week 2 report, evidence, measurements, limitations
- [`docs/week2/API.md`](docs/week2/API.md) — upload → scene → WebRTC API
- [`docs/models/DIT.md`](docs/models/DIT.md) — action-conditioned DiT model card and held-out evaluation
- [`docs/dataset/HM3D_STATS.md`](docs/dataset/HM3D_STATS.md) and [`docs/dataset/DATASET_CARD.md`](docs/dataset/DATASET_CARD.md) — HM3D and Week 1 dataset facts
- [`docs/models/VAE.md`](docs/models/VAE.md), [`docs/models/VAE_CARD.md`](docs/models/VAE_CARD.md), [`docs/models/VAE_BENCHMARK.md`](docs/models/VAE_BENCHMARK.md) — VAE model and benchmark notes
- [`docs/week1/REPORT.md`](docs/week1/REPORT.md) — Week 1 report
- [`docs/decisions/week1.md`](docs/decisions/week1.md) — Week 1 decisions
- [`frontend/README.md`](frontend/README.md) — frontend setup and Day 14 runtime validation
