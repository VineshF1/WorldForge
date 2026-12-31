# WorldForge - Action-Conditioned Generative World Model Simulator

> Upload one room photo, walk through a reconstructed 3D scene, and let an action-conditioned DiT refine the regions the photo never saw. The renderer guarantees camera control; a generative model handles disoccluded holes, not the whole world.

## What is WorldForge?

WorldForge explores interactive, action-conditioned world simulation in the browser. Keyboard input from a React canvas travels over WebRTC to a Python backend, which follows the player's actions and streams frames plus frame metadata back. The problem it addresses is the gap between generative video and interactive environments: standard video models are not driven frame-by-frame by actions, and 3D engines require hand-built scenes. WorldForge keeps geometry and generation separate: the renderer guarantees camera control and object permanence, while an action-conditioned Diffusion Transformer learns to predict next latents and refine the regions a photo never saw.

Week 1 built the action-labelled dataset, SD VAE latents, dummy stream, and `actions` DataChannel. Week 2 added two components behind the same loop:

- **Reconstruction branch** — a photo upload runs monocular depth/normals inference and builds a layered 3D scene; camera motion is deterministic geometry in the CPU splat renderer.
- **Action-conditioned DiT** — a small pure-PyTorch Diffusion Transformer (7,395,344 parameters) refines only unobserved/hole pixels using previous latents and the canonical action index. Synthesized pixels are labelled generated, not ground truth.

Week 3 adds the measured few-step and depth upgrades:
- **Few-step refinement** — a 4-step consistency distillation student of the 5,000-step DiT teacher on the aligned 4-point grid is selected; the legacy 8-step DDIM teacher remains the fallback. Held-out full-frame PSNR/SSIM is `21.8195 dB / 0.768787` vs `19.2619 dB / 0.695431` for the teacher, with ~1.15–1.4× total median speedup across runs (not 2×).
- **Depth upgrade** — `depth-anything/DA3METRIC-LARGE` (Apache-2.0) is the default on RTX 4060 CUDA; `depth-anything/Depth-Anything-V2-Small-hf` is the explicit-config fallback after its sign fix. DA3 failures return `503` with no silent model switch, and DA3 CPU fallback is out of scope.

Status: Week 3 code, data, and integration scope complete on `main` at `ad84538` (30 December 2026). Evidence, measurements, and the explicit not-measured list are in [`docs/week3/REPORT.md`](docs/week3/REPORT.md) and [`docs/week3/EVALUATION.md`](docs/week3/EVALUATION.md); Week 2 evidence remains in [`docs/week2/REPORT.md`](docs/week2/REPORT.md). No physics, object-state persistence, or robotics-simulator validity is claimed.

## Features

- **Photo upload to walkthrough** — `POST /api/scenes` validates one JPEG/PNG photo (≤15 MB, long side ≥1024 px), runs `depth-anything/DA3METRIC-LARGE` on CUDA by default (or the explicit-config `Depth-Anything-V2-Small-hf` fallback), writes depth/normals and a layered scene beside it under gitignored `backend/uploads/`, and activates it so the next video offer streams the scene. Load/inference failures return `503` with no silent model switch.
- **Deterministic camera control** — WASD/arrow keys send canonical actions over the `actions` DataChannel; `MOVE_FORWARD`/`MOVE_BACKWARD` step `0.25 m`, `TURN_LEFT`/`TURN_RIGHT` yaw `30°`, and `RESET` returns to the shot pose. `TURN_LEFT` and `TURN_RIGHT` are opposite, repeatable directions.
- **Action-conditioned hole refinement** — missing/unobserved pixels form a hole mask; the DiT predicts a refined latent, composites only hole pixels, and preserves observed pixels verbatim. The selected path is the 4-step consistency student; legacy 8-step DDIM is the fallback. Frame metadata carries `generated` (`filled`, `reason`, `pixel_fraction`) plus optional `num_inference_steps`, `sampler`, and `refine_ms`, and the UI labels pending/generated/unavailable regions and shows the step/time detail from metadata.
- **Few-step consistency refinement** — official aligned-grid student `dit_hm3d_cd.pt` (local/gitignored, `n_timesteps=3`, schedule `[999, 666, 333, 0]`) at `steps=4`, `sampler=auto` → `consistency`, noise `0.0`. 3-step consistency was evaluated and is not selected; 1–2-step consistency and reduced-step DDIM failed the quality gate. Mis-paired sampler/step configs are rejected by `RefinementPairingError`.
- **Week 2 HM3D data** — 30 local episodes (`ep_1001`–`ep_1030`, 1,800 frames at 128×128, 10 FPS) across 10 HM3D minival scenes: 7 train scenes / 21 episodes, 3 held-out scenes / 9 episodes, plus 600 depth maps for 10 episodes. Frames, depth, and latents stay gitignored; the committed Week 1 manifest is unchanged.
- **Frozen contracts preserved** — action enum, latent schema, manifest schema, upload response shape, and WebRTC message shapes are unchanged from Week 1. New telemetry fields (`num_inference_steps`, `sampler`) are optional and backward compatible.
- **Verified WebRTC loop** — action acknowledgement median meets the 15 ms target on all tested hosts, and the browser stream, refinement latency, and held-out evaluation are measured in [Evaluation and results](#evaluation-and-results); renderer defaults remain 512×512 at 10 FPS.
- **Optional and experimental components** — photo upload needs `requirements/reconstruction.txt` and the depth-model cache (default DA3 requires CUDA; V2 Small CPU fallback is explicit config); DiT hole refinement needs `requirements/model.txt` plus a local checkpoint (`WORLDFORGE_DIT_CHECKPOINT`) and uses CUDA when available (the renderer stays CPU). Without the model, the backend streams observed geometry labelled `model unavailable`. `models.dit.eval_hm3d` is a one-off evaluation script outside the default runtime and CI.

## Architecture

```mermaid
flowchart LR
  P["POST /api/scenes photo"] --> D["DA3METRIC-LARGE (CUDA)<br/>depth + normals<br/>V2 Small CPU fallback (explicit)"]
  D --> G["Layered scene<br/>scene.gltf + mesh"]
  K["Keyboard / WASD"] --> C["React canvas +<br/>actions DataChannel"]
  C --> W["POST /offer<br/>aiortc 512x512 @ 10 FPS"]
  G --> R["CPU splat renderer<br/>CameraPose + SceneGeometry"]
  W --> R
  R --> O["Observed pixels"]
  R --> M["Unobserved hole mask"]
  M --> T["Action-conditioned DiT<br/>4-step consistency<br/>(8-step DDIM fallback)"]
  T --> F["Composited frame +<br/>generated metadata"]
  O --> F
  F --> V["Canvas + labels"]
```

The DiT does not generate the world alone. Camera motion is geometry in `backend/app/render.py`; the DiT refines unobserved regions and returns generated labels. API details are in [`docs/week2/API.md`](docs/week2/API.md), model details in [`docs/models/DIT.md`](docs/models/DIT.md), and dataset facts in [`docs/dataset/HM3D_STATS.md`](docs/dataset/HM3D_STATS.md).

### Model architecture and workflow

1. **Action input** — the React canvas maps W/A/S/D and arrow keys to the canonical action enum (`MOVE_FORWARD`, `MOVE_BACKWARD`, `TURN_LEFT`, `TURN_RIGHT`, `RESET`, plus `PICK_OBJECT` on `E` and `STOP` on `Esc`) and sends sequence-numbered messages over the `actions` DataChannel. `ActionQueue` rejects duplicates and out-of-order sequences, keeps the latest camera move as replaceable state, returns an acknowledgement with latency, and lets `RESET` outrank queued input.
2. **Scene reconstruction (optional)** — `POST /api/scenes` validates one JPEG/PNG, runs `depth-anything/DA3METRIC-LARGE` on CUDA for depth and derived normals (V2 Small is the explicit-config CPU fallback after its sign fix), and builds a layered mesh scene (`scene.gltf`, `mesh.bin`, `texture.png`, `scene.json`) beside the source under gitignored `backend/uploads/`.
3. **Camera and render** — `CameraPose` applies the frozen contract steps (`0.25 m` per move, `30°` per turn, `RESET` to the shot pose), and `SceneGeometry.render` (NumPy CPU splat renderer) draws `512×512` frames at `10 FPS`. Camera motion is geometry, not generation.
4. **Latent / VAE role** — the frozen SD VAE (`stabilityai/sd-vae-ft-mse`) encodes `128×128` frames into `4×16×16` latents scaled by `latent_scale=0.18215`. The same VAE is the latent codec for dataset encoding, DiT training/evaluation, and live refinement.
5. **DiT hole refinement (optional)** — unobserved pixels (disocclusion holes and renderer background) form a boolean hole mask that is max-pooled onto the `16×16` latent grid. The live adapter downsamples the `512×512` render to `128×128`, encodes it with the VAE, builds the `N=4` context window from the current observed latent, and calls `refine_latents` with the canonical action index. The DiT runs deterministic masked refinement (4-step consistency for the official aligned-grid student checkpoint; legacy 8-step DDIM fallback; seed 42 by default; `sampler=auto` resolves from checkpoint metadata), decodes the result, and composites only hole pixels back into the observed frame. Generated hole pixels never become the source of future observed geometry.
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
| Reconstruction | `depth-anything/DA3METRIC-LARGE` (Apache-2.0) on CUDA via `depth-anything-3`/PyTorch; `Depth-Anything-V2-Small-hf` explicit-config CPU fallback; layered scene builder |
| DiT | Pure PyTorch `ActionConditionedDiT` (DDPM epsilon objective); 4-step consistency-distilled student selected, 8-step DDIM masked refinement fallback |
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
| 2026-12-26 | Depth upgrade: adopt `depth-anything/DA3METRIC-LARGE` (Apache-2.0), GPU-only on RTX 4060 CUDA; V2 Small explicit-config fallback after sign fix; failures return 503 with no silent takeover | [`docs/week3/REPORT.md`](docs/week3/REPORT.md) |
| 2026-12-27 | Few-step refinement: select 4-step consistency distillation student on the aligned `[999, 666, 333, 0]` grid; keep 8-step DDIM teacher fallback and `history_noise_std=0.0`; 3-step evaluated and not selected | [`docs/models/DIT.md`](docs/models/DIT.md) |

## Repository layout

```text
backend/          FastAPI app, WebRTC signaling, scene renderer, hole refinement, tests, gitignored uploads
frontend/         React + Vite dashboard, canvas/Three.js viewer, action input, scene service
dataset/          Week 1 manifest + sample episodes, local HM3D recordings (ignored), split metadata, stats/validators
models/           SD VAE, DiT model/training/refinement/evaluation, local gitignored checkpoints
reconstruction/   DA3/V2 depth/normals inference, layered scene builder, depth benchmark
training/         Context-window dataset loader and tests
scripts/          Week 1 regression, action latency, signaling, stream, and environment checks
docs/             Decisions, dataset card/stats, model cards, Week 1–3 reports and Week 3 evidence log
evaluation/       Empty package placeholder (no evaluation code yet; tooling lives under models/ and scripts/)
requirements/     Base, data, model, reconstruction, and dev Python dependencies
.github/          CI workflow
```

## Run it

### Prerequisites

- Python 3.11 or newer for the backend (CI runs 3.11; local development has been verified on 3.13).
- Node.js 20.19+ or 22.12+ for the Vite dashboard.
- Optional: an NVIDIA GPU with a CUDA-enabled PyTorch build for DiT hole refinement and the default DA3 depth inference; the renderer runs on CPU, and V2 Small CPU depth is an explicit fallback.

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

Install the upload pipeline (DA3METRIC-LARGE depth/normals on CUDA by default; V2 Small explicit-config CPU fallback; depth weights download to the Hugging Face cache):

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

For the selected Week 3 path, set `WORLDFORGE_DIT_CHECKPOINT=models/checkpoints/dit_hm3d_cd.pt`, `WORLDFORGE_NUM_INFERENCE_STEPS=4`, `WORLDFORGE_HISTORY_NOISE_STD=0.0`, and `WORLDFORGE_REFINEMENT_SAMPLER=auto` (`auto` resolves to `consistency` for the student and `ddim` for the teacher). `Settings.num_inference_steps` and `refine_latents` default to `8` as the safe DDIM fallback, and mis-paired sampler/step combinations raise `RefinementPairingError`.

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

Verified on the Day 21 tree (`main` `ad84538`, 2026-12-30):

- Windows CPU host (Day 21 re-run): `python -m pytest -q` → `372 passed, 2 skipped`; `ruff check backend reconstruction models scripts dataset training` → `All checks passed!`; frontend `12` test files / `184` tests passed, `tsc --noEmit` exit 0, build succeeded; `scripts.check_week1 --full` → `14 passed, 0 failed`; `check_actions.py` → `100/100 accepted`.
- RTX 4060 host (Day 20 regression): `python -m pytest backend/tests models/dit/tests models/vae/tests training/tests -q` → `294 passed, 2 skipped, 3 warnings in 34.60s`; `python -m dataset.validate --manifest dataset/raw/hm3d/manifest.json --root dataset/raw/hm3d` → `OK: 30 episode(s), 1800 frame(s)`.
- CI (`.github/workflows/ci.yml`) runs `ruff check backend`, `python -m pytest backend -q`, `scripts.check_week1 --layout`, and frontend `npm ci` / `npm run build` / `npm test -- --run`; on `main` `ad84538` the `Python 3.11`, `Frontend`, and `Detect frontend` checks all passed. Model, dataset, and evaluation suites are run locally.

Measured latency, FPS, training, and held-out evaluation results are in [Evaluation and results](#evaluation-and-results). Full command outputs, hardware details, and the not-measured list are in [`docs/week3/REPORT.md`](docs/week3/REPORT.md) (Week 3) and [`docs/week2/REPORT.md`](docs/week2/REPORT.md) (Week 2).

## Evaluation and results

All numbers below were measured on the Week 3 merged tree (`main` `ad84538`, 2026-12-30) or on the Week 2 tree (2026-12-23), as labeled, and are recorded with commands, outputs, and caveats in [`docs/week3/REPORT.md`](docs/week3/REPORT.md), [`docs/week3/EVALUATION.md`](docs/week3/EVALUATION.md), and [`docs/week2/REPORT.md`](docs/week2/REPORT.md). They are host-specific measurements, not a benchmark promise.

| Area | Hardware / path | Measured result |
|---|---|---|
| Few-step selection (Week 3) | RTX 4060, held-out `val` (recorded minival subset, 9 episodes / 504 windows, 25% hole) | 8-step DDIM teacher `dit_hm3d.pt` step 5000: full `19.2619 dB / 0.695431`, hole `13.8064 / 0.220720`; **4-step consistency student `dit_hm3d_cd.pt`**: full `21.8195 dB / 0.768787`, hole `16.3473 / 0.337820`; 3-step student evaluated, not selected: full `21.6876 / 0.758805`, hole `16.2450 / 0.334647` |
| Production-style held-out check (Week 3) | RTX 4060, real `HoleRefiner`, ~50% hole, 9 held-out samples | 8-step teacher full `10.0963 dB / 0.448467`, hole `7.0860 / -0.079321`; 4-step student full `11.9645 dB / 0.458313`, hole `8.9542 / -0.058434`; hole SSIM is negative for every path |
| Few-step latency (Week 3) | RTX 4060, production-wired `HoleRefiner`, 12 interleaved rounds | 8-step teacher `refine_ms` `58.28 ms` / `elapsed_ms` `120.70 ms` / wall+sync `132.78 ms` median; 4-step student `36.85` / `101.68` / `114.76 ms`; ~1.15–1.4× total median speedup across runs (not 2×), refine loop ~1.6–1.8× |
| 30/100-step rollout (Week 3) | RTX 4060, `rollout_eval`, held-out `val`, seed 42 | 4-step student: H=30 latent MSE `0.478557 ± 0.073141` / drift `0.086535 ± 0.020720`; H=100 `0.618420 ± 0.148316` / `0.156827 ± 0.066466`. 8-step teacher: H=30 `1.845455 ± 0.516533` / `1.860918 ± 0.434118`; H=100 `2.288544 ± 0.409806` / `2.958550 ± 0.696026`. `history_noise_std=0.05` gave no meaningful gain and slightly worse drift |
| Depth benchmark (Week 3) | RTX 4060 CUDA, 600 HM3D frames (10 episodes), scale-shift-aligned | `DA3METRIC-LARGE` delta1 `0.9437` / AbsRel `0.0721` vs V2 Small `0.7726` / `0.2085`; better on 10/10 episodes; GPU median `122.6 ms` vs `121.8 ms`, peak reserved `2286 MB`. GO for DA3METRIC-LARGE (Apache-2.0), GPU-only CUDA |
| Live paired config (Week 3) | RTX 4060, real uvicorn + aiortc, `dit_hm3d_cd.pt`, `steps=4`, `sampler=auto` → `consistency` | Day 19 merged-tree turn probe: 40 frames, `filled=true`, `reason=refined`, `pixel_fraction=0.4766`, `seed=42`, `refine_ms=1133.168` (cold first turn); `check_actions.py --video` `p50 1.67 ms`, `p95 2.25 ms`, `max 2.94 ms` (Day 20 rerun `1.59 / 2.02 / 3.03 ms`) |
| Browser matrix (Week 3) | RTX 4060, headless Chrome 159, 5 images × 1280×720/900/1080, paired student config | 15/15 automated runs pass; `0` console/page/network errors; `0.0 px` layout shift; labels `Generated region · 47%` (48% for `house_7`) matching metadata; **automated-only, no manual visual QC of rendered pixels**; PR #69 had manual visual QC of 3 captures only |
| Action acknowledgement latency (target < 15 ms) | RTX 4060, `check_actions.py` (100 actions) | plain run `p50 2.20 ms`, `p95 3.12 ms`, `max 3.53 ms`; with `--video`: `p50 1.63 ms`, `p95 2.64 ms`, `max 5.48 ms`; 100/100 accepted |
| Action acknowledgement latency | Validation host (RTX 3050, CPU checkpoint) | `p50 14.51 ms`, `p95 40.14 ms`, `max 41.49 ms` (p95 exceeds the 15 ms target) |
| Action acknowledgement latency | CPU laptop, smoke checkpoint | `p50 2.1–2.7 ms` |
| Action → frame metadata | RTX 4060, `check_actions.py --video` | `p50 99.6 ms`, `p95 109.9 ms` (includes the 10 FPS frame wait) |
| Action → frame metadata | Validation host / CPU laptop | `p50 119.2 ms`, `p95 122.1 ms` / `p50 144.8 ms`, `p95 164.4 ms` |
| Live browser stream | Real Chrome (headless 159, 1280×900), validation host | overlay `8–11 FPS`, `2–26 ms` latency, connected; frames advanced `2,655 → 10,534`; keypress → first changed canvas frame median `181 ms` (A 179.1, D 161.1, A 189.1, D 147.1, W 183.3, S 351.1 ms) |
| Hole refinement (Week 2 baseline) | RTX 4060, trained checkpoint | `refine_ms=157.786`, turn→pending `0.138 s`, turn→refined `1.016 s` (dedicated `TURN_RIGHT` probe); headless-Chrome `TURN_LEFT` showed `Generated region · 48% of view` at yaw +30° (`refine_ms=134.509`) |
| Hole refinement | CPU laptop, smoke checkpoint | `refine_ms=665.173`, turn→refined `8.329 s` |
| Renderer (CPU NumPy splat) | RTX 4060 host CPU | `512×512 21.47 ms`, `768×768 34.05 ms`, `1024×1024 59.07 ms` per frame |
| Renderer (CPU NumPy splat) | CPU laptop | `512×512 30.1 ms`, `768×768 60.2 ms`, `1024×1024 99.3 ms` per frame |
| DiT training | RTX 4060 CUDA | 5,000 steps on 21 train episodes / 1,176 windows, 7,395,344 parameters, `0.0415 s/step`, final loss `0.206320`, checkpoint `88,881,074 bytes` (local, gitignored) |
| Held-out HM3D evaluation (Week 2 baseline) | CPU, `models.dit.eval_hm3d` (`val`, 9 episodes / 504 windows, 8 DDIM steps, 9 samples) | diffusion MSE `0.929842 ± 0.016616`; masked hole refinement PSNR `11.17 dB` / SSIM `0.2215` vs VAE-decoded target, PSNR `11.14 dB` / SSIM `0.2161` vs raw HM3D frame (20-step CPU checkpoint, not converged) |
| Turn direction and determinism | Local CPU aiortc probe + real Chrome | `TURN_LEFT` shifts content `+323 px`, `TURN_RIGHT` `−324 px`, first and repeat identical; real-Chrome round-trip object centroid within `0.7 px`, repeated left views within `0.2 px` |
| Object permanence round trip | Real Chrome, validation host | `W` kept the blue object visible during a 4% pending refinement (centroid `271.90, 262.68` vs before `271.05, 262.19`); `S` returned within `0.4 px` |
| 30-frame run and generated labels | RTX 4060 headless Chrome capture | 40 canvas PNG frames over `6,396.2 ms` (63 new stream frames), generated labels on 37 captures and pending on 3; first turn `Generated region · 48% of view`, second (yaw +60°) `100%` |

**Not measured** (full list in [`docs/week3/REPORT.md`](docs/week3/REPORT.md) §10 and [`docs/models/DIT.md`](docs/models/DIT.md) §8): the official HM3D `val` split (the local val set is a recorded minival subset), real rendered-hole ground truth or perceptual quality of generated holes, student at `steps=8` or any mis-paired config (rejected by `RefinementPairingError`), 3-step consistency rollout, rollouts beyond H=100, checkpoint distribution/handoff, a headed manual browser session or non-Chromium/mobile browsers, steady-state browser end-to-end action RTT, DA3 CPU deployment, multi-photo and video input.

## Known limitations

- The DiT is small (7,395,344 parameters); the 5,000-step teacher and 2,000-step student are finite-budget runs, not full convergence. The selected path is the 4-step consistency student (`dit_hm3d_cd.pt`); it refines unobserved regions only, and the renderer guarantees camera control.
- Production-style held-out hole SSIM is negative for every path (4-step student `-0.058434` vs 8-step teacher `-0.079321`); there is no real-hole ground truth. Live and browser checks verify labels, metadata, observed-region preservation, and harness behaviour, not perceptual hole quality.
- Production-wired refinement on RTX 4060 is ~`36.85 ms` median `refine_ms` / `101.68 ms` `elapsed_ms`, ~1.15–1.4× total median speedup over the 8-step teacher across runs (not 2×); the CPU splat renderer and VAE encode/decode bound the end-to-end turn step. DA3 depth inference is GPU-only on CUDA; V2 Small is the explicit-config fallback after its sign fix, and DA3 failures return `503` with no silent model switch.
- Held-out numbers use the recorded HM3D minival subset (`val`, 9 episodes / 504 windows, `ep_1022`–`ep_1030`), not the official HM3D `val` split, which was not downloaded; the production-style check uses 9 held-out samples.
- Open-loop rollouts ground metrics only while recorded ground truth exists; H=100 has 44 unsupervised `repeat_last` steps and is mixed against the archived mismatched `n4` checkpoint (higher latent MSE and lower full PSNR, lower drift and higher full SSIM). No object-permanence claim is made from these rollouts.
- The WebRTC renderer is NumPy CPU code; the GPU does not accelerate it. The default remains 512×512 at 10 FPS. The validated browser is headless Chrome 159 (Playwright); the Day 20 15-run viewport matrix at 1280×720/900/1080 was automated-only, and manual visual QC covered only PR #69's three captures. Non-Chromium and mobile/touch are not measured.
- One photo gives a room-scale scene; unphotographed areas are generated and labelled, and house-scale reconstruction is not demonstrated. Multi-photo pose estimation and video input are not demonstrated; the Week 4 3D causal VAE/video path was not started.
- `PICK_OBJECT` is an imagined action label only and has `0` HM3D navigation labels; AI2-THOR remains the pick-label source. No physics, object-state persistence, or robotics-simulator validity is claimed.
- HM3D recordings use `habitat/hm3d-minival` (30 episodes, 1,800 frames, 10 scenes) locally and are not redistributed; the official HM3D `val` split was not downloaded. The local minival copy lacks semantic descriptors.
- The 4060 CUDA test environment used `torch 2.4.1+cu121`, `torchvision 0.19.1+cu121`, `transformers 4.57.6`, and `depth-anything-3 0.1.1`; `requirements/reconstruction.txt` pins the cu121 index plus `torch`, `transformers`, `depth-anything-3`, and `addict`.
- Training checkpoints `dit_hm3d.pt` and `dit_hm3d_cd.pt` stay local and gitignored under `models/checkpoints/`; the tracked `models/dit/train_consistency.py` plus recorded SHA256/metadata is the reproduce path, and checkpoint distribution is still an open decision.
- No TURN server or automatic WebRTC reconnection; local connectivity is required.
- CI covers backend lint/tests and frontend build/tests only; model, dataset, and evaluation suites are not run in CI and must be run locally.

## Future improvements

These were future goals at the end of Week 2; Week 3 implemented 4-step consistency distillation, the 30/100-step rollout metric, and the depth upgrade:

- 3-step consistency is evaluated and not selected; future work is speeding up the CPU splat renderer and VAE encode/decode that bound end-to-end turn latency, reducing hole-quality error (production hole SSIM is still negative), and real rendered-hole ground truth.
- Rollouts beyond 100 steps, 3-step consistency rollouts, and per-episode rollout breakdowns.
- 3D causal VAE and video input (not started), multi-photo pose estimation or phone AR, and house-scale scenes.
- Larger and more diverse training data, full multi-epoch GPU training, and broader held-out evaluation than the recorded 9-episode minival subset.
- Browser coverage beyond headless Chrome, manual interactive visual QC, steady-state browser end-to-end RTT; optional GPU-resident rendering if 512×512 at 10 FPS needs more headroom.
- Checkpoint distribution/handoff for `dit_hm3d.pt` and `dit_hm3d_cd.pt`.

## Documentation

- [`docs/week3/REPORT.md`](docs/week3/REPORT.md) — Week 3 report, evidence, measurements, limitations
- [`docs/week3/EVALUATION.md`](docs/week3/EVALUATION.md) - Week 3 measured evidence log (Days 15-21)
- [`docs/week2/REPORT.md`](docs/week2/REPORT.md) — Week 2 report, evidence, measurements, limitations
- [`docs/week2/API.md`](docs/week2/API.md) — upload → scene → WebRTC API
- [`docs/models/DIT.md`](docs/models/DIT.md) — action-conditioned DiT model card and held-out evaluation
- [`docs/dataset/HM3D_STATS.md`](docs/dataset/HM3D_STATS.md) and [`docs/dataset/DATASET_CARD.md`](docs/dataset/DATASET_CARD.md) — HM3D and Week 1 dataset facts
- [`docs/models/VAE.md`](docs/models/VAE.md), [`docs/models/VAE_CARD.md`](docs/models/VAE_CARD.md), [`docs/models/VAE_BENCHMARK.md`](docs/models/VAE_BENCHMARK.md) — VAE model and benchmark notes
- [`docs/week1/REPORT.md`](docs/week1/REPORT.md) — Week 1 report
- [`docs/decisions/week1.md`](docs/decisions/week1.md) — Week 1 decisions
- [`frontend/README.md`](frontend/README.md) — frontend setup and Day 14 runtime validation
