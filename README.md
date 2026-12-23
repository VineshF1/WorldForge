# WorldForge - Action-Conditioned Generative World Model Simulator

> Upload one room photo, walk through a reconstructed 3D scene, and let an action-conditioned DiT refine the regions the photo never saw. The renderer guarantees camera control; a generative model handles disoccluded holes, not the whole world.

WorldForge is an action-conditioned world model project. Keyboard input from a React canvas travels over WebRTC to a Python backend, which renders the scene, follows the player's actions, and returns frames plus frame metadata. Week 1 built the action-labelled dataset, SD VAE latents, dummy stream, and `actions` DataChannel. Week 2 adds two components behind the same loop:

- **Reconstruction branch** — a photo upload runs CPU monocular depth/normals inference and builds a layered 3D scene; camera motion is deterministic geometry in the CPU splat renderer.
- **Action-conditioned DiT** — a small pure-PyTorch Diffusion Transformer (7,395,344 parameters) refines only unobserved/hole pixels using previous latents and the canonical action index. Synthesized pixels are labelled generated, not ground truth.

Status: code, data, and integration are complete for the Week 2 scope and ready for mid review. Evidence and the exact mid-review statement are in [`docs/week2/REPORT.md`](docs/week2/REPORT.md). No physics, object-state persistence, or robotics-simulator validity is claimed.

## Features

- **Photo upload to walkthrough** — `POST /api/scenes` validates one JPEG/PNG photo (≤15 MB, long side ≥1024 px), writes depth/normals and a layered scene beside it under gitignored `backend/uploads/`, and activates it so the next video offer streams the scene.
- **Deterministic camera control** — WASD/arrow keys send canonical actions over the `actions` DataChannel; `MOVE_FORWARD`/`MOVE_BACKWARD` step `0.25 m`, `TURN_LEFT`/`TURN_RIGHT` yaw `30°`, and `RESET` returns to the shot pose. `TURN_LEFT` and `TURN_RIGHT` are opposite, repeatable directions.
- **Action-conditioned hole refinement** — missing/unobserved pixels form a hole mask; the DiT predicts a refined latent, composites only hole pixels, and preserves observed pixels verbatim. Frame metadata carries `generated` (`filled`, `reason`, `pixel_fraction`) and the UI labels pending/generated/unavailable regions.
- **Week 2 HM3D data** — 30 local episodes (`ep_1001`–`ep_1030`, 1,800 frames at 128×128, 10 FPS) across 10 HM3D minival scenes: 7 train scenes / 21 episodes, 3 held-out scenes / 9 episodes, plus 600 depth maps for 10 episodes. Frames, depth, and latents stay gitignored; the committed Week 1 manifest is unchanged.
- **Frozen contracts preserved** — action enum, latent schema, manifest schema, upload response shape, and WebRTC message shapes are unchanged from Week 1.
- **Verified WebRTC loop** — action acknowledgement median `1.63–2.20 ms` on the RTX 4060 host (under the 15 ms target); `refine_ms=157.786` and turn-to-refined `1.016 s` for the first turn with the trained checkpoint; renderer defaults remain 512×512 at 10 FPS.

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

## Tech stack

| Layer | Stack |
|---|---|
| Backend | Python, FastAPI, uvicorn, aiortc WebRTC, NumPy splat renderer |
| Frontend | React, TypeScript, Vite, Canvas renderer, Three.js no-stream fallback |
| Reconstruction | `depth-anything/Depth-Anything-V2-Small-hf` via PyTorch/transformers on CPU, layered scene builder |
| DiT | Pure PyTorch `ActionConditionedDiT` (DDPM epsilon objective, DDIM masked refinement) |
| VAE | `stabilityai/sd-vae-ft-mse` latents (`4×16×16` at 128×128) |
| Data | Habitat-Sim 0.3.3 + Habitat-Lab 0.3.320260507 / HM3D minival (Week 2); AI2-THOR 5.0.0 (Week 1) |
| Checks | pytest, ruff, vitest, tsc, `scripts/check_week1.py`, `scripts/check_actions.py` |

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
requirements/     Base, data, model, reconstruction, and dev Python dependencies
.github/          CI workflow
```

## Run it

### Base backend and frontend

Python 3.11 or newer works for the backend: CI runs 3.11 and local development has been verified on 3.13. The dashboard needs Node.js 20.19+ or 22.12+.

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
- RTX 4060 host: `python -m pytest backend/tests models/dit/tests models/vae/tests training/tests -q` → `198 passed, 2 skipped`; `check_actions.py` ack p50 `2.20 ms` / p95 `3.12 ms` / max `3.53 ms` (100/100 accepted); `check_actions.py --video` ack p50 `1.63 ms` / p95 `2.64 ms` / max `5.48 ms`, scene stream `512×512` at `10.0 FPS`.
- DiT training on the RTX 4060: 5,000 steps on 21 HM3D train episodes (1,176 windows), `0.0415 s/step`, final loss `0.206320`, checkpoint `88,881,074 bytes` (local, gitignored), reload on `cuda:0`.
- Renderer benchmark on the RTX 4060 host CPU: `512×512 = 21.47 ms/frame`, `768×768 = 34.05 ms/frame`, `1024×1024 = 59.07 ms/frame`; default stays `512×512`.
- Mid-review captures: local CPU aiortc direction probe measured `+323 px` for `TURN_LEFT` and `−324 px` for `TURN_RIGHT` (each repeated identically); RTX 4060 browser capture recorded a 40-frame walkthrough over `6,396.2 ms` (63 new stream frames), `resetClicks=0`, generated labels for 37 captures and pending for 3. Captures stay local/gitignored.

Full outputs, held-out DiT evaluation, purpose and limits of each number, and the not-measured list are in [`docs/week2/REPORT.md`](docs/week2/REPORT.md).

## Known limitations

- The DiT is small and its 5,000-step loss has not converged (final `0.206320`); held-out PSNR/SSIM evaluated a 20-step CPU checkpoint (`~11.2 dB`, SSIM `~0.22`). It refines unobserved regions only; the renderer guarantees camera control.
- CPU live refinement is slow (`~665 ms` refine / `~8.1 s` elapsed on the laptop); CUDA brings this to `~158 ms` / `~0.8 s`, still not interactive real-time. CUDA is required for practical refinement.
- The WebRTC renderer is NumPy CPU code; the GPU does not accelerate it. The default remains 512×512 at 10 FPS.
- One photo gives a room-scale scene; unphotographed areas are generated and labelled, and house-scale reconstruction is not demonstrated. Multi-photo pose estimation, video input, and long-run drift metrics are not measured.
- `PICK_OBJECT` is an imagined action label only and has `0` HM3D navigation labels; AI2-THOR remains the pick-label source. No physics, object-state persistence, or robotics-simulator validity is claimed.
- HM3D recordings use `habitat/hm3d-minival` (30 episodes, 1,800 frames, 10 scenes) locally and are not redistributed; the official HM3D `val` split was not downloaded. The local minival copy lacks semantic descriptors.
- The 4060 CUDA test environment used `torch 2.4.1+cu121` and `transformers 4.57.6`, not the `requirements/reconstruction.txt` pins (`torch==2.15.0`, `transformers==5.27.1`).
- No TURN server or automatic WebRTC reconnection; local connectivity is required. The validated browser is Chrome; responsive layout at 1280×720/900/1080 was not measured in Week 2.

## Documentation

- [`docs/week2/REPORT.md`](docs/week2/REPORT.md) — Week 2 report, evidence, measurements, limitations
- [`docs/week2/API.md`](docs/week2/API.md) — upload → scene → WebRTC API
- [`docs/models/DIT.md`](docs/models/DIT.md) — action-conditioned DiT model card and held-out evaluation
- [`docs/dataset/HM3D_STATS.md`](docs/dataset/HM3D_STATS.md) and [`docs/dataset/DATASET_CARD.md`](docs/dataset/DATASET_CARD.md) — HM3D and Week 1 dataset facts
- [`docs/models/VAE.md`](docs/models/VAE.md), [`docs/models/VAE_CARD.md`](docs/models/VAE_CARD.md), [`docs/models/VAE_BENCHMARK.md`](docs/models/VAE_BENCHMARK.md) — VAE model and benchmark notes
- [`docs/week1/REPORT.md`](docs/week1/REPORT.md) — Week 1 report
- [`docs/decisions/week1.md`](docs/decisions/week1.md) — Week 1 decisions
- [`frontend/README.md`](frontend/README.md) — frontend setup and Day 14 runtime validation
