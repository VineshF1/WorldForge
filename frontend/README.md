# WorldForge Frontend

The React + TypeScript frontend for **WorldForge - Action-Conditioned Generative World Model Simulator**.

## Requirements

- Node.js 20.19+ or 22.12+
- npm
- Python backend for WebRTC signaling and video streaming

## Installation

From the `frontend/` directory:

```bash
npm ci
```

## Environment Configuration

Create a `.env` file inside `frontend/`.

```env
VITE_SIGNALING_URL=http://127.0.0.1:8000
```

See `.env.example` for the template.

The signaling URL defaults to `http://127.0.0.1:8000` if the variable is not configured.

## Development

```bash
npm run dev
```

Open `http://localhost:5173`.

## Available Commands

| Command | Purpose |
|---|---|
| `npm ci` | Install dependencies from the lockfile |
| `npm run dev` | Start development server |
| `npm test -- --run` | Run tests |
| `npm run build` | Create production build |
| `npx tsc --noEmit` | Check TypeScript types |

Production files are generated in `dist/`.

## Architecture

The frontend is organized around three main flows:

### 1. Application and WebRTC connection

```text
App -> useWebRTC -> services/signaling.ts
```

The application uses `useWebRTC` to manage the WebRTC connection. The signaling service communicates with the Python backend to exchange the SDP offer and answer.

### 2. Keyboard actions and DataChannel

```text
useKeyboardActions -> useActionChannel -> DataChannel
```

Keyboard input is converted into WorldForge actions and transmitted through the actions DataChannel. The backend acknowledges received actions.

### 3. Video rendering

```text
VideoStage -> useCanvasRenderer -> Canvas
```

The video stream is received through WebRTC and rendered onto a canvas.

## Current Features

- React + TypeScript dashboard.
- WebRTC connection to the Python backend.
- Canvas-based video rendering using a hidden video decoder.
- Start and Reset controls.
- Connection status display.
- Keyboard action capture and sequence counter.
- Keyboard control legend.
- DataChannel ping/pong latency measurement.
- Video frame draw counter.
- Video FPS measurement using `requestVideoFrameCallback` with a timer fallback.
- Performance overlay showing FPS, latency, connection state, current action, and frame count.
- Stage error boundary with a retry button.
- Action transmission over the actions DataChannel with server acknowledgements.
- Acknowledgement latency, averaged over the last 20 acknowledgements.

## Keyboard Controls

| Key | Action |
|---|---|
| W / Arrow Up | MOVE_FORWARD |
| S / Arrow Down | MOVE_BACKWARD |
| A / Arrow Left | TURN_LEFT |
| D / Arrow Right | TURN_RIGHT |
| E | PICK_OBJECT |
| Escape | STOP |
| R | RESET |

Repeated keydown events are ignored. Keyboard events originating from input, textarea, and content-editable elements are ignored.

## WebRTC Connection Flow

1. Frontend requests backend configuration from `/api/config`.
2. Creates a WebRTC peer connection and a receive-only video transceiver.
3. Creates the `actions` DataChannel.
4. Creates an SDP offer and waits for ICE gathering.
5. Sends the offer to `/offer`.
6. Applies the backend SDP answer.
7. Receives the video stream and renders it on the canvas.

## Backend Configuration

| Setting | Value |
|---|---|
| Backend | `127.0.0.1:8000` |
| Frontend | `localhost:5173` |
| Signaling endpoint | `POST /offer` |
| Configuration endpoint | `GET /api/config` |
| DataChannel | `actions` |
| Dummy video | 640x480 at 10 FPS |

## Photo-to-Walkthrough Procedure

Use the repository virtual environment for backend commands so the API runs
with the same Python packages that provide depth inference. From the repository
root:

```bash
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements/base.txt
.\.venv\Scripts\python.exe -m pip install -r requirements/reconstruction.txt
```

Start the backend from the repository root:

```bash
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Start the frontend in a second terminal:

```bash
cd frontend
npm ci
npm run dev
```

Open `http://localhost:5173`, select one JPEG or PNG room photo (long side at
least 1024 pixels, under 15 MB), and choose **Upload photo**. The upload request
validates the image, runs depth and normal estimation, builds a layered scene,
and activates it for the next WebRTC connection. The UI starts the walkthrough
after upload; if WebRTC negotiation fails, the reconstructed scene viewer stays
available and **Start** can retry the connection.

Keyboard turns are sent through the `actions` DataChannel: **A** or **←** sends
`TURN_LEFT`; **D** or **→** sends `TURN_RIGHT`. The acknowledgement confirms
that the backend accepted the action. It does not by itself prove that the
camera view visibly moved; inspect the received scene frames for that.

Frame metadata arrives on the same DataChannel. The generated-region label is
based on its `generated` metadata: generated/refined areas, pending/unfilled
holes, or no label for a photographed-only view. If the model/checkpoint is
unavailable, the backend metadata reports that the region was not filled; the
UI must not present it as generated ground truth.

## Performance and Troubleshooting

- The scene renderer targets 512×512 at 10 FPS. The viewer overlay reports
  received video FPS and action acknowledgement latency. `scripts/check_actions.py`
  measures DataChannel acknowledgements; `--video` also checks received frames
  and frame metadata for an active uploaded scene.
- If Uvicorn is started from a Python environment without `torch` and
  `transformers`, the backend can still serve the dummy stream but photo upload
  returns HTTP 503. Confirm the interpreter with
  `\.venv\Scripts\python.exe -c "import torch, transformers"` and launch the
  backend with that same interpreter. A missing depth model cache also prevents
  upload when offline; the first online model load retrieves the public model.
- No TURN server is configured. Local connectivity is required for this
  development setup; automatic WebRTC reconnection is not provided.
- Reset returns the renderer camera to the uploaded shot pose. It does not
  persist object interactions or provide physics.
- CPU-only depth inference, VAE encode/decode, and DiT refinement are slow
  (seconds per turn in the live loop) and are not real-time; a GPU is required
  for interactive refinement.
- Uploads and generated scene files are local under the ignored backend uploads
  directory. Do not commit photos or scene artifacts.

## Day 14 Runtime Validation (2026-12-23)

Environment: Windows, project venv Python 3.12.10, PyTorch 2.14.1+cu132,
Transformers 5.27.1, CUDA available on NVIDIA GeForce RTX 3050 Laptop GPU
(4 GiB). The repository reconstruction pin is `torch==2.15.0`; this venv's
Torch version differs from that pin, but imports, CUDA probing, CPU depth
inference, and the tested upload succeeded without changing packages.

| Scenario | Observed result |
|---|---|
| Backend health | `GET /health` returned HTTP 200 and `status: ok` from the venv-backed server. |
| Synthetic depth | Depth Anything V2 initialized successfully. A generated gradient-and-shape 1024×768 PNG produced finite float32 depth `(768, 1024)`, `depth.png`, and `normals.png` with CPU inference. Reported inference time: **741.84 ms**. Temporary files were removed. |
| Scene upload and build | `POST /api/scenes` returned HTTP 200 and scene ID `34628432c8584ce3b7616cd910963bb1`. Descriptor was ready with 19,200 vertices and 37,842 triangles. Renderer disconnect cleanup removed the temporary upload afterward. |
| 30+ frame walkthrough | Headless aiortc probe received **40 consecutive 512×512 frames** over **3.899 s**; observed rate **10.00 FPS**, with no gaps or interruptions. Metadata arrived for all 40 frames, with indices **0–39** and no gaps. |
| Frame metadata and generated labels | 40 metadata messages accompanied frames 0–39; index step was consistently 1. Observed reasons: `mask_empty` and `model_unavailable`, with corresponding labels “no generated region (mask empty; observed geometry preserved)” and “unobserved renderer region (model unavailable; not filled)”. |
| TURN_LEFT / TURN_RIGHT | `scripts/check_actions.py --video` accepted 100/100 actions. A separate six-action repeated/alternating left-right probe received accepted acknowledgements for all six. Manual browser verification confirmed **A visibly turned the camera left** and **D visibly turned it right**. |
| Performance | `scripts/check_actions.py --video` (100 actions, 3 turn/move probes) measured action acknowledgement latency p50 **14.51 ms**, p95 **40.14 ms**, max **41.49 ms**; action-to-frame latency p50 **119.2 ms**, p95 **122.1 ms**, max **122.1 ms**. The 40-frame probe measured 10.00 FPS over 3.899 s. End-to-end perceived camera movement latency was measured separately in the live browser (below). |
| Manual browser verification | Photo upload completed successfully and WebRTC streaming became active. The generated-region label correctly showed the unavailable refinement model state. Browser-visible left and right camera movement was verified with A and D. No screenshot or video recording was captured. |
| Optional refinement checkpoint | `models/checkpoints/dit_hm3d_smoke.pt` was unavailable in the browser validation run. Refinement was not validated there; metadata reported `model_unavailable` and the browser showed “Unobserved region not filled”. No successful generated or refined region is claimed for that run. |
| Additional local refinement probe (checkpoint present, CPU) | With `models/checkpoints/dit_hm3d_smoke.pt` loaded on CPU, a 14 s `TURN_RIGHT` probe received 140 frames and 140 metadata messages: 1 `mask_empty`, 76 `refining`, and 63 `refined` (`filled=true`, `pixel_fraction=0.4766`, label “generated (DiT hole refinement; unobserved regions synthesized, not ground truth)”). |
| Live browser verification (real Chrome 159, local checkpoint on CPU) | Synthetic 1024×768 photo uploaded; connection reached `connected` and the overlay showed **8–11 FPS**, **2–26 ms** latency, stream receiving, and frames advancing from 2,655 to 10,534 during the probe. `TURN_LEFT` showed a pending label, then a **48% generated region** labelled “Generated region · 48% of view / generated (DiT hole refinement; unobserved regions synthesized, not ground truth)”; `TURN_RIGHT` returned to the baseline view. A second left/right pair returned to the same views. Screenshots were captured for this check and kept out of git. |
| Object permanence and determinism | In the live browser, the blue object's pixel-mask centroid at baseline was (270.72, 262.14). After a left/right round trip it was (270.91, 262.47) and after the second round trip (271.35, 261.91) — same object position within 0.7 px. Repeated left views had centroids within 0.2 px and mask counts within 0.6%. Moving forward (`W`) kept the object visible (centroid 271.90, 262.68 during the 4% pending refinement) and `S` returned to baseline within 0.4 px. |
| Perceived camera movement latency | Keypress → first changed canvas frame in the real browser: A 179.1 ms, D 161.1 ms, A 189.1 ms, D 147.1 ms, W 183.3 ms, S 351.1 ms (median **181 ms**; includes the 10 FPS frame interval). |

Frontend automated checks on PR #50 head (`7841257`):
`npm test -- --run` — 12 files, 123 tests passed; `npm run lint`,
`npx tsc --noEmit`, and `npm run build` passed. Backend `test_depth.py` passed
(11 tests), and selected scene-build/renderer tests passed (3 tests). A larger
selected backend workflow run stalled on its first `test_flow.py` upload test
without a result; that suite is not counted as passed. Pytest also warned that
it could not write its cache under the workspace `.pytest_cache` directory.

---

**Project:** WorldForge
**Development phase:** Week 2 - Photo-to-world runtime validation
