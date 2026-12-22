# WorldForge - Action-Conditioned Generative World Model Simulator

WorldForge is an action-conditioned generative world model. Instead of rendering a hand-built game world, it learns to predict the next frames from the player's actions: keyboard input from a React canvas travels over WebRTC to a Python backend, and a generative model returns the next frame of an imagined 3D environment. The goal is a real-time, interactive simulator that can be driven like a game and compared against recorded ground truth.

## Repository layout

```text
backend/        FastAPI app, WebRTC signaling, tests
frontend/       React + Vite dashboard and action input
dataset/        Raw episodes, processed latents, metadata
models/         VAE and DiT model code
training/       Dataset loaders and training loops
evaluation/     Metrics and evaluation scripts
scripts/        Check and integration scripts
docs/           Decision records, model notes, and the Week 1 report
requirements/   Python dependencies
.github/        CI workflow
```

## Quick start

Python 3.11 or newer works for the backend: CI runs 3.11 and local development here has been verified on 3.13. Model work adds `requirements/model.txt` (`torch`, `diffusers`). The dashboard needs Node.js 20.19+ or 22.12+, which is what Vite 8 accepts.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements/base.txt
```

### Optional GPU / DiT refinement setup

Hole refinement with the DiT model needs the model dependencies and, on an NVIDIA GPU machine such as an RTX 4060, a CUDA-enabled PyTorch build. Install `torch` and `torchvision` from the PyTorch wheel index matching the machine's CUDA version before installing `requirements/model.txt`:

```bash
# Example for CUDA 12.4 (replace cu124 with your installed CUDA version):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements/model.txt
```

`HoleRefiner` defaults to `device="auto"`: it uses CUDA when `torch.cuda.is_available()` is true and falls back to CPU otherwise, so a CPU-only torch wheel stays on CPU. Set `WORLDFORGE_DIT_CHECKPOINT` to a DiT checkpoint to enable refinement; the backend preloads it at startup and refines holes asynchronously. See `docs/models/VAE.md` for the full environment details.

### Photo upload / reconstruction setup

The `POST /api/scenes` upload pipeline runs monocular depth/normals inference
and builds the layered scene. Install `requirements/reconstruction.txt` (CPU
torch + transformers; ~99 MB weights download to the Hugging Face cache) in the
backend environment to enable it. Base installs still serve the Week 1 dummy
stream, and the upload returns `503` when the depth dependencies are missing.
The endpoints and the upload → walkthrough flow are documented in
`docs/week2/API.md`.

Start the backend:

```bash
python -m uvicorn backend.app.main:app --port 8000
```

Start the dashboard in a second terminal:

```bash
cd frontend
npm install
npm run dev
```

The dashboard is at `http://localhost:5173`. The backend answers `http://127.0.0.1:8000/health` and `http://127.0.0.1:8000/api/config`.

Run the checks:

```bash
python -m pytest backend/tests -q
ruff check backend scripts
```

With the backend running, the WebRTC scripts exercise the real transport:

```bash
python scripts/check_signaling.py   # DataChannel handshake and ping/pong
python scripts/check_stream.py      # receives 10 frames of the dummy video track
python scripts/check_actions.py     # 100 actions over the DataChannel, ack latency
python scripts/check_actions.py --video  # same loop through the active scene track
```

The frontend checks run from `frontend/`:

```bash
npx tsc --noEmit
npm run lint
npm test -- --run
npm run build
```
