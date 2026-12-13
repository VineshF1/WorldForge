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
```

The frontend checks run from `frontend/`:

```bash
npx tsc --noEmit
npm run lint
npm test -- --run
npm run build
```
