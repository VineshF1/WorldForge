# WorldForge - Action-Conditioned Generative World Model Simulator

WorldForge is an action-conditioned generative world model. Instead of rendering a hand-built game world, it learns to predict the next frames from the player's actions: keyboard input from a React canvas travels over WebRTC to a Python backend, and a generative model returns the next frame of an imagined 3D environment. The goal is a real-time, interactive simulator that can be driven like a game and compared against recorded ground truth.

## Repository layout

```text
backend/        FastAPI app, WebRTC signaling, tests
dataset/        Raw episodes, processed latents, metadata
models/         VAE and DiT model code
training/       Dataset loaders and training loops
evaluation/     Metrics and evaluation scripts
scripts/        Check and integration scripts
docs/           Decisions and the Week 1 report
requirements/   Python dependencies
.github/        CI workflow
```

## Quick start

Python 3.11 or 3.12 is required. Python 3.13 is not supported by the `aiortc`/`torch` wheels.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements/base.txt
```

Run the checks:

```bash
python -m pytest backend/tests -q
ruff check backend
```
