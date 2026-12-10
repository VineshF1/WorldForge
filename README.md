# WorldForge

Action-conditioned generative world model simulator: keyboard actions travel over WebRTC from a React canvas, and an AI model generates the next frames.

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
