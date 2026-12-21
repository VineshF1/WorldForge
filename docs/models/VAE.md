# WorldForge — Week 1 VAE Plan & Latent Contract

## 1. Week 1 VAE Plan

Week 1 delivers a verified, reproducible latent encoding pipeline for action-labelled episode frames without training a diffusion model yet:

| Day | Deliverable | Target |
|---|---|---|
| Day 1 | Latent I/O contract & env check | `models/vae/latent_io.py`, `models/vae/tests/test_latent_io.py`, `scripts/check_env.py`, `requirements/model.txt`, `docs/models/VAE.md` |
| Day 2 | SD VAE baseline single-frame encode/decode | Load pretrained 2D SD VAE and round-trip a single frame |
| Day 3 | Reconstruction quality metrics | Compute PSNR and SSIM on round-tripped frames (`scikit-image`) |
| Day 4 | Batch episode encoding | Encode episode frames into `dataset/processed/latents/<episode_id>.npz` |
| Day 5 | 3D causal VAE adapter | Prototype 3D causal adapter writing only to `models/vae/outputs/` (CPU fallback smoke at `64x64x5` if no GPU) |
| Day 6 | Latent inspection & benchmark | Inspect latent statistics and measure encode/decode latency |
| Day 7 | Model card & PR | Publish `docs/models/VAE_CARD.md` and merge to `main` via PR |

## 2. Architecture Targets

### SD VAE Baseline (Week 1 Frozen Contract)

- **Model family**: Pretrained Stable Diffusion 2D VAE (e.g., `stabilityai/sd-vae-ft-mse` or `runwayml/stable-diffusion-v1-5` VAE).
- **Compression factors**: Spatial factor `8`, temporal factor `1` (frame-independent encoding).
- **Channels**: `4`.
- **Latent scaling**: `latent_scale = 0.18215` (`float32` scalar).
- **Compute fallback**: If CUDA is unavailable or OOM occurs, run on CPU at `128x128` resolution with batch size `4`.

### 3D Causal Adapter Target (Day 5 Exploration)

- **Goal**: Evaluate a 3D causal VAE / adapter that models short temporal chunks causally (no future-frame leakage).
- **Isolation rule**: 3D VAE experiments **must not** write into `dataset/processed/latents/` using the 2D SD VAE schema. Store 3D outputs under `models/vae/outputs/` (gitignored) and document tensor shapes. Promoting a 3D VAE requires revising the team contract first to add `latent_channels` and `temporal_scale`.
- **CPU smoke target**: `64x64x5` (`[B, C, T=5, H=64, W=64]`) when CUDA is unavailable.

## 3. Input / Output Contract

### Inputs

- RGB episode frames from `dataset/raw/<episode_id>/frames/000000.png ...` (`128x128` default `frame_size` at `10` FPS, normalized to `[-1, 1]` for SD VAE encoding).
- Aligned per-frame action log `dataset/raw/<episode_id>/actions.json`, mapped to canonical indices `0..7` (`NONE`, `MOVE_FORWARD`, `MOVE_BACKWARD`, `TURN_LEFT`, `TURN_RIGHT`, `PICK_OBJECT`, `STOP`, `RESET`).

### Outputs (`dataset/processed/latents/<episode_id>.npz`)

Written atomically via `models/vae/latent_io.py` (`save_latents` writes `path.with_suffix(".tmp.npz")` and replaces `path`):

| Key | Dtype | Shape | Constraints / Meaning |
|---|---|---|---|
| `latents` | `float32` | `[T, 4, H/8, W/8]` | Scaled by `latent_scale`; finite only (NaN/Inf and non-`float32` rejected) |
| `actions` | `int64` | `[T]` | Canonical action indices aligned with `actions.json` |
| `frame_indices` | `int64` | `[T]` | `0..T-1`; length must match `latents.shape[0]` and `actions.shape[0]` |
| `latent_scale` | `float32` | `()` (scalar) | `0.18215` for SD VAE |
| `vae_model` | `str` | scalar | Non-empty Hugging Face model ID |
| `source_episode` | `str` | scalar | Non-empty episode ID |

Downstream context-window sample slicing (`N = 4`):

```python
for t in range(N - 1, T - 1):
    context = latents[t - N + 1 : t + 1]  # [N, 4, H/8, W/8]
    action = actions[t + 1]               # int64 scalar
    target = latents[t + 1]               # [4, H/8, W/8]
```

## 4. Environment Setup & Installed Versions

### Exact Setup Commands

CPU environment (used on this machine with `Intel(R) UHD Graphics 620`, no NVIDIA CUDA GPU):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements/model.txt
.\.venv\Scripts\python.exe -m pip install -r requirements/dev.txt
```

If running on an NVIDIA GPU machine with CUDA, install `torch` and `torchvision` explicitly from the PyTorch wheel index matching the host CUDA version (do not assume the default PyPI wheel includes CUDA support), then install the remaining dependencies:

```bash
# Example for CUDA 12.4 (replace cu124 with your installed CUDA version, e.g. cu121 or cu126):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements/model.txt
```

For backend hole refinement, `HoleRefiner` defaults to `device="auto"` and selects CUDA only when the installed PyTorch build reports `torch.cuda.is_available()`; a CPU-only wheel remains on CPU.

### Recorded Package Versions (Verified on Python `3.14.3`)

`requirements/model.txt` intentionally leaves versions unpinned; the exact versions installed and verified on `2026-12-10` are:

| Package | Installed Version | Notes |
|---|---|---|
| `python` | `3.14.3` | Host interpreter |
| `torch` | `2.15.0` (`2.15.0+cpu`) | CPU wheel; `CUDA available: False` |
| `torchvision` | `0.29.2` (`0.29.2+cpu`) | CPU wheel |
| `diffusers` | `0.43.0` | Hugging Face Diffusers |
| `transformers` | `5.27.0` | Hugging Face Transformers |
| `accelerate` | `1.16.0` | Model loading / device placement |
| `safetensors` | `0.8.0` | Safe weight serialization |
| `scikit-image` | `0.26.0` | PSNR / SSIM evaluation |
| `numpy` | `2.5.5` | `.npz` latent I/O |
| `pillow` | `13.0.0` | Frame image I/O |

Dev tools verified alongside `requirements/model.txt`: `pytest==9.2.0`, `ruff==0.17.7`.

## 5. Verification Commands

Run from the repository root with `.venv` active (or via `.\.venv\Scripts\...`):

```powershell
.\.venv\Scripts\python.exe scripts/check_env.py
.\.venv\Scripts\python.exe -m scripts.check_vae
.\.venv\Scripts\python.exe -m scripts.check_video_vae
.\.venv\Scripts\python.exe -m models.vae.roundtrip --frame dataset/raw/ep_0001/frames/000000.png --out models/vae/outputs/roundtrip.png
.\.venv\Scripts\python.exe -m pytest models/vae/tests -q
.\.venv\Scripts\ruff.exe check models scripts/check_env.py scripts/check_vae.py scripts/check_video_vae.py
```

## 6. Day 3 Round-Trip Reconstruction Metrics

Measured locally on CPU (`Intel64 Family 6 Model 142 Stepping 10, GenuineIntel`, `torch==2.15.0+cpu`, `stabilityai/sd-vae-ft-mse`, `float32`, `data_range=2.0` in `[-1, 1]` float space):

- **Exact command**:
  ```powershell
  python -m models.vae.roundtrip --frame dataset/raw/ep_0001/frames/000000.png --out models/vae/outputs/roundtrip.png
  ```
- **Input**: synthetic `128x128` RGB gradient (fallback triggered because `dataset/raw/ep_0001/frames/000000.png` was not present locally)
- **Latent shape**: `(1, 4, 16, 16)`
- **Encode time**: `1054.86 ms`
- **Decode time**: `2347.49 ms`
- **PSNR**: `37.1806 dB`
- **SSIM**: `0.976895`
- **Visual output**: `models/vae/outputs/roundtrip.png` (`original | reconstructed | abs diff`)

## 7. Day 5 3D Causal VAE Adapter (`CogVideoVAE`)

- **Module**: `models/vae/cogvideo.py` (`CogVideoVAE`) wrapping `diffusers.AutoencoderKLCogVideoX.from_pretrained("THUDM/CogVideoX-2b", subfolder="vae")`.
- **Interface & layout**: Accepts `[T, 3, H, W]` in `[-1, 1]`, permutes to `[1, 3, T, H, W]` for `AutoencoderKLCogVideoX`, encodes deterministically via `latent_dist.mode() * latent_scale`, and permutes back to `[T_lat, C_lat, h, w]`; `decode()` inverts the layout.
- **Scaling factor**: Reads `vae.config.scaling_factor` (`1.15258426` on `THUDM/CogVideoX-2b`); if `scaling_factor` is absent on `vae.config`, falls back to `1.0`.
- **CPU smoke run (`python -m scripts.check_video_vae`)**:
  - Input: `5` synthetic `64x64` frames (`(5, 3, 64, 64)`, `torch.float32`, CPU)
  - Latent shape: `(2, 16, 8, 8)` (`torch.float32`, `min: -5.812283`, `max: 4.257412`)
  - Decoded shape: `(8, 3, 64, 64)` (`torch.float32`)
  - Elapsed: `encode=1.69s`, `decode=4.18s` (plus `load=174.24s` including initial download); Peak VRAM: `N/A (CPU)`
  - Output saved to gitignored `models/vae/outputs/check_video_vae.png` (never written to `dataset/processed/latents/`).
