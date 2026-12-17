# WorldForge VAE Module (`models/vae`)

Pretrained 2D SD VAE baseline (`stabilityai/sd-vae-ft-mse`), experimental 3D causal VAE adapter (`THUDM/CogVideoX-2b`), atomic `.npz` latent I/O, reconstruction metrics, and benchmarking tools.

## 1. Install

Create a virtual environment and install the ML dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements/model.txt
.\.venv\Scripts\python.exe -m pip install -r requirements/dev.txt
```

If using an NVIDIA GPU with CUDA, install `torch` and `torchvision` from the PyTorch wheel index matching your CUDA version before installing `requirements/model.txt` (example for CUDA 12.4):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements/model.txt
```

Verify the environment:

```powershell
python scripts/check_env.py
```

## 2. Encode One Frame

Run the smoke check (uses `dataset/raw/ep_0001/frames/000000.png` if present, otherwise a `128x128` RGB gradient) and save a side-by-side PNG to `models/vae/outputs/check_vae.png`:

```powershell
python -m scripts.check_vae
```

Compute PSNR/SSIM (`data_range=2.0` in `[-1, 1]`) and save `original | reconstructed | abs diff`:

```powershell
python -m models.vae.roundtrip --frame dataset/raw/ep_0001/frames/000000.png --out models/vae/outputs/roundtrip.png
```

Experimental 3D causal VAE smoke check (5 synthetic `64x64` frames, writes only to `models/vae/outputs/`):

```powershell
python -m scripts.check_video_vae
```

## 3. Encode Episodes from Manifest

Encode all episodes listed in `dataset/manifest.json` into `dataset/processed/latents/<episode_id>.npz`:

```powershell
python -m models.vae.encode_dataset --manifest dataset/manifest.json --root dataset/raw --out dataset/processed/latents --overwrite
```

Useful flags: `--batch-size 4`, `--device auto`, `--limit 1`, `--frame-size 128`, `--overwrite`.

## 4. Inspect Latents & Benchmark

Inspect shape, dtype, per-channel statistics, metadata, file size, and NaN/Inf/collapsed-channel flags:

```powershell
python -m models.vae.inspect_latents --path dataset/processed/latents/ep_0001.npz
```

Benchmark encode/decode latency and memory across `T = 1, 8, 32` at `128x128`:

```powershell
python -m models.vae.benchmark --sizes 1 8 32 --resolution 128
```

## 5. Run Tests & Lint

```powershell
python -m pytest models/vae/tests -q
ruff check models
```

Optional real-weight integration tests are skipped by default and enabled with:

```powershell
$env:WORLDFORGE_TEST_MODELS="1"
$env:WORLDFORGE_TEST_VIDEO_VAE="1"
python -m pytest models/vae/tests -q
```
