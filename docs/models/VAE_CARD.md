# WorldForge — VAE Model Card (`v0.1`, Week 1)

## 1. Model Summary

| Role | Model ID | Diffusers Class | Status |
|---|---|---|---|
| Week 1 Baseline (Frozen) | `stabilityai/sd-vae-ft-mse` | `AutoencoderKL` | Active — produces Week 1 `.npz` dataset latents |
| Experimental 3D Causal Adapter | `THUDM/CogVideoX-2b` (`subfolder="vae"`) | `AutoencoderKLCogVideoX` | Experimental — isolated to `models/vae/outputs/` |

Both wrappers share the `[T, C, H, W]` Python interface (`encode` / `decode` in `[-1, 1]`, `eval()`, `torch.no_grad()`):
- Baseline wrapper: `models/vae/sdvae.py` (`SDVAE`)
- Experimental 3D wrapper: `models/vae/cogvideo.py` (`CogVideoVAE`)

## 2. Inputs, Outputs, Normalization, and Scaling

### SD VAE Baseline (`SDVAE`)

- **Input**: RGB frame tensor `[T, 3, H, W]`, `torch.float32`, normalized to `[-1, 1]` via `(uint8 / 127.5) - 1.0`. Default Week 1 frame size is `128x128` (`H`, `W` must be positive multiples of `8`).
- **Encode**: Deterministic `latent_dist.mode() * 0.18215` -> `[T, 4, H/8, W/8]` (`[T, 4, 16, 16]` at `128x128`), `float32`.
- **Decode**: `vae.decode(latents / 0.18215).sample` -> `[T, 3, H, W]` in `[-1, 1]`.
- **Scaling factor**: `0.18215` (`float32` scalar).

### 3D Causal Adapter (`CogVideoVAE`, Experimental)

- **Input**: `[T, 3, H, W]` in `[-1, 1]`, permuted internally to `[1, 3, T, H, W]`.
- **Encode**: Deterministic `latent_dist.mode() * scaling_factor`, permuted back to `[T_lat, C_lat, h, w]` (e.g., `(5, 3, 64, 64)` -> `(2, 16, 8, 8)`).
- **Decode**: Inverts layout and divides by `scaling_factor` (e.g., `(2, 16, 8, 8)` -> `(8, 3, 64, 64)`).
- **Scaling factor**: Reads `vae.config.scaling_factor` (`1.15258426` on `THUDM/CogVideoX-2b`); falls back to `1.0` if absent.

## 3. Latent File Schema & Exact Encoding Command

Week 1 `.npz` files under `dataset/processed/latents/<episode_id>.npz` are written atomically via `models/vae/latent_io.py` (`save_latents` writes `path.with_suffix(".tmp.npz")` and calls `os.replace`) and are strictly SD-VAE-only:

| Key | Dtype | Shape | Semantics |
|---|---|---|---|
| `latents` | `float32` | `[T, 4, H/8, W/8]` | Scaled by `latent_scale`; finite only (NaN/Inf and non-`float32` rejected) |
| `actions` | `int64` | `[T]` | Canonical indices `0..7` aligned with `actions.json` |
| `frame_indices` | `int64` | `[T]` | Exact sequence `0..T-1` matching `latents.shape[0]` and `actions.shape[0]` |
| `latent_scale` | `float32` | `()` (scalar) | `0.18215` |
| `vae_model` | `str` | scalar | Hugging Face model ID (`stabilityai/sd-vae-ft-mse`) |
| `source_episode` | `str` | scalar | Episode ID (e.g. `ep_0001`) |

Exact command to encode all episodes in `dataset/manifest.json`:

```powershell
python -m models.vae.encode_dataset --manifest dataset/manifest.json --root dataset/raw --out dataset/processed/latents --overwrite
```

## 4. Measured Performance & Hardware

- **Hardware**: `Intel64 Family 6 Model 142 Stepping 10, GenuineIntel` (`cpu`, `CUDA available: False`, `Python 3.14.3`, `torch==2.15.0+cpu`).
- **Memory metric**: Peak VRAM is `N/A (CPU)`; process RSS (`MB`) measured via `psutil==7.2.2`.
- **SD VAE round-trip quality (`128x128` synthetic RGB gradient, `data_range=2.0`)**: `PSNR = 37.1806 dB`, `SSIM = 0.976895`.
- **SD VAE latency benchmark (`128x128`, 1 warmup + 3 repeats)**:

| T | Encode mean (ms) | Encode median (ms) | Decode mean (ms) | Decode median (ms) | RSS (MB) |
|---:|---:|---:|---:|---:|---:|
| 1 | 952.36 | 953.99 | 1976.97 | 2013.29 | 796.86 |
| 8 | 3540.92 | 3452.73 | 6904.52 | 6843.48 | 1161.98 |
| 32 | 22511.67 | 21996.02 | 47902.27 | 48208.02 | 1302.20 |

- **CogVideoX-2b CPU smoke (`5` frames, `64x64`)**: `encode=1.64s`, `decode=4.03s` (warm cache), `Peak VRAM: N/A (CPU)`.

## 5. Known Limitations

- **2D baseline vs. 3D causal target**: `SDVAE` encodes every frame independently (`temporal factor = 1`), providing no temporal compression or causal cross-frame latent smoothing. `CogVideoVAE` is an experimental Week 1 prototype only and cannot write into `dataset/processed/latents/` without revising the team contract (`latent_channels`, `temporal_scale`).
- **Resolution**: Week 1 operates at `128x128` input resolution (`16x16` spatial latents), which limits fidelity on small objects and sharp edges.
- **CPU speed**: Without an NVIDIA CUDA GPU, encode/decode runs at ~`0.95s` / ~`1.98s` for a single `128x128` frame and ~`22.0s` / ~`48.2s` for `T=32`, which is suitable for offline dataset encoding (`batch_size=4`) but too slow for real-time Week 2+ WebRTC streaming without GPU acceleration.

## 6. Intended Use & Out-of-Scope Use

- **Intended use**: Offline encoding of Week 1 action-labelled navigation episodes (`128x128` RGB frames) into validated `.npz` latents for `N=4` context-window DiT training (`training/dataset.py`) and reconstruction quality benchmarking.
- **Out-of-scope use**: Real-time inference on CPU, storing 3D VAE or depth-frame latents in `dataset/processed/latents/`, fine-tuning or distilling VAE weights in Week 1, or deployment outside controlled research/simulation environments.
