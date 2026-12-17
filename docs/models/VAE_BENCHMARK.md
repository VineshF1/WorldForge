# WorldForge — SD VAE Benchmark & Latent Inspection (Week 1)

## 1. Hardware & Environment

- **Model**: `stabilityai/sd-vae-ft-mse` (`float32`, `latent_scale = 0.18215`)
- **Device type**: `cpu` (`CUDA available: False`)
- **Hardware string (`platform.processor()`)**: `Intel64 Family 6 Model 142 Stepping 10, GenuineIntel`
- **Python / PyTorch**: `Python 3.14.3`, `torch==2.15.0+cpu`
- **Memory metric**: Process RSS in MB (`psutil==7.2.2`), since CUDA VRAM is not applicable on CPU.

## 2. Encode / Decode Latency & Memory Benchmark

Exact command:

```powershell
python -m models.vae.benchmark --sizes 1 8 32 --resolution 128
```

Configuration: `128x128` RGB input frames in `[-1, 1]`, `1` warmup iteration + `3` timed repeats per batch size `T`.

| T | Encode mean (ms) | Encode median (ms) | Decode mean (ms) | Decode median (ms) | RSS (MB) |
|---:|---:|---:|---:|---:|---:|
| 1 | 952.36 | 953.99 | 1976.97 | 2013.29 | 796.86 |
| 8 | 3540.92 | 3452.73 | 6904.52 | 6843.48 | 1161.98 |
| 32 | 22511.67 | 21996.02 | 47902.27 | 48208.02 | 1302.20 |

Observations:
- All three batch sizes (`T = 1, 8, 32`) completed without OOM on CPU, reaching `1302.20 MB` RSS at `T = 32`.
- Per-frame CPU encode/decode is ~`443 ms` encode / ~`863 ms` decode at `T = 8`, which makes `batch_size = 4` (`~32.95s` total for a 60-frame episode) practical for offline dataset encoding while GPU inference will be required in Week 2+ for real-time streaming.

## 3. Real Episode Latent Inspection (`ep_0001.npz`)

Exact commands:

```powershell
python -m models.vae.encode_dataset --manifest dataset/manifest.json --root dataset/raw --out dataset/processed/latents --limit 1
python -m models.vae.inspect_latents --path dataset/processed/latents/ep_0001.npz
```

Measured output:

- **File**: `dataset/processed/latents/ep_0001.npz` (`248390` bytes / `242.57 KB`)
- **Shape / Dtype**: `(60, 4, 16, 16)`, `float32`
- **Metadata**: `latent_scale = 0.1821500062942505`, `vae_model = stabilityai/sd-vae-ft-mse`, `source_episode = ep_0001`
- **Flags**: `OK (no NaN/Inf or near-zero variance channels)`

| Channel | Mean | Std | Min | Max |
|---:|---:|---:|---:|---:|
| `ch0` | `0.550136` | `0.732916` | `-2.121270` | `4.394827` |
| `ch1` | `0.293453` | `0.810597` | `-2.263510` | `5.159008` |
| `ch2` | `-0.078644` | `0.605881` | `-4.394977` | `1.532063` |
| `ch3` | `0.009256` | `0.472928` | `-2.349568` | `2.347053` |
