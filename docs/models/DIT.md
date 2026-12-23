# WorldForge — Action-Conditioned DiT Model Card (Week 2)

## 1. Component Roles & Scope

- **Camera control (`backend/app/render.py`)**: The CPU splat renderer (`SceneGeometry` + `CameraPose`) guarantees exact camera motion (`0.25 m` forward/backward, `30 deg` left/right yaw, `RESET`).
- **Hole refinement (`models/dit/`)**: `ActionConditionedDiT` refines **unobserved regions** (disocclusion and out-of-frustum holes marked by `backend/app/hole_mask.py`). **The DiT does not generate the world alone**; observed pixels from the renderer are preserved verbatim.
- **No physics or object-state claims**: Synthesized hole pixels are explicitly labelled as generated (`generated_label` in `models/dit/refine.py` and `backend/app/refinement.py`). `PICK_OBJECT` is an imagined action label only and does not modify object state or simulate physics/robotics.

## 2. Architecture (`models/dit/model.py`)

- **Model class**: `ActionConditionedDiT` configured via `DiTConfig` (pure PyTorch `nn.Module`, zero pretrained DiT download).
- **Parameterisation**: `prediction_type = "epsilon"` (DDPM linear beta schedule `1e-4 -> 0.02`, `1000` timesteps).
- **Tensor contract** (preserves frozen Week 1 SD VAE latent schema):
  - `context`: `[B, N, 4, 16, 16]` (or unbatched `[N, 4, 16, 16]`, `N=4` default, `float32`)
  - `action`: `[B]` canonical `int64` index in `0..7`
  - `noisy_target`: `[B, 4, 16, 16]` (`float32`), `timestep`: `[B]`
  - Output: predicted noise `[B, 4, 16, 16]` (`[4, 16, 16]` unbatched)
- **Configurations**:
  - Default scaffold (`models/dit/smoke.py`): `hidden_dim=256`, `depth=6`, `num_heads=8`, `patch_size=2` (`7,395,344` parameters).
  - Compact CPU smoke config (`models/dit/train.py`): `hidden_dim=128`, `depth=4`, `num_heads=4`, `patch_size=2` (`1,269,008` parameters).
- **Blocks**: Shared `Conv2d(4, hidden_dim, kernel_size=2, stride=2)` patchification across context + target frames (`64` patches/frame), learnable spatial + frame positional embeddings, and `_AdaLNDiTBlock` transformer layers modulated by `timestep_mlp + action_embed`.

## 3. Action Conditioning & Live Loop (`models/dit/action_loop.py`)

- **Embedding**: `nn.Embedding(8, hidden_dim)` for canonical actions (`NONE/NOOP=0`, `MOVE_FORWARD=1`, `MOVE_BACKWARD=2`, `TURN_LEFT=3`, `TURN_RIGHT=4`, `PICK_OBJECT=5`, `STOP=6`, `RESET=7`), injected into every AdaLN block and added to target-frame tokens. Invalid indices (`< 0` or `>= 8`) and non-integer dtypes are rejected.
- **Live loop wiring**: DataChannel `_action_ack` → `ActionQueue` (`backend/app/actions.py`) → `CameraPose` → `SceneGeometry.render` (`512x512`) → `pixel_hole_mask` / `latent_hole_mask` (`16x16`) → `LatentContextBuffer` (`[4, 4, 16, 16]` via `SDVAE`) → `refine_latents` → `decode_refined_frame` → composited `512x512` frame (`backend/app/refinement.py` uses the same `load_checkpoint` / `refine_latents` / `decode_refined_frame` hooks inside `SceneVideoTrack`).
- **Action-swap evidence** (reloaded checkpoint on identical `ep_1001.npz` context, `TURN_LEFT=3` vs `TURN_RIGHT=4`):
  - `models.dit.checkpoint`: `out_a_mean=0.043258`, `out_b_mean=0.027346`, `max_abs_diff=0.577003`, `mean_abs_diff=0.182407`, `l2_diff=7.118749`.
  - `models.dit.action_loop`: `max_abs_diff=0.530255`, `l2_diff=7.837444`.

## 4. Training Data (`dataset/raw/hm3d`, `dataset/metadata/hm3d_split.json`)

- **Environment**: `habitat/hm3d-minival`, `128x128` RGB frames at `10` FPS, encoded with frozen `stabilityai/sd-vae-ft-mse` (`latent_scale=0.18215`, `(60, 4, 16, 16)` `float32` per episode).
- **Scene-disjoint split** (`30` episodes, `1,800` frames total; latents remain gitignored under `dataset/processed/latents/`):
  - `train`: `7` scenes (`00800-TEEsavR23oF` through `00806-tQ5s4ShP627`), `21` episodes (`ep_1001`–`ep_1021`), `1,260` frames (`1,176` `N=4` windows).
  - `val` (held-out): `3` scenes (`00807-rsggHU7g7dh`, `00808-y9hTuugGdiq`, `00809-Qpor2mEya8F`), `9` episodes (`ep_1022`–`ep_1030`), `540` frames (`504` `N=4` windows).

## 5. Local Checkpoints & Training Loss (`models/dit/train.py`)

Checkpoints stay local under gitignored `models/checkpoints/` and store `model_state_dict`, `optimizer_state_dict`, `config`, `step`, `losses`, `final_loss`, `seed`, `episodes`, and `data_list`:

| Local Checkpoint (gitignored) | Size | Train Data | Steps | Train Loss (Step 1 → Final) | Wall-Clock (CPU) |
|---|---|---|---:|---|---:|
| `models/checkpoints/dit_hm3d_smoke.pt` | `15,295,221` bytes (`14.59 MB`) | `30` episodes (`ep_1001..ep_1030`, `1,680` windows) | `20` | `1.470257` → `0.949679` | `3.79 s` |
| `models/checkpoints/dit_hm3d_train.pt` | `15,294,645` bytes (`14.59 MB`) | `21` train-split episodes (`ep_1001..ep_1021`, `1,176` windows) | `20` | `1.303707` → `0.936858` | `3.51 s` |

## 6. Refinement Interface (`models/dit/refine.py`)

- `downsample_hole_mask(hole_mask, latent_size=16)`: accepts `[16, 16]` latent boolean masks or pixel masks (`128x128` via `8x` max-pool, `512x512` via `32x` max-pool matching `backend/app/render.py` background `(12, 13, 14)`).
- `refine_latents(model, context, action, hole_mask, *, observed_latent=None, renderer_metadata=None, num_inference_steps=10, seed=42)`: deterministic DDIM masked refinement preserving observed latents verbatim (`Outside-hole max abs diff: 0.00000000`) and tagging outputs with `generated_label`.

## 7. Measured Latency & Held-Out HM3D Evaluation (CPU)

Hardware: `Intel64 Family 6 Model 142 Stepping 10, GenuineIntel` (`cpu`, `CUDA available: False`, `Python 3.14.3`, `torch==2.15.0+cpu`).

### Latency (`models.dit.action_loop` & `models.dit.refine`)

| Stage / Command | Measured Latency (CPU) | Notes |
|---|---:|---|
| Action ack (`_action_ack` + `ActionQueue.submit`) | `0.0543 ms` (`TURN_LEFT`), `0.0299 ms` (`TURN_RIGHT`) | Meets `< 15 ms` action ack target |
| Scene render (`SceneGeometry.render`, `512x512`) | `15.63 ms` (`NONE`), `26.99 ms` (`TURN_LEFT`) | CPU vertex splatting |
| DiT masked refinement (`8` DDIM steps, `16x16` latent) | `110.56 ms` (`TURN_LEFT`), `108.99 ms` (`TURN_RIGHT`), `131.29 ms` (9-sample val mean) | Standalone `models.dit.refine` cold run: `459.64 ms` |
| SD VAE encode (`128x128`) / decode (`128x128`) | `441.72 ms` encode / `1517.81 ms` decode | Bottleneck on CPU |
| Full live-loop turn step (render + encode + refine + decode) | `2111.32 ms` (`TURN_LEFT`), `1948.59 ms` (`TURN_RIGHT`) | Exceeds 100 ms / 10 FPS budget on CPU |

### Held-Out HM3D Evaluation (`models.dit.eval_hm3d`)

Command:

```powershell
python -m models.dit.eval_hm3d --checkpoint models/checkpoints/dit_hm3d_train.pt --split val --batch-size 16 --eval-refine-samples 9 --steps 8 --seed 42
```

- **Evaluated split**: `val` (`9` unseen-scene episodes `ep_1022..ep_1030`, `504` windows).
- **Held-out diffusion MSE loss**: `mean=0.929842`, `std=0.016616` (`6.29 s` total on CPU).
- **Masked hole refinement (`9` val samples, 25% right-side hole, `8` DDIM steps)**:
  - `PSNR vs VAE-decoded target`: `11.1684 dB` | `SSIM vs VAE-decoded target`: `0.221537`
  - `PSNR vs raw HM3D frame`: `11.1411 dB` | `SSIM vs raw HM3D frame`: `0.216070`
  - *(Reflects a 20-step CPU smoke checkpoint; full multi-epoch GPU training is required before expecting realistic hole textures.)*

## 8. Explicit Gaps & Unmeasured Items

- **CUDA / RTX 4060 GPU training and inference latency**: `not measured` locally (this machine has no NVIDIA GPU).
- **Full-convergence multi-epoch DiT training & visual quality**: `not measured` (`dit_hm3d_train.pt` only trained `20` steps on CPU).
- **30-frame open-loop autoregressive rollout / object permanence**: `not measured` (Week 2 uses camera rendering + single-step hole refinement).
- **End-to-end WebRTC browser RTT with live DiT refinement enabled**: `not measured` against a running browser peer in this environment.
