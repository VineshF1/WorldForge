# HM3D dataset statistics (Week 2)

Evidence compiled on 2026-12-22 from the local gitignored HM3D recordings and
the committed split metadata (`dataset/metadata/hm3d_split.json`). This file
contains counted numbers only; HM3D frames, depth maps, and latents stay out of
git and are not redistributed.

## Source commands

The recordings are indexed by the local, gitignored
`dataset/raw/hm3d/manifest.json`:

```bash
python -m dataset.stats --manifest dataset/raw/hm3d/manifest.json \
  --root dataset/raw/hm3d --stats-out dataset/raw/hm3d/stats.json \
  --docs-out dataset/raw/hm3d/STATS.md
# OK: 30 episode(s), 1800 frame(s), 180.00 s
```

The explicit `--stats-out`/`--docs-out` paths keep the committed Week 1
`dataset/processed/stats.json` and `docs/dataset/STATS.md` untouched.

```bash
python -m dataset.validate --manifest dataset/manifest.json --root dataset/raw
# OK: 2 episode(s), 120 frame(s), manifest dataset\manifest.json, root dataset\raw

python -m dataset.validate --manifest dataset/raw/hm3d/manifest.json --root dataset/raw/hm3d
# OK: 30 episode(s), 1800 frame(s), manifest dataset\raw\hm3d\manifest.json, root dataset\raw\hm3d
```

Split counts, frame dimensions, action counts, and depth checks below were
also recomputed read-only from `dataset/raw/hm3d/manifest.json`, each
episode's `actions.json`, `dataset/metadata/hm3d_split.json`, the PNG frame
headers, and the 600 local depth `.npy` arrays.

## Source

| Field | Value |
|---|---|
| Environment id | `habitat/hm3d-minival` |
| Simulator | Habitat-Sim `0.3.3` + Habitat-Lab `0.3.320260507` |
| Policy | `random` |
| Seed | `0` |
| FPS | `10` |
| Frame size | `128x128` |
| Manifest | local `dataset/raw/hm3d/manifest.json` (schema `1.0`, gitignored) |
| Split metadata | committed `dataset/metadata/hm3d_split.json`, generated `2026-12-19` |
| Week 1 manifest | committed `dataset/manifest.json` remains `AI2-THOR/FloorPlan_Train1_1` with `ep_0001`/`ep_0002` |

## Scenes and splits

| Split | Scenes | Episodes | Episode ids | Frames | Duration at 10 fps |
|---|---:|---:|---|---:|---:|
| train | 7 | 21 | `ep_1001`–`ep_1021` | 1260 | 126.00 s |
| val | 3 | 9 | `ep_1022`–`ep_1030` | 540 | 54.00 s |
| **Total** | **10** | **30** | `ep_1001`–`ep_1030` | **1800** | **180.00 s** |

Every recorded scene has 3 episodes. The split is scene-level and disjoint:
7 train scenes and 3 val scenes, all from the recorded HM3D minival scenes.

| Scene | Split | Episodes |
|---|---|---|
| `00800-TEEsavR23oF` | train | `ep_1001`–`ep_1003` |
| `00801-HaxA7YrQdEC` | train | `ep_1004`–`ep_1006` |
| `00802-wcojb4TFT35` | train | `ep_1007`–`ep_1009` |
| `00803-k1cupFYWXJ6` | train | `ep_1010`–`ep_1012` |
| `00804-BHXhpBwSMLh` | train | `ep_1013`–`ep_1015` |
| `00805-SUHsP6z2gcJ` | train | `ep_1016`–`ep_1018` |
| `00806-tQ5s4ShP627` | train | `ep_1019`–`ep_1021` |
| `00807-rsggHU7g7dh` | val | `ep_1022`–`ep_1024` |
| `00808-y9hTuugGdiq` | val | `ep_1025`–`ep_1027` |
| `00809-Qpor2mEya8F` | val | `ep_1028`–`ep_1030` |

The official HM3D `val` split was not downloaded or recorded; the `val` split
above is a held-out scene subset of the 10 recorded minival scenes.

## Frames and action distribution

- **Episodes:** 30; **total frames:** 1800; **total actions:** 1800.
- **Frames per episode:** min 60, mean 60.00, max 60.
- **Frame files:** 1800 RGB PNGs, all `128x128` (PIL mode `RGB`), at 10 fps.
- `actions[0]` is `RESET` for frame 0 of every episode;
  `len(frames) == len(actions) == 60` per episode.

| Index | Action | Count | Share of 1800 labels |
|---:|---|---:|---:|
| 0 | `NONE` | 337 | 18.72% |
| 1 | `MOVE_FORWARD` | 376 | 20.89% |
| 2 | `MOVE_BACKWARD` | 331 | 18.39% |
| 3 | `TURN_LEFT` | 359 | 19.94% |
| 4 | `TURN_RIGHT` | 367 | 20.39% |
| 5 | `PICK_OBJECT` | 0 | 0.00% |
| 6 | `STOP` | 0 | 0.00% |
| 7 | `RESET` | 30 | 1.67% |
| | **Total** | **1800** | **100.00%** |

Shares are rounded to two decimals. `RESET` labels frame 0 only (30 labels,
one per episode) and is not a sampled action, leaving 1770 sampled action
labels. `STOP` is a client control and is never recorded.

`supported_actions` for HM3D nav episodes, from
`dataset/configs/habitat_hm3d.yaml`, is `NONE`, `MOVE_FORWARD`,
`MOVE_BACKWARD`, `TURN_LEFT`, and `TURN_RIGHT`, with `masked_actions: []`.
Action parameters are `forward_step_m: 0.25`, `backward_step_m: -0.25`, and
`turn_angle_deg: 30`.

- `MOVE_BACKWARD` is a custom action: a forward step with a negative distance
  that must move the agent and return a real frame. Its 331 recorded labels
  all come from real backward frames; a no-op is a recording failure and is
  never written as a fake step.
- `PICK_OBJECT` count is 0 in HM3D nav episodes. Plain HM3D navigation scenes
  have no pickable object instances or object physics; the custom pick action
  is reserved for a Habitat 2.0 Rearrange scene set. AI2-THOR remains the
  `PICK_OBJECT` label source (and declared fallback) until that scene set
  exists. Neither custom action is masked or fabricated.

## Depth export

| Metric | Measured value |
|---|---|
| Path | `dataset/raw/hm3d/<episode>/depth/<step:06d>.npy` (local, gitignored) |
| Format | one `.npy` array per frame; `float32`, shape `(128, 128)`, depth in metres |
| Files | 600 `.npy` maps across 10 episodes, 60 maps per episode |
| Episodes with depth | `ep_1001` and `ep_1022`–`ep_1030` (the smoke train episode plus all 9 val episodes) |
| Coverage | 1 of 21 train episodes and 9 of 9 val episodes; the other 20 train episodes are RGB-only |
| Validity | 600 of 600 finite, all with positive maximum, 0 bad files |
| Observed range | min `0.0` m, max `16.88205337524414` m across all files |
| Sample | `ep_1001/depth/000000.npy`: min `0.0` m, max `4.909543991088867` m |
| Latent isolation | local `dataset/processed/latents/` has 30 `.npz` files and 0 `.npy` files; depth is never written there |

Depth was exported only with the recorder's explicit `--save-depth` flag.
Depth maps and frames stay gitignored under `dataset/raw/*`; they are never
committed or redistributed.

## Install gate and CPU/GPU reality

These are the measured facts from the RTX 4060 gate report on 19 December
2026 (not re-run while compiling this evidence file):

- `habitat-sim` has no Windows wheel. Recordings ran in WSL2 Ubuntu 22.04
  with a Python 3.9 conda environment: `habitat-sim 0.3.3`,
  `habitat-lab 0.3.320260507`, `numpy 1.26.4`, `pillow 11.3.0`,
  `pyyaml 6.0.2`.
- PyTorch `2.4.1+cu121`: `torch.cuda.is_available() = True` on
  `NVIDIA GeForce RTX 4060 Laptop GPU`, 8188 MiB.
- NVIDIA EGL failed in WSL. Mesa D3D12 rendered successfully:
  `Renderer: D3D12 (NVIDIA GeForce RTX 4060 Laptop GPU)`, using
  `--wsl-d3d12` (`GALLIUM_DRIVER=d3d12`,
  `MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA`, `LIBGL_ALWAYS_SOFTWARE=false`,
  `gpu_device_id=-1`). The recorded HM3D set used this D3D12 path.
- The recorder defaults to `--gpu-device-id 0`; passing
  `--gpu-device-id -1` without `--wsl-d3d12` forces CPU/llvmpipe. CPU
  recording was not used for the recorded set; CPU recording throughput was
  not measured.
- The local minival copy lacks semantic descriptor files (`.scn` /
  `info_semantic.json`), which produces warnings; RGB and depth rendering
  worked and all 30 episodes were recorded.
- Downstream gate facts on the same host: SD VAE encoding on CUDA took about
  7.1 s warm for 60 frames (cold download about 97 s); DiT tests passed
  (`26 passed`); DiT training timing was `0.0402 s/step` at batch size 8 with
  about 464.5 MB peak allocated memory.
- Not measured: GPU depth/normals model benchmark, official HM3D `val` split
  download, and CPU recording speed.

## Licence and repository isolation

- **Licence:** HM3D is provided for academic, non-commercial use only. HM3D
  frames and depth maps stay local, gitignored, and are not redistributed in
  this repository.
- **Attribution:** Habitat-Sim and Habitat-Lab (Meta AI) and HM3D
  (Matterport).
- **Isolation:** `git ls-files dataset/raw/hm3d` and
  `git ls-files dataset/processed/latents` are empty; no HM3D frame, depth
  map, local manifest, latent, or user photo is committed. No frames or
  images are embedded in this evidence file.
- **Week 1 preserved:** the committed `dataset/manifest.json` still validates
  as `OK: 2 episode(s), 120 frame(s)` with `AI2-THOR/FloorPlan_Train1_1` and
  `ep_0001`/`ep_0002` only.

## Known limitations

- Plain HM3D navigation scenes have no pickable object instances and no
  object physics; no `PICK_OBJECT` frames were recorded in HM3D nav scenes
  (`0` labels), and AI2-THOR remains the pick source.
- No physics, object-state persistence, or robot-simulator validity is
  claimed for the HM3D data or for the photo-to-world reconstruction branch.
- The dataset is a 30-episode, 1800-frame, 180-second sample across 10
  minival scenes, not a full HM3D release or official HM3D `val` benchmark.
- The local minival copy lacks semantic descriptor files, so semantic
  annotations are not available from these recordings.
