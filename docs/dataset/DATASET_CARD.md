# Dataset card — WorldForge dataset v0.1

- Version: `0.1` (frozen 2026-12-16)
- Owner: Bhargav (Pair 1 — Dataset & VAE)
- Contract: `contracts.md` v1.2, sections 1, 3, 4
- Manifest: `dataset/manifest.json` (schema `1.0`)
- Statistics: `docs/dataset/STATS.md`, generated from the manifest and action logs

Two action-labelled egocentric episodes recorded in AI2-THOR, intended as the
Week 1 smoke and regression set for the VAE latent pipeline and the
context-window world model.

Week 2 adds a separate HM3D minival set in the unchanged contract layout; see
[Week 2 HM3D dataset](#week-2-hm3d-dataset). The Week 1 facts in this card
remain unchanged.

## Source and license

| Item | Value |
|---|---|
| Simulator | AI2-THOR 5.0.0 (Apache-2.0) |
| Training scene | RoboTHOR apartment `FloorPlan_Train1_1` |
| Smoke-test scene | iTHOR `FloorPlan10` (not included in this release) |
| Declared fallback | ViZDoom `deadly_corridor` — **not used**, no ViZDoom frames |
| Frames | 120 PNGs + 2 `actions.json` (2.6 MiB) committed under `dataset/raw/` |
| Redistribution | AI2-THOR renders; committed under decision `week1.md` |

The scenes are the iTHOR/RoboTHOR assets shipped with AI2-THOR. Decision
`week1.md` records why AI2-THOR replaced the ViZDoom fallback; the fallback stays
declared so the schemas remain valid if a host cannot run Unity, but this
release contains only AI2-THOR renders.

## Provenance

| Field | Value |
|---|---|
| Environment id | `AI2-THOR/FloorPlan_Train1_1` |
| Scene | `FloorPlan_Train1_1` |
| Start position | `x=3.0`, `y=0.9009993076324463`, `z=-2.25` |
| Start rotation | `yaw=270.0`, `pitch=0.0`, `roll=0.0` (faces the table) |
| Policy | uniform random over six canonical actions |
| Seed | manifest `seed: 0`; per-episode RNG `seed + episode index` |
| Episode seeds | `ep_0001` = 0, `ep_0002` = 1 |
| FPS | 10 |
| Frame size | 128x128 RGB, `uint8` |
| Movement grid | `gridSize=0.25`, `snapToGrid=True` |
| Turn step | 30 degrees |
| Episode length | 60 frames (60 actions) |

AI2-THOR takes no RNG seed. Determinism comes from the fixed start pose,
`gridSize`, rotation step, and Python's seeded `random.Random`; the same seed
reproduces the same action labels (rendered pixels can still vary across Unity
builds and drivers).

## Size and action distribution

| Metric | Value |
|---|---:|
| Episodes | 2 |
| Total frames | 120 |
| Total duration | 12.00 s (120 / 10 fps) |
| Frames per episode (min / mean / max) | 60 / 60.00 / 60 |
| Sampled steps (all labels except `RESET`) | 118 |

| Index | Action | Count | Share |
|---:|---|---:|---:|
| 0 | `NONE` | 22 | 18.33% |
| 1 | `MOVE_FORWARD` | 15 | 12.50% |
| 2 | `MOVE_BACKWARD` | 18 | 15.00% |
| 3 | `TURN_LEFT` | 25 | 20.83% |
| 4 | `TURN_RIGHT` | 19 | 15.83% |
| 5 | `PICK_OBJECT` | 19 | 15.83% |
| 6 | `STOP` | 0 | 0.00% |
| 7 | `RESET` | 2 | 1.67% |
| | **Total** | **120** | **100.00%** |

Shares are rounded to two decimals. `RESET` labels frame 0 of each episode and
is not a sampled step, so it is included in the label total but not in the 118
sampled steps. `STOP` is a client control and never appears in a recorded
episode.

## Declared action support

AI2-THOR (this release) records all five motion/interaction actions. HM3D
(Week 2) nav episodes record `NONE`, `MOVE_FORWARD`, custom `MOVE_BACKWARD`
(a forward step with a negative distance that must return a real frame),
`TURN_LEFT`, and `TURN_RIGHT`. `PICK_OBJECT` is a custom action for a
Habitat 2.0 Rearrange scene with object instances; plain HM3D nav scenes have
nothing to pick, so AI2-THOR remains the pick source until that scene set
exists. Neither custom action is masked or fabricated. Each dataset declares
`supported_actions` in its config and in this card; the enum and the indices
below never change.

| Index | Action | AI2-THOR (v0.1) | HM3D (Week 2) |
|---:|---|---|---|
| 0 | `NONE` | recorded | recorded |
| 1 | `MOVE_FORWARD` | recorded | recorded |
| 2 | `MOVE_BACKWARD` | recorded | recorded (custom negative-distance step) |
| 3 | `TURN_LEFT` | recorded | recorded |
| 4 | `TURN_RIGHT` | recorded | recorded |
| 5 | `PICK_OBJECT` | recorded | not recorded in nav; AI2-THOR is pick source (custom action for Habitat 2.0 Rearrange) |
| 6 | `STOP` | not recorded | not recorded |
| 7 | `RESET` | frame 0 only | frame 0 only |

Action mapping (`dataset/configs/ai2thor.yaml`):

| Canonical | AI2-THOR action | Parameters |
|---|---|---|
| `NONE` | `Pass` | — |
| `MOVE_FORWARD` | `MoveAhead` | `moveMagnitude: 0.25` |
| `MOVE_BACKWARD` | `MoveBack` | `moveMagnitude: 0.25` |
| `TURN_LEFT` | `RotateLeft` | `degrees: 30` |
| `TURN_RIGHT` | `RotateRight` | `degrees: 30` |
| `PICK_OBJECT` | `PickupObject` | nearest visible pickupable, else nearest object |
| `STOP` | end episode | no engine action |
| `RESET` | `controller.reset()` | — |

## Episode layout and preprocessing

```text
dataset/raw/ep_0001/
  frames/000000.png ... 000059.png
  actions.json
```

- `actions[t]` is the action applied at step `t` and produced `frames[t]` from
  `frames[t-1]`; `actions[0]` is always `RESET` and produced `frames[0]` from
  the fixed start pose. `len(frames) == len(actions)`.
- The controller renders at `width=128`, `height=128`, so frames are never
  resized after capture; there is no crop, colour transform, or augmentation.
- Frames are saved losslessly as 8-bit RGB PNG. Labels are written to
  `actions.json` atomically (one entry per frame).
- VAE latents are a separate artifact under `dataset/processed/latents/`
  (gitignored, contract section 5); they are not part of the frozen dataset.

## Intended use

- Smoke and regression data for the SD-VAE latent baseline and the
  context-window next-latent model (`N=4`) from Week 1.
- Replayable action/frame pairs for the React + WebRTC sandbox.
- Checking that the manifest, action alignment, statistics, sample grid, and
  latent shapes stay consistent across environments.

Not intended as a benchmark, a warehouse-world proxy, or evidence of real-world
robot performance.

## Known limitations

- Unity apartment interiors, not a real warehouse; the visual and physical
  domain gap remains.
- One scene, two episodes, 120 frames, 12 seconds. This is a smoke set, not a
  representative sample of navigation behaviour.
- The policy is uniform random over six actions; it is not human, goal-directed,
  or class-balanced. `TURN_LEFT` is the most frequent label (20.83%).
- `PICK_OBJECT` with nothing in reach is a no-op in the engine; the label is
  still recorded and the frame does not change.
- Moves and turns that collide with furniture are frame-identical no-ops; the
  label is still recorded.
- `STOP` is a client control and is never recorded; `RESET` appears only as
  frame 0 of each episode.
- RoboTHOR visuals are lower-fidelity than iTHOR rooms; there is no depth,
  segmentation, or object metadata in this release.
- Re-recording needs the Unity build (Linux or `dataset/docker/ai2thor.Dockerfile`)
  and can produce different pixels on another Unity build or GPU driver.

## Reproduce from a clean clone

Recording is not needed: the two episodes are committed. Validation,
statistics, and tests run without the Unity build.

```bash
git clone https://github.com/VineshF1/WorldForge.git
cd WorldForge
python -m pip install -r requirements/data.txt

python -m dataset.build_manifest --root dataset/raw --out dataset/manifest.json \
  --env-id AI2-THOR/FloorPlan_Train1_1 --fps 10 --frame-size 128 128
python -m dataset.validate --manifest dataset/manifest.json --root dataset/raw
python -m dataset.validate_actions --manifest dataset/manifest.json \
  --root dataset/raw --report dataset/processed/alignment_report.json
python -m dataset.stats --manifest dataset/manifest.json --root dataset/raw
python -m dataset.sample_grid --manifest dataset/manifest.json --root dataset/raw
python -m pytest dataset/tests training/tests -q
```

Run `build_manifest` first on a fresh clone: it re-derives each episode's
`actions_sha256` for that checkout. The committed manifest was generated from a
Windows checkout with CRLF line endings, so a checkout with LF line endings
would otherwise fail the hash check even though the frames and labels are
identical.

To re-record the same action sequences (Linux or the Docker image):

```bash
python -m dataset.record_episodes --scene FloorPlan_Train1_1 \
  --episodes 2 --steps 60 --fps 10 --out dataset/raw --seed 0
```

Re-running `record_episodes` replaces `dataset/raw/ep_XXXX/`, so a shorter
rerun cannot leave stale frames behind.

## Week 2 HM3D dataset

Week 2 adds HM3D recordings under the unchanged Week 1 contract layout, action
enum, 10 fps, 128x128 frame size, manifest schema, and latent schema. The
Week 1 facts above describe the committed `dataset/manifest.json` dataset; the
HM3D files below are local and gitignored.

### Source, engine, and licence

| Item | Value |
|---|---|
| Engine | Habitat-Sim `0.3.3` + Habitat-Lab `0.3.320260507`, Python 3.9 conda environment |
| Scenes | HM3D minival, 10 scenes; the official HM3D `val` split was not downloaded or recorded |
| Environment id | `habitat/hm3d-minival` |
| Local split | Scene-level train/val inside the 10 recorded minival scenes: 7 train scenes / 21 episodes (`ep_1001`–`ep_1021`), 3 val scenes / 9 episodes (`ep_1022`–`ep_1030`) |
| Metadata | `dataset/metadata/hm3d_split.json` |
| Licence | HM3D is academic, non-commercial; frames and depth maps stay gitignored and are not redistributed |
| Attribution | Habitat-Sim and Habitat-Lab (Meta AI) and HM3D (Matterport) |

Recorded data: 30 episodes (`ep_1001`–`ep_1030`) across the 10 minival scenes,
60 frames each, 1800 frames total (180 seconds at 10 fps). Each episode has a
local manifest entry and validated RGB frames (`dataset.validate` reports
`OK: 30 episode(s), 1800 frame(s)` for the local HM3D manifest).

### Recording layout and manifest

```text
dataset/raw/hm3d/
  manifest.json                      # local HM3D manifest (gitignored)
  ep_1001/
    frames/000000.png ... 000059.png
    actions.json
    depth/000000.npy ... 000059.npy   # only with --save-depth
```

- Episode ids start at `ep_1001` so latent filenames never collide with the
  committed Week 1 `ep_0001`/`ep_0002`; the local path is
  `dataset/raw/hm3d/ep_1XXX/`.
- Frames are 128x128 RGB PNGs at 10 fps. `actions[0]` is always `RESET`;
  `len(frames) == len(actions)` (60 per episode).
- The local manifest is `dataset/raw/hm3d/manifest.json` with
  `source.env_id = habitat/hm3d-minival`. The committed Week 1
  `dataset/manifest.json` remains the AI2-THOR manifest and was not
  overwritten.
- Depth is saved only under `dataset/raw/hm3d/<episode>/depth/<step:06d>.npy`
  when `--save-depth` is used; it is never written under
  `dataset/processed/latents/`. The current local depth export has 600
  `float32` `(128, 128)` maps in metres for `ep_1001` and `ep_1022`–`ep_1030`
  (10 episodes).
- HM3D frames, depth, and the local manifest stay under gitignored
  `dataset/raw/*`; the committed Week 1 manifest and Week 1 frames are
  untouched.

### Supported actions

`dataset/configs/habitat_hm3d.yaml` declares `supported_actions` for HM3D nav
episodes as `NONE`, `MOVE_FORWARD`, `MOVE_BACKWARD`, `TURN_LEFT`, and
`TURN_RIGHT`, with `masked_actions: []`. `RESET` labels frame 0 only and
`STOP` is a client control; neither is a sampled action.

| Canonical | HM3D nav mapping | Parameters |
|---|---|---|
| `NONE` | `no_step` (repeat current observation) | — |
| `MOVE_FORWARD` | `move_forward` | `forward_step_m: 0.25` |
| `MOVE_BACKWARD` | `move_backward` (`move_forward` control with a negative distance) | `backward_step_m: -0.25` |
| `TURN_LEFT` | `turn_left` | `turn_angle_deg: 30` |
| `TURN_RIGHT` | `turn_right` | `turn_angle_deg: 30` |
| `PICK_OBJECT` | not recorded in plain HM3D nav; AI2-THOR is the pick source | — |
| `STOP` | end episode | no engine action |
| `RESET` | `env.reset()` | — |

`MOVE_BACKWARD` is a custom action: it steps forward by a negative distance
and must move the agent and return a real frame; a no-op is a recording
failure and is never written as a fake step. `PICK_OBJECT` is a custom action
for a Habitat 2.0 Rearrange scene with object instances; AI2-THOR keeps the
pick labels until that scene set exists. Neither custom action is masked or
fabricated.

Recorded action counts across the 30 local HM3D episodes (1800 labels,
including 30 `RESET` labels): `NONE` 337, `MOVE_FORWARD` 376, `MOVE_BACKWARD`
331, `TURN_LEFT` 359, `TURN_RIGHT` 367, `PICK_OBJECT` 0, `STOP` 0, `RESET`
30.

### Platform, GPU, and fallback

- `habitat-sim` has no Windows wheel; recordings ran in WSL2 Ubuntu 22.04
  with a Python 3.9 conda environment (`habitat-sim 0.3.3`,
  `habitat-lab 0.3.320260507`, `numpy 1.26.4`, `pillow 11.3.0`,
  `pyyaml 6.0.2`).
- On the RTX 4060 Laptop GPU (8 GB), NVIDIA EGL failed in WSL; Mesa D3D12
  rendered successfully with `--wsl-d3d12` (`GALLIUM_DRIVER=d3d12`,
  `MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA`, `LIBGL_ALWAYS_SOFTWARE=false`,
  `gpu_device_id=-1`). The recorded HM3D set used this D3D12 path.
- The recorder defaults to `--gpu-device-id 0`; `--gpu-device-id -1` forces
  CPU/llvmpipe when `--wsl-d3d12` is not used. CPU recording was not used for
  the recorded set.
- AI2-THOR 5.0.0 remains the declared fallback and the `PICK_OBJECT` label
  source until a Habitat 2.0 Rearrange scene set exists.

### Known limitations (HM3D Week 2)

- Plain HM3D nav scenes have no pickable object instances and no object
  physics; `PICK_OBJECT` is therefore not recorded in the HM3D nav episodes
  (`0` labels), and AI2-THOR remains the pick source.
- No physics, object-state persistence, or robot-simulator validity is claimed
  for the HM3D data or for the photo-to-world reconstruction branch.
- The official HM3D `val` split was not downloaded; the `val` split in
  `dataset/metadata/hm3d_split.json` is a held-out scene subset of the 10
  recorded minival scenes.
- The local minival copy lacks semantic descriptor files (`.scn` /
  `info_semantic.json`), which produces warnings; RGB and depth render
  normally.
- HM3D frames, depth maps, and the local manifest stay gitignored and are not
  redistributed.
