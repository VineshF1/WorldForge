# Dataset card — WorldForge dataset v0.1

- Version: `0.1` (frozen 2026-12-16)
- Owner: Bhargav (Pair 1 — Dataset & VAE)
- Contract: `contracts.md` v1.2, sections 1, 3, 4
- Manifest: `dataset/manifest.json` (schema `1.0`)
- Statistics: `docs/dataset/STATS.md`, generated from the manifest and action logs

Two action-labelled egocentric episodes recorded in AI2-THOR, intended as the
Week 1 smoke and regression set for the VAE latent pipeline and the
context-window world model.

## Source and license

| Item | Value |
|---|---|
| Simulator | AI2-THOR 5.0.0 (Apache-2.0) |
| Training scene | RoboTHOR apartment `FloorPlan_Train1_1` |
| Smoke-test scene | iTHOR `FloorPlan10` (not included in this release) |
| Declared fallback | ViZDoom `deadly_corridor` — **not used**, no ViZDoom frames |
| Frames | 120 PNGs + 2 `actions.json` (2.6 MiB) committed under `dataset/raw/` |
| Redistribution | AI2-THOR renders; committed under decision `0001-dataset.md` |

The scenes are the iTHOR/RoboTHOR assets shipped with AI2-THOR. Decision
`0001` records why AI2-THOR replaced the ViZDoom fallback; the fallback stays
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
(Week 2) records `MOVE_FORWARD`, `TURN_LEFT`, `TURN_RIGHT`, and `NONE`, and
masks `MOVE_BACKWARD` and `PICK_OBJECT`. Each dataset must declare its mask;
the enum and the indices below never change.

| Index | Action | AI2-THOR (v0.1) | HM3D (Week 2) |
|---:|---|---|---|
| 0 | `NONE` | recorded | recorded |
| 1 | `MOVE_FORWARD` | recorded | recorded |
| 2 | `MOVE_BACKWARD` | recorded | masked |
| 3 | `TURN_LEFT` | recorded | recorded |
| 4 | `TURN_RIGHT` | recorded | recorded |
| 5 | `PICK_OBJECT` | recorded | masked |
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
