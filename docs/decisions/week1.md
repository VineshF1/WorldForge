# Week 1 decisions

- Status: Accepted — Week 1 shipped on these values
- Date: 2026-12-11, amended 2026-12-15 and 2026-12-16
- Owners: Bhargav (dataset), Pavan (VAE), Vinesh (backend), Omkarnadh (frontend)

One record for everything Week 1 actually implemented. Week 2 and later are not
decided here; the data-source plan for Week 2 lives in the team plan
(`SIMULATOR_PLAN_WEEKS_2_4.md`, internal) and is not part of this file.

## 1. Environment and dataset

- **Active environment:** AI2-THOR RoboTHOR apartments, training scene
  `FloorPlan_Train1_1`, smoke scene iTHOR `FloorPlan10`.
- **Fallback:** ViZDoom `deadly_corridor`, retained but inactive.
- **Recorded:** 2 episodes (`ep_0001`, `ep_0002`), 60 frames each, 128×128 RGB,
  10 fps, one action per frame, frame 0 is `RESET`.
- **Why AI2-THOR:** real 3D geometry through a first-person camera; engine
  actions map 1:1 onto the canonical enum; pip-only install; synchronous actions
  so labels come from the simulator, not an annotated download; RoboTHOR is an
  embodied-navigation benchmark with a physical-world counterpart.

## 2. Native Windows failed, so the recorder runs in Docker

This history is kept so the fallback decision is auditable.

AI2-THOR 5.0.0 only auto-downloads Linux and macOS builds
(`AUTO_BUILD_PLATFORMS = [OSXIntel64, Linux64, CloudRendering]`):

```text
ValueError: Invalid commit_id: f0825767cd50d69f666c7f282e54abfe58f1e917
- no build exists for arch=Windows platforms=
```

ViZDoom, the declared fallback, is blocked by Microsoft Smart App Control
(`VerifiedAndReputablePolicyState = 1`), which rejects the unsigned extension:

```text
ImportError: DLL load failed while importing vizdoom:
An Application Control policy has blocked this file.
```

Resolution: the same checkout runs in a Linux Docker container with Xvfb, where
the Unity build is available. No frames are fabricated.

## 3. Install and Day 1 verification

```bash
docker build -t worldforge/ai2thor -f dataset/docker/ai2thor.Dockerfile dataset/docker
docker run --rm --shm-size=1g \
  -v "$PWD:/app" -w /app \
  -v worldforge-ai2thor-build:/root/.ai2thor \
  worldforge/ai2thor \
  sh -c 'Xvfb :99 -screen 0 1280x1024x24 -nolisten tcp >/tmp/xvfb.log 2>&1 &
         sleep 2; export DISPLAY=:99; python scripts/check_ai2thor.py'
```

Start Xvfb directly rather than through `xvfb-run`: in this slim image
`xvfb-run` can hang waiting for Xvfb's readiness signal. The manual `DISPLAY=:99`
form is the verified path. `requirements/data.txt` holds `ai2thor`, `pillow`,
`numpy`, `pyyaml`; `vizdoom` is installed only if the fallback is activated.

Verified 2026-12-11:

```text
Smoke frame shape: (128, 128, 3) dtype=uint8
Training scene name: FloorPlan_Train1_1
RoboTHOR scenes available: 75
NONE -> Pass: success=True
MOVE_FORWARD -> MoveAhead: success=True
TURN_LEFT -> RotateLeft: success=True
TURN_RIGHT -> RotateRight: success=True
PICK_OBJECT -> PickupObject object=Apple: success=True
```

RoboTHOR warns that the default agent is not the standard LoCoBot
(`agentMode='locobot'`); the frozen config keeps the default agent and the
warning is non-fatal.

## 4. Action mapping

Controller settings: `width=128`, `height=128`, `gridSize=0.25`,
`snapToGrid=True`, `rotateStepDegrees=30`.

| Canonical | AI2-THOR action | Parameters |
|---|---|---|
| `NONE` | `Pass` | — |
| `MOVE_FORWARD` | `MoveAhead` | `moveMagnitude: 0.25` |
| `MOVE_BACKWARD` | `MoveBack` | `moveMagnitude: 0.25` |
| `TURN_LEFT` | `RotateLeft` | `degrees: 30` |
| `TURN_RIGHT` | `RotateRight` | `degrees: 30` |
| `PICK_OBJECT` | `PickupObject` | nearest visible object |
| `STOP` | end episode | no engine action |
| `RESET` | `controller.reset()` | — |

Inactive ViZDoom fallback:

| Canonical | ViZDoom buttons |
|---|---|
| `NONE` | none |
| `MOVE_FORWARD` | `MOVE_FORWARD` |
| `MOVE_BACKWARD` | `MOVE_BACKWARD` |
| `TURN_LEFT` | `TURN_LEFT` |
| `TURN_RIGHT` | `TURN_RIGHT` |
| `PICK_OBJECT` | `USE` |
| `STOP` | end episode |
| `RESET` | `game.new_episode()` |

Maps live in `dataset/configs/ai2thor.yaml` and `dataset/configs/vizdoom.yaml`.

## 5. Naming: `NONE` is index 0

2026-12-15: the idle action is `NONE`, and it is index 0 of the action space.
The earlier `NOOP` alias was removed from `models/vae/encode_dataset.py` and its
test rather than kept as a legacy name; `git grep -i noop` returns nothing.

## 6. Frame, manifest, and latent contract

| Item | Value |
|---|---|
| Frame size | 128×128 RGB |
| Frame rate | 10 fps |
| Episode layout | `frames/000000.png`…, `actions.json`, one action per frame |
| Manifest | `dataset/manifest.json`, per-episode frame count and `actions_sha256` |
| Validator | `python -m dataset.validate --manifest … --root …` |
| VAE | `stabilityai/sd-vae-ft-mse`, frozen |
| Latent shape | `(frames, 4, 16, 16)` float32, spatial factor 8, temporal factor 1 |
| Latent scale | `0.18215` |
| `.npz` keys | `latents`, `actions`, `frame_indices`, `latent_scale`, `vae_model`, `source_episode` |

The WebRTC stream is 640×480 while dataset frames are 128×128. The two are not
reconciled in one field; the dataset contract governs training data only.

## 7. Committed episodes exception

2026-12-15: `dataset/raw/ep_0001` and `ep_0002` (60 frames each, 2.9 MB) are
committed. They are AI2-THOR renders, so redistribution is allowed, and keeping
them makes `dataset.validate`, `models.vae.encode_dataset`, and
`python -m scripts.check_week1 --data` reproducible on any clone. `.gitignore`
still ignores `dataset/raw/*` and unignores only those two directories. Later
recordings and every HM3D frame stay out of git.

## 8. Limitations recorded in Week 1

- Unity apartments are not a real warehouse; the domain gap remains.
- `PickupObject` is a no-op when nothing is in reach.
- Collisions make some moves frame-identical; the label is still recorded.
- RoboTHOR visuals are lower-fidelity than iTHOR rooms.
- `STOP` is a client control and is not recorded in episodes.
- The ViZDoom fallback is 2.5D raycast graphics with no pickable objects; it
  renders 320×240 and resizes once to 128×128.
- Encoding runs on CPU: 207 s per 60-frame episode.

## 9. Week 2

Week 2 replaces the data source with Habitat + HM3D and keeps this enum, frame
size, manifest schema, and latent schema. The install gate, action map, and
custom-action decisions are tracked in the team simulator plan; they are not
decided by this file.
