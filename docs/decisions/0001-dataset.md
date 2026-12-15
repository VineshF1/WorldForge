# 0001 — Dataset choice: AI2-THOR RoboTHOR (default) / ViZDoom (fallback)

- Status: Accepted — AI2-THOR active via Docker (Linux)
- Date: 2026-12-11
- Owner: Bhargav (Pair 1 — Dataset & VAE)
- Branch: `Bhargav`

## Decision

- **Active default:** AI2-THOR RoboTHOR apartments, training scene
  `FloorPlan_Train1_1`, smoke-test scene iTHOR `FloorPlan10`.
- **Fallback:** ViZDoom scenario `deadly_corridor`, retained but not active.
  Docker supplies the Linux runtime that native Windows lacks; see
  "Fallback and activation" below.

## Why AI2-THOR

- Real 3D geometry rendered through a first-person camera, so frames are true
  egocentric views rather than a 2D proxy.
- The engine actions `MoveAhead`, `MoveBack`, `RotateLeft`, `RotateRight`, and
  `PickupObject` map 1:1 onto the canonical action enum.
- Install is pip-only (`ai2thor`); no separate game engine install is required.
- Actions are exact and synchronous, so labelled hours come from the simulator
  instead of an annotated download.
- RoboTHOR is an embodied-navigation benchmark with apartments that each have a
  physical-world counterpart, which matches the project's navigation goal.

## Smoke-test scene

`FloorPlan10` is a small iTHOR room. It loads quickly, so a broken Unity build
is caught before paying the load cost of an apartment scene. Only after the
smoke scene produces a frame do we load `FloorPlan_Train1_1`.

## Fallback and activation

The fallback is the ViZDoom scenario `deadly_corridor`. It keeps the manifest
and latent schemas unchanged.

Day 1 update: Docker Desktop is installed with a Linux engine, so the AI2-THOR
default is executable in a container. The fallback below is retained for hosts
where Docker, a GPU, or the Unity build is unavailable, but it is not active.

On native Windows the smoke test failed before Unity could launch:

```text
ValueError: Invalid commit_id: f0825767cd50d69f666c7f282e54abfe58f1e917
- no build exists for arch=Windows platforms=
```

AI2-THOR 5.0.0 only auto-downloads Linux and macOS builds
(`AUTO_BUILD_PLATFORMS = [OSXIntel64, Linux64, CloudRendering]`). A retry
produced the same error. Native Windows therefore cannot run the engine.

Before Docker was available, ViZDoom was tried as the declared fallback, but
the Windows host enforces Microsoft Smart App Control
(`VerifiedAndReputablePolicyState = 1`), which blocks the unsigned native
extension:

```text
ImportError: DLL load failed while importing vizdoom:
An Application Control policy has blocked this file.
```

Windows Code Integrity event 3077 records the block for
`vizdoom.cp311-win_amd64.pyd` under policy
`{0283ac0f-fff1-49ae-ada1-8a933130cad6}`. The same policy blocks
`vizdoom.exe`. This history is kept so the fallback decision is auditable.

Resolution: run the same checkout in a Linux Docker container, where the
AI2-THOR Unity build and Xvfb are available. See "Install" below. No frames are
fabricated.

## Limitations

AI2-THOR (active default):

- Unity apartments, not a real warehouse, so domain gap remains.
- `PickupObject` is a no-op when nothing is in reach.
- Collisions make some moves frame-identical; the label is still recorded.
- RoboTHOR visuals are lower-fidelity than iTHOR rooms.
- `STOP` is a client control; it is not recorded in episodes.

ViZDoom `deadly_corridor` (inactive fallback):

- 2.5D raycast graphics, not full 3D geometry, so it is a weaker proxy for the
  target world.
- A monster-filled corridor, not an apartment or warehouse.
- `PICK_OBJECT` maps to `USE`; the scenario has no pickable objects, so it is a
  no-op. `USE` is added to the action set so the label stays aligned.
- The engine has no native 128×128 resolution; frames are rendered at 320×240
  and resized once to 128×128 for the dataset contract.
- `STOP` ends the episode and is not recorded; `RESET` calls `new_episode()`.

## Install

Python 3.11 or 3.12 on Linux/macOS, or Docker on Windows.

Native Linux/macOS:

```bash
python -m pip install -r requirements/data.txt
xvfb-run -a python scripts/check_ai2thor.py   # headless Linux
```

Windows via Docker (Linux container, Xvfb):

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
`xvfb-run` can hang while waiting for Xvfb's readiness signal, even though the
server is up. The manual `DISPLAY=:99` form above was the verified Day 1 path.

`requirements/data.txt` contains `ai2thor`, `pillow`, `numpy`, and `pyyaml`.
Install `vizdoom` only if the fallback is activated. AI2-THOR's first
`Controller(...)` launch downloads the Unity build once (several hundred MB)
into `~/.ai2thor`; the named Docker volume keeps it for later offline runs.

## Day 1 verification

`scripts/check_ai2thor.py` passed in the Docker image above on 2026-12-11:

```text
Smoke frame shape: (128, 128, 3) dtype=uint8
Saved smoke frame: dataset/raw/_smoke/smoke_FloorPlan10.png
Training scene name: FloorPlan_Train1_1
RoboTHOR scenes available: 75
Saved training frame: dataset/raw/_smoke/train_FloorPlan_Train1_1.png
NONE -> Pass: success=True
MOVE_FORWARD -> MoveAhead: success=True
TURN_LEFT -> RotateLeft: success=True
TURN_RIGHT -> RotateRight: success=True
PICK_OBJECT -> PickupObject object=Apple: success=True
```

RoboTHOR scenes warn that the default agent is not the standard LoCoBot
(`agentMode='locobot'`); the frozen config keeps the default agent, and the
warning is non-fatal.

## Action mapping

AI2-THOR controller settings: `width=128`, `height=128`, `gridSize=0.25`,
`snapToGrid=True`.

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

ViZDoom `deadly_corridor` fallback:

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

The AI2-THOR map is stored in `dataset/configs/ai2thor.yaml`; the ViZDoom map
is stored in `dataset/configs/vizdoom.yaml`.

## Future weeks

More scenes, appearance randomisation, and optional depth are reserved for
Weeks 2–4 and are out of scope for Week 1. The planned upgrade to photoreal
Habitat + HM3D data is tracked in
[`0002-dataset-upgrade.md`](0002-dataset-upgrade.md).

## Week 1 evidence in the repository

2026-12-15: the two Week 1 episodes (`dataset/raw/ep_0001`, `ep_0002`, 60 frames each, 2.9 MB)
are committed. They are AI2-THOR renders, so redistributing them is allowed, and keeping them
makes `dataset.validate`, `models.vae.encode_dataset`, and `python -m scripts.check_week1 --data`
reproducible on any clone. `.gitignore` still ignores `dataset/raw/*`; only these two directories
are unignored. Later recordings and every HM3D frame stay out of git.
