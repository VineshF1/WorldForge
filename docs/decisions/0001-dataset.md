# 0001 — Dataset choice: AI2-THOR RoboTHOR (default) / ViZDoom (fallback)

- Status: Fallback active on the Day 1 Windows host
- Date: 2026-12-11
- Owner: Bhargav (Pair 1 — Dataset & VAE)
- Branch: `Bhargav`

## Decision

- **Preferred default:** AI2-THOR RoboTHOR apartments, training scene
  `FloorPlan_Train1_1`, smoke-test scene iTHOR `FloorPlan10`.
- **Week 1 fallback:** ViZDoom scenario `deadly_corridor`, active because the
  AI2-THOR Unity build has no Windows release and this host has no WSL or
  Docker. ViZDoom is itself blocked on this host by Smart App Control; see
  "Environment blocker" below. No frames are fabricated.

## Why AI2-THOR (preferred default)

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

On Day 1 the smoke test failed before Unity could launch:

```text
ValueError: Invalid commit_id: f0825767cd50d69f666c7f282e54abfe58f1e917
- no build exists for arch=Windows platforms=
```

AI2-THOR 5.0.0 only auto-downloads Linux and macOS builds
(`AUTO_BUILD_PLATFORMS = [OSXIntel64, Linux64, CloudRendering]`). A retry
produced the same error. WSL and Docker are not installed on this host.

ViZDoom was then installed as the declared fallback, but this host enforces
Microsoft Smart App Control (`VerifiedAndReputablePolicyState = 1`), which
blocks the unsigned native extension:

```text
ImportError: DLL load failed while importing vizdoom:
An Application Control policy has blocked this file.
```

Windows Code Integrity event 3077 records the block for
`vizdoom.cp311-win_amd64.pyd` under policy
`{0283ac0f-fff1-49ae-ada1-8a933130cad6}`. The same policy blocks
`vizdoom.exe`. The check script reports this error and exits non-zero; it does
not write fake frames.

Smallest remediation, for the user to choose:

1. Disable Smart App Control (Windows Settings → Privacy & security → Windows
   security → App & browser control → Smart App Control), then rerun; or
2. Run the check on Linux/macOS, WSL2, or Docker, where the AI2-THOR default
   also works.

## Limitations

AI2-THOR (preferred default):

- Unity apartments, not a real warehouse, so domain gap remains.
- `PickupObject` is a no-op when nothing is in reach.
- Collisions make some moves frame-identical; the label is still recorded.
- RoboTHOR visuals are lower-fidelity than iTHOR rooms.
- `STOP` is a client control; it is not recorded in episodes.

ViZDoom `deadly_corridor` (active fallback):

- 2.5D raycast graphics, not full 3D geometry, so it is a weaker proxy for the
  target world.
- A monster-filled corridor, not an apartment or warehouse.
- `PICK_OBJECT` maps to `USE`; the scenario has no pickable objects, so it is a
  no-op. `USE` is added to the action set so the label stays aligned.
- The engine has no native 128×128 resolution; frames are rendered at 320×240
  and resized once to 128×128 for the dataset contract.
- `STOP` ends the episode and is not recorded; `RESET` calls `new_episode()`.

## Install

Python 3.11 or 3.12.

```bash
python -m pip install -r requirements/data.txt
```

`requirements/data.txt` contains `ai2thor`, `pillow`, `numpy`, `pyyaml`, and
`vizdoom`. AI2-THOR's first `Controller(...)` launch downloads the Unity build
once (several hundred MB) into `~/.ai2thor`; later runs work offline.

## Action mapping

AI2-THOR controller settings: `width=128`, `height=128`, `gridSize=0.25`,
`snapToGrid=True`.

| Canonical | AI2-THOR action | Parameters |
|---|---|---|
| `NOOP` | `Pass` | — |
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
| `NOOP` | none |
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
Weeks 2–4 and are out of scope for Week 1.
