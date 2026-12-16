# 0002 — Dataset upgrade: Habitat + HM3D (proposed)

- Status: Proposed — planned for Week 2, not yet executed
- Date: 2026-12-11
- Owner: Bhargav (Pair 1 — Dataset & VAE)
- Branch: `Bhargav`
- Extends: `0001-dataset.md` (AI2-THOR remains the Week 1 baseline)

## Decision

Add **Habitat-Sim + HM3D** as the photoreal data source for Week 2 while keeping
the validated AI2-THOR pipeline as the Week 1 baseline and fallback.

- Start with the HM3D **minival** split (~464 MB, habitat format).
- Move to the HM3D **val** split (~4 GB) only after the minival smoke test
  passes and the disk expansion is complete.
- Use HM3D frames to make the VAE more photoreal, and HM3D navigation episodes
  for action-labelled data where the action is genuinely supported.
- Do not rewrite decision `0001`; it records why AI2-THOR was chosen for Week 1.

## Why

- AI2-THOR's Unity renderer dates from ~2017 and looks stylised.
- HM3D is built from real Matterport indoor scans (2021) and provides RGB,
  depth, and semantic annotations through Habitat.
- It stays in the same indoor-navigation domain, so the canonical action enum,
  128×128 frame contract, and episode schema can be reused.
- HM3D minival fits the current hardware; the full video datasets
  (DL3DV, ScanNet++, Ego4D, full RealEstate10K) do not.

## Hardware and data constraints

Checked on the Day 1 host:

| Constraint | Value |
|---|---|
| GPU | NVIDIA RTX 4060 Laptop, 8 GB VRAM |
| Free disk | ~18.7 GB at the time of writing; expansion planned |
| Docker GPU | not currently exposed (`--gpus all` shows no `/dev/nvidia*`) |
| Training | can run natively on Windows CUDA if Docker GPU stays unavailable |

The minival download is small; the risk is the Habitat install and headless
rendering, not the scene data. GPU passthrough should be fixed before recording
at scale; a minival smoke test can run on CPU if necessary.

## Action-mapping reality

Habitat's navigation task exposes `STOP`, `MOVE_FORWARD`, `TURN_LEFT`, and
`TURN_RIGHT` by default. It does **not** expose `MoveBack` or `PickupObject`.
The canonical enum stays unchanged, but each dataset must declare which actions
it actually supports.

| Canonical | Habitat / HM3D | Plan |
|---|---|---|
| `NONE` | no native no-op | Record the current frame without stepping; document it |
| `MOVE_FORWARD` | `MOVE_FORWARD` | Native; 0.25 m step |
| `MOVE_BACKWARD` | not in the nav action space | Custom `MOVE_BACKWARD` action (negative forward step) registered in the Habitat action config; never masked |
| `TURN_LEFT` | `TURN_LEFT` | Native; 30° |
| `TURN_RIGHT` | `TURN_RIGHT` | Native; 30° |
| `PICK_OBJECT` | not in HM3D navigation | Custom `PICK_OBJECT` action on a Habitat 2.0 Rearrange scene with object instances; AI2-THOR stays the pick source until that scene set exists |
| `STOP` | `STOP` | Native; ends the episode and is not recorded |
| `RESET` | `env.reset()` | Native |

**Integrity rule:** never silently map an unsupported action to a different
action. Either add a real custom action or record a `supported_actions` mask and
exclude the unsupported label from HM3D training data. No fabricated frames and
no diffusion-enhanced frames used as ground truth.

2026-12-15: both gaps are resolved as custom actions, not masks — `MOVE_BACKWARD` as a negative
forward step, `PICK_OBJECT` against a Habitat 2.0 Rearrange scene with object instances. Each
custom action must produce a real frame and be listed in `supported_actions`.

## Prerequisites

1. Accept the Matterport / HM3D dataset terms.
2. Finish the disk expansion; keep at least ~10 GB free after the environment
   and minival download.
3. Install Habitat-Sim + Habitat-Lab in the Linux Docker image (headless EGL
   build), pinned to an exact version.
4. Fix Docker GPU passthrough, or accept CPU rendering for the minival smoke.
5. Keep the existing AI2-THOR tests and smoke script green throughout.

## Week 2 execution checklist

- [ ] Add `dataset/docker/habitat.Dockerfile` (Habitat-Sim headless + EGL/GL
      libraries) or extend the existing image.
- [ ] Download minival with the official utility:

      python -m habitat_sim.utils.datasets_download \
        --uids hm3d_minival_v0.2 --data-path dataset/raw/hm3d

      (may require the credentials/terms accepted in step 1).
- [ ] Add `dataset/configs/habitat_hm3d.yaml`: scene list, `fps: 10`,
      `frame_size: [128, 128]`, `forward_step: 0.25`, `turn_degrees: 30`, the
      action map, and an explicit `supported_actions` list.
- [ ] Implement the two custom actions in that config: `MOVE_BACKWARD` (negative forward step)
      and `PICK_OBJECT` (Rearrange scene with object instances). Each must return a real frame.
- [ ] Add `scripts/check_habitat.py` modelled on `check_ai2thor.py`: load one
      scene, print scene name and agent pose, run the supported actions, save
      real frames to `dataset/raw/_smoke_hm3d/`, and stop the simulator.
- [ ] Extend `dataset/tests/test_config.py` to validate the Habitat config and
      assert that unsupported actions are explicitly masked rather than mapped.
- [ ] Run the smoke test, save frames, and append the real output to this
      record. Do not claim success without frames and action results.
- [ ] Re-run `python -m pytest dataset/tests -q` and
      `ruff check dataset scripts/check_ai2thor.py`.

## Acceptance criteria

- A real HM3D frame at 128×128, with depth and semantics available.
- All natively supported canonical actions and the two custom actions
  (`MOVE_BACKWARD`, `PICK_OBJECT`) succeed from a deterministic start.
- Actions a scene does not support are declared in `supported_actions`, never faked or silently
  remapped.
- AI2-THOR tests, ruff, and the existing smoke script still pass.
- Generated frames stay under `dataset/raw/` and remain gitignored.

## Risks and fallbacks

| Risk | Mitigation |
|---|---|
| Habitat install / headless EGL failure | Pin versions; test minival on CPU; keep AI2-THOR baseline |
| Docker GPU unavailable | Record a small minival subset on CPU; train natively on Windows CUDA |
| Disk pressure | Minival first; val only after expansion; delete install caches |
| Action-map gaps (`MOVE_BACKWARD`, `PICK_OBJECT`) | Both are custom actions (2026-12-15); AI2-THOR keeps pick labels until Rearrange scenes exist |
| HM3D is static scans (baked lighting, no dynamic actors) | Accept as a realism step; dynamic data is out of Week 2 scope |
| Domain mismatch between HM3D frames and AI2-THOR latents | Fine-tune the VAE on a mix; evaluate on held-out scenes |

## Decisions before recording

1. 2026-12-15 — `MOVE_BACKWARD`: custom Habitat action (negative forward step), registered with the
   native actions and unmasked.
2. 2026-12-15 — `PICK_OBJECT`: custom action, implemented against a Habitat 2.0 Rearrange scene with
   object instances. Until that scene set is available, pick episodes come from AI2-THOR and
   `supported_actions` declares it absent for HM3D.
3. Scene split: minival only, or a subset of val for train/eval separation? (still open)
