# WorldForge — Week 2 Report

Week 2 (Days 8–14) delivered two components behind one action-driven WebRTC
loop: an **action-conditioned DiT** that refines unobserved regions, and a
**reconstruction branch** that turns one uploaded photo into a navigable 3D
scene. A photo upload runs depth/normal estimation and scene building in one
request; the existing canvas stream then serves the scene renderer, and the
same `actions` DataChannel drives camera movement and/or tracks refinements.

Status: code, data, and integration complete for the Week 2 scope. Evidence
was collected on the CPU laptop and the RTX 4060 Laptop GPU (8 GB) host on
22–23 December 2026. No physics, object-state persistence, or
robotics-simulator validity is claimed anywhere.

Mid-review sentence (verbatim):

> Week 2 ships the action-conditioned DiT as specified, plus a reconstruction
> branch that turns one photo into a navigable scene — the DiT refines
> unobserved regions, the renderer guarantees camera control.

## 1. Team and ownership

| Member | Branch | Week 2 ownership |
|---|---|---|
| Bhargav — Pair 1 lead / Data | `Bhargav` | Habitat install gate, HM3D config, recorder, depth export, split, dataset card, GPU host |
| Pavan — Model / DiT | `Pavan` | DiT scaffold, latent loader, training, checkpoint, hole refinement, action conditioning, latency/eval, `docs/models/DIT.md` |
| Vinesh — Team lead / Backend | `Vinesh` | Upload endpoint, depth/normals inference, scene builder, renderer camera controls, hole mask, integration, checks, report, merges |
| Omkarnadh — Frontend | `Omkarnadh` | Upload form/states, scene viewer, keyboard camera controls, generated-region labels, end-to-end flow, capture, frontend README |

Merged Week 2 PRs on `main`: #43 upload→walkthrough flow, #44 action-conditioning
loop, #46 Week 2 HM3D dataset evidence, #48 scene cleanup lifecycle, #49 DiT
model card + latency, #50 real-browser validation. This report is the Day 14
PR merge. Evidence freeze before this report: `main` at `c3d94dc` (merge of
PR #50), 23 December 2026.

## 2. Day gates

| Day | Gate | Outcome and where |
|---|---|---|
| 8 | One HM3D frame + depth in hand | Habitat-Sim smoke recorded in WSL2 + Mesa D3D12; minival set under gitignored `dataset/raw/hm3d/`; upload endpoint + UI form shipped; see §3 and `docs/dataset/HM3D_STATS.md` |
| 9 | Depth map saves beside the photo | Depth/normals inference runs in `POST /api/scenes` and writes `depth.npy`, `depth.png`, `normals.png` beside the source; upload client shows validation errors |
| 10 | Scene loads in the viewer | Layered mesh scene (`scene.gltf`, `mesh.bin`, `texture.png`, `scene.json`) built from photo + depth; Three.js viewer loads it as the no-stream fallback |
| 11 | WASD moves the 3D camera | Keys → `actions` DataChannel → `ActionQueue` → `CameraPose` (`0.25 m` step, `30°` turn) → `SceneGeometry.render`; `RESET` returns to the shot pose |
| 12 | Filled frame after a turn | Occlusion `hole_mask` → async DiT refinement hook; generated/pending/unavailable labels stream in frame metadata and render in the UI |
| 13 | Upload → walkthrough in one flow | Upload validates, builds, activates the scene; UI auto-connects and streams 512×512 at 10 FPS without pressing Reset; abandoned uploads cleaned up |
| 14 | Both review criteria captured | TURN_LEFT/RIGHT direction and repeatability measured; 40-frame PNG walkthrough with generated labels captured (renderer geometry + single-step hole refinement); report + verification below |

Owners per day are the four members in §1; the detailed day-level split is in
the internal Week 2 plan.

## 3. Install gate and HM3D facts

Source: `docs/dataset/HM3D_STATS.md`, `docs/dataset/DATASET_CARD.md` (counts
recomputed from the local, gitignored HM3D recordings; no frames, depth maps,
or latents are committed).

- `habitat-sim` has no Windows wheel. Recordings ran in WSL2 Ubuntu 22.04 with
  a Python 3.9 conda environment: `habitat-sim 0.3.3`,
  `habitat-lab 0.3.320260507`, `numpy 1.26.4`, `pillow 11.3.0`, `pyyaml 6.0.2`.
- GPU host: `NVIDIA GeForce RTX 4060 Laptop GPU`, 8188 MiB, PyTorch
  `2.4.1+cu121`, `torch.cuda.is_available() = True`.
- NVIDIA EGL failed in WSL; Mesa D3D12 rendered successfully with
  `--wsl-d3d12` (`Renderer: D3D12 (NVIDIA GeForce RTX 4060 Laptop GPU)`).
  All 30 recorded episodes used that path.
- The local minival copy lacks semantic descriptor files (`.scn` /
  `info_semantic.json`); RGB and depth rendered normally.
- AI2-THOR remains the declared fallback and the `PICK_OBJECT` label source.

Recorded HM3D dataset (`habitat/hm3d-minival`), validated with
`dataset.validate --manifest dataset/raw/hm3d/manifest.json --root dataset/raw/hm3d`:

| Split | Scenes | Episodes | Frames | Notes |
|---|---:|---:|---:|---|
| train | 7 | 21 (`ep_1001`–`ep_1021`) | 1260 | scene-disjoint |
| val | 3 | 9 (`ep_1022`–`ep_1030`) | 540 | held-out subset of the 10 recorded minival scenes; official HM3D `val` was not downloaded |
| total | 10 | 30 (`ep_1001`–`ep_1030`) | 1800 | 10 FPS, 128×128 RGB, 180.0 s, 60 frames/episode |

Action labels (1800 total, 30 `RESET` at frame 0 only):

| Action | Count | Share |
|---|---:|---:|
| `NONE` | 337 | 18.72% |
| `MOVE_FORWARD` | 376 | 20.89% |
| `MOVE_BACKWARD` | 331 | 18.39% |
| `TURN_LEFT` | 359 | 19.94% |
| `TURN_RIGHT` | 367 | 20.39% |
| `PICK_OBJECT` | 0 | 0.00% |
| `STOP` | 0 | 0.00% |
| `RESET` | 30 | 1.67% |

`dataset/configs/habitat_hm3d.yaml` declares `supported_actions` as `NONE`,
`MOVE_FORWARD`, `MOVE_BACKWARD`, `TURN_LEFT`, `TURN_RIGHT` with
`masked_actions: []`. `MOVE_BACKWARD` is a real backward step
(`backward_step_m: -0.25`); `PICK_OBJECT` is 0 in plain HM3D navigation and
stays on AI2-THOR (Habitat 2.0 Rearrange scene set not available); neither
custom action is masked or fabricated.

Depth export: 600 `float32` `(128, 128)` metre maps across 10 episodes
(`ep_1001` and `ep_1022`–`ep_1030`), stored only under gitignored
`dataset/raw/hm3d/<episode>/depth/`. The committed Week 1 manifest still
validates (`OK: 2 episode(s), 120 frame(s)`, `AI2-THOR/FloorPlan_Train1_1`).
HM3D is academic, non-commercial; frames, depth, latents, and local manifests
stay out of git.

## 4. Action-conditioned DiT

Full architecture, tensor contract, configs, evaluation, and unmeasured items:
[`docs/models/DIT.md`](../models/DIT.md).

- Pure-PyTorch `ActionConditionedDiT` (`models/dit/model.py`), DDPM epsilon
  prediction over `(4, 16, 16)` latents at 128×128; previous `N=4` context
  frames + canonical action index `0..7` condition every AdaLN block via
  timestep + learned action embedding. The frozen latent schema, action enum,
  manifest schema, and message shapes are unchanged.
- Live refinement path: action metadata → SD VAE encode of the current rendered
  frame (repeated across the `N=4` context window) → `refine_latents(...,
  hole_mask=...)` → composite only inside renderer hole pixels. Observed pixels
  stay verbatim; synthesized hole pixels carry the `generated` label. The
  rolling `LatentContextBuffer` lives in `models/dit/action_loop.py` and is used
  by the action-loop probe/tests, not by the backend `HoleRefiner`.
- Action-swap evidence on identical `ep_1001` context (`TURN_LEFT=3` vs
  `TURN_RIGHT=4`): checkpoint output `max_abs_diff=0.577003`,
  `mean_abs_diff=0.182407`, `l2_diff=7.118749`; action loop `max_abs_diff=0.530255`,
  `l2_diff=7.837444`.
- Held-out HM3D evaluation (`models.dit.eval_hm3d`, `val` split, 9 episodes /
  504 windows, 8 DDIM steps, 9 samples): diffusion MSE `0.929842 ± 0.016616`;
  masked hole refinement PSNR `11.17 dB` / SSIM `0.2215` vs VAE-decoded target
  and PSNR `11.14 dB` / SSIM `0.2161` vs raw HM3D frame. This evaluates the
  20-step CPU checkpoint, not a converged model.

Real training run on the RTX 4060 (train split only, `ep_1001..ep_1021`):

```bash
python -m models.dit.train \
  --latents $(for i in $(seq 1001 1021); do echo dataset/processed/latents/ep_$i.npz; done) \
  --steps 5000 --batch-size 8 --device cuda \
  --hidden-dim 256 --depth 6 --num-heads 8 \
  --out-dir models/checkpoints --checkpoint-name dit_hm3d.pt \
  --log-every 100
```

```text
Training ActionConditionedDiT on cuda | params=7,395,344 | episodes=21 | windows=1176 | steps=5000 | batch_size=8
step=100/5000  | loss=0.437407 | elapsed=5.09s
step=500/5000  | loss=0.065193 | elapsed=22.39s
step=1000/5000 | loss=0.095423 | elapsed=44.12s
step=2500/5000 | loss=0.175015 | elapsed=105.73s
step=5000/5000 | loss=0.206320 | elapsed=207.56s
Saved checkpoint: models/checkpoints/dit_hm3d.pt (88,881,074 bytes / 84.76 MB) in 208.82s
```

`s/step = 207.56 / 5000 = 0.0415`. Checkpoint reloaded on `cuda:0`:
`step=5000 final_loss=0.20632048 episodes=21 device=cuda:0`;
`models/dit/tests/test_checkpoint.py` → `4 passed in 6.38s`. The loss
oscillates roughly 0.04–0.45 and has not converged; this is a real trained
checkpoint for the refinement/plumbing evidence, not a converged model.
Checkpoints remain in gitignored `models/checkpoints/` and are never committed.

## 5. Reconstruction branch flow

API details: [`docs/week2/API.md`](API.md); frontend run/validation notes:
[`frontend/README.md`](../../frontend/README.md).

1. **Upload** — `POST /api/scenes` accepts multipart `photo` (JPEG/PNG, ≤15 MB,
   decodable, long side ≥1024 px). Missing EXIF focal length/sensor width adds
   the ~65° horizontal-FOV warning instead of failing. Response shape is frozen:
   `{"scene_id","width","height","warnings"}`.
2. **Depth/normals + scene** — the endpoint runs the pretrained
   `depth-anything/Depth-Anything-V2-Small-hf` depth model and writes
   `depth.npy`, `depth.png`, `normals.png`, and the layered mesh scene
   (`scene.gltf`, `mesh.bin`, `texture.png`, `scene.json`) beside the source
   under gitignored `backend/uploads/<scene_id>/`. Failures remove the new
   directory, leave the previous active scene, and return `503` without
   logging photo bytes/paths.
3. **Active scene + stream** — the upload becomes the active scene, so the next
   video `POST /offer` attaches `SceneVideoTrack` (512×512, 10 FPS). Without a
   presented scene it falls back to the Week 1 `DummyVideoTrack` (640×480,
   10 FPS). `RESET` is camera-only and does not delete the upload.
4. **Camera control** — `actions` DataChannel messages update `CameraPose`
   (`MOVE_FORWARD` `0.25 m`, `MOVE_BACKWARD` `-0.25 m`, `TURN_LEFT`/`TURN_RIGHT`
   `30°`, `RESET` to the shot pose). Camera motion is geometry in the renderer,
   not generation.
5. **Hole refinement + labels** — missing/unobserved pixels form a hole mask;
   the async `HoleRefiner` refines latents with the DiT and composites only
   hole pixels. Frame metadata carries `generated` (`label`, `filled`,
   `reason`, `pixel_fraction`, `latent_fraction`, …). Visible labels include
   `no generated region (mask empty; observed geometry preserved)`,
   `unobserved renderer region (refinement pending; observed geometry shown)`,
   `unobserved renderer region (model unavailable; not filled)`, and
   `generated (DiT hole refinement; unobserved regions synthesized, not ground truth)`.
6. **Frontend** — upload auto-connects to the new scene without pressing Reset;
   the Three.js `SceneViewer` is only the no-stream fallback. A dropped
   connection clears the frontend scene state and the backend removes an
   upload that was rendered/started when its last peer disconnects; replacing
   or discarding an abandoned upload calls `DELETE /api/scenes/{scene_id}`.

## 6. Measured latency, FPS, and resolution outcome

### Action and refinement latency

| Host / path | Measured result |
|---|---|
| CPU laptop, smoke checkpoint, aiortc probe | ack p50 `2.1–2.7 ms`; `action_to_frame_ms` p50 `144.8`, p95 `164.4`, max `164.4`; `refine_ms=665.173`, `elapsed_ms=8145.906`; `turn_to_pending_s=0.141`, `turn_to_refined_s=8.329` |
| RTX 4060, `check_actions.py` (trained checkpoint) | 100/100 accepted, ack p50 `2.20 ms`, p95 `3.12 ms`, max `3.53 ms` (smoke checkpoint: p50 `1.44 ms`, p95 `2.04 ms`, max `2.68 ms`) |
| RTX 4060, `check_actions.py --video` | 100/100 accepted, ack p50 `1.63 ms`, p95 `2.64 ms`, max `5.48 ms`; 22 frames, 512×512, 10.0 FPS; `action_to_frame_ms(count=3, p50=99.6, p95=109.9, max=109.9)`, `probe_ack_max=5.79 ms` |
| RTX 4060, dedicated `TURN_RIGHT` probe (trained checkpoint) | `turn_to_pending_s=0.138`, `turn_to_refined_s=1.016`, `refine_ms=157.786`, `elapsed_ms=805.602`; frame 16 `refining` → frame 25 `refined`, `filled=True`, `pixel_fraction=0.4766` |
| RTX 4060, headless Chrome CDP (trained checkpoint) | overlay 10 FPS, DataChannel latency 6–8 ms; ack RTT 4.5–9.6 ms (6/6 accepted); pongs 1.7–9.4 ms; keypress→frame metadata: A pending `49.4 ms`, A refined `466.0 ms`, D `134.8`/`57.1 ms`; first A `refine_ms=134.509`, `elapsed_ms=331.859`; second turn (yaw +60°) `refine_ms=390.206`, `elapsed_ms=721.014` |
| Frontend validation host (RTX 3050, CPU checkpoint) | 40 frames in `3.899 s` = 10.00 FPS; ack p50 `14.51 ms`, p95 `40.14 ms`, max `41.49 ms`; action→frame p50 `119.2 ms`, p95 `122.1 ms`, max `122.1 ms`; live browser 8–11 FPS, 2–26 ms overlay latency; keypress→first changed frame median `181 ms` |

The `--video` run's observed labels list contained only the mask-empty and
pending labels because its 22-frame window ended before the refined frame
arrived; the dedicated `TURN_RIGHT` probe above captured the refined frame and
its generated label.

Median action-ack latency is under 15 ms on all three hosts: RTX 4060
`1.63–2.20 ms`, CPU laptop `2.1–2.7 ms`, and RTX 3050 host `14.51 ms` (its
p95/max `40.14` / `41.49 ms` exceeded 15 ms). CUDA refinement reduces
`refine_ms` from ~665 ms (CPU laptop) to ~158 ms and turn→refined from ~8.3 s
to ~1.0 s for the first turn.

### Resolution / render benchmark

The WebRTC renderer is the NumPy CPU splat renderer in `backend/app/render.py`;
the GPU does not accelerate it. The 10 FPS budget is 100 ms/frame.

| Host | 512×512 | 768×768 | 1024×1024 |
|---|---:|---:|---:|
| RTX 4060 host CPU | `21.47 ms` (46.6 FPS ceiling) | `34.05 ms` (29.4 FPS) | `59.07 ms` (16.9 FPS) |
| RTX 4060 earlier run | `21.51 ms` | `37.73 ms` | `61.94 ms` |
| CPU laptop | `30.1 ms` | `60.2 ms` | `99.3 ms` (earlier run `125.7 ms`) |

**Outcome:** keep the 512×512 default (`DEFAULT_GRID_LONG_SIDE = 160`,
`DEFAULT_TEXTURE_LONG_SIDE = 512` in `reconstruction/scene.py`). All three sizes
fit the 100 ms budget on the 4060 host, with 1024 leaving ~41 ms headroom, but
the written default remains 512 and no scene/render resolution was changed in
Week 2.

### Optional depth-model benchmark (RTX 4060, CUDA)

Measured on a synthetic team-owned 1280×960 room image (never a personal
photo): median inference `Small 128.1 ms / 244.0 MB`, `Base 197.5 ms / 615.8 MB`,
`Large 448.9 ms / 1702.7 MB`, `Metric-Indoor-Large 559.7 ms / 1702.7 MB`
(allocated VRAM peaks). Quality on 100 HM3D frames (10 episodes, 128×128):
Small/Base/Large are effectively tied (mean Spearman `0.9437 / 0.9462 / 0.9420`);
Metric-Indoor-Large raw absolute depth is badly calibrated (mean prediction
`4.17 m` vs `1.66 m` GT) and its relative ordering is worse. **Decision:** keep
`depth-anything/Depth-Anything-V2-Small-hf`; the upload pipeline remains pinned
to CPU depth inference.

## 7. Mid-review captures

Evidence is kept local/gitignored; no user photo, HM3D frame, latent, or
checkpoint is committed. Both criteria are verified on the renderer-geometry +
single-step DiT hole-refinement loop; a 30-frame open-loop autoregressive
DiT-only rollout is not measured (§10).

### Criterion 1 — TURN_LEFT vs TURN_RIGHT determinism

- Local CPU aiortc capture (23 Dec 2026, 512×512, 51 frames saved under the
  workspace-local gitignored `docs/team/week2/captures/day14/turn_shift/`,
  summary in `direction_summary.json`): cross-correlation of frame content vs
  the baseline view over ±350 px gives best horizontal shift
  **`+323 px` for `TURN_LEFT`** (content moves right; camera turns left) and
  **`-324 px` for `TURN_RIGHT`**, each repeated turn giving the same
  `+323` / `-324` result. TURN_LEFT and TURN_RIGHT are opposite, symmetric
  directions.
- Real Chrome live validation (`frontend/README.md`, Day 14 Runtime Validation):
  `A` visibly turned the camera left and `D` right; a second left/right pair
  returned to the same views. The blue object's pixel-mask centroid was
  `(270.72, 262.14)` at baseline, `(270.91, 262.47)` after the first
  left/right round trip, and `(271.35, 261.91)` after the second — within
  `0.7 px`; repeated left views had centroids within `0.2 px`.
- RTX 4060 Chrome capture: first `A` (`TURN_LEFT`) produced pending then
  refined (`filled=True`, `refine_ms=134.509`, `elapsed_ms=331.859`); a second
  `A` returned the same cached refinement; `D` (`TURN_RIGHT`) twice returned to
  the baseline view with `reason=mask_empty`, `filled=False`. Direction was
  repeatable.

### Criterion 2 — 30+ frame run with object permanence and generated label

- RTX 4060 headless Chrome capture: upload → connected took **12,343.9 ms**
  with `resetClicks=0` (upload API `2,182 ms`; offer POST `5,178 ms` in that
  run); **40 canvas PNG frames over 6,396.2 ms** (63 new stream frames) were
  captured while holding/repeating turns. Geometry stayed visible
  on observed regions; the generated-region label showed pending for 3
  captures and generated for 37. First turn (yaw +30°): `Generated region ·
  48% of view` (`refine_ms=134.509`, `filled=True`); second turn (yaw +60°,
  fully unobserved): `Generated region · 100% of view` (`refine_ms=390.206`,
  `elapsed_ms=721.014`). No browser console errors or page exceptions.
  Capture files are local only on the RTX 4060 host, under its generic temp
  path `<temp>\opencode\midreview\` (frames/,
  walkthrough/frame_000..039.png, screenshots/, midreview_report.json) — not
  in this repository.
- Frontend validation: 40 consecutive 512×512 frames received in 3.899 s with
  10.00 FPS and frame metadata indices 0–39 with no gaps; with the CPU
  checkpoint a 14 s probe received 140 frames / 140 metadata messages
  (`1 mask_empty`, `76 refining`, `63 refined`, `filled=True`,
  `pixel_fraction=0.4766`); without a checkpoint the label correctly reported
  `model_unavailable` / "not filled" instead of claiming generated content.

## 8. Verification

All commands below were run on the merged Day 14 branch (`Vinesh` including
`origin/main` at `c3d94dc`) on the CPU laptop unless marked RTX 4060. Real
output:

```text
$ python -m pytest -q
277 passed, 2 skipped, 2 warnings in 80.38s

$ ruff check backend reconstruction models scripts dataset training
All checks passed!

$ cd frontend && npm test -- --run
Test Files  12 passed (12)
Tests  123 passed (123)

$ npx tsc --noEmit     # exit 0, no output
$ npm run build
dist/assets/SceneViewer-DQHPZFDB.js  617.77 kB │ gzip: 154.42 kB
(!) Some chunks are larger than 500 kB after minification. [pre-existing SceneViewer chunk warning]
✓ built in 559ms
```

```text
$ python -m scripts.check_week1 --full
CHECK               | STATUS | DETAIL
layout:backend      | PASS   | 4 files
layout:dataset      | PASS   | 4 files
layout:models       | PASS   | 3 files
layout:training     | PASS   | 3 files
layout:frontend     | PASS   | 3 files
layout:scripts      | PASS   | 3 files
layout:requirements | PASS   | 2 files
network:health      | PASS   | 200 status=ok
network:video       | PASS   | 10 frames 640x480 9.9fps
network:action      | PASS   | seq=1 accepted=True
network:frontend    | PASS   | frontend\dist\index.html
data:manifest       | PASS   | valid
data:episodes       | PASS   | 2 episode(s) on disk with >=60 frames
data:latents        | PASS   | ep_0001.npz (60, 4, 16, 16)

14 passed, 0 failed
```

RTX 4060 host (`worldforge311`, `torch 2.4.1+cu121`, CUDA available,
`NVIDIA GeForce RTX 4060 Laptop GPU` 8188 MiB, `transformers 4.57.6`):

```text
$ python -m pytest backend/tests models/dit/tests models/vae/tests training/tests -q
198 passed, 2 skipped

$ ruff check backend reconstruction models scripts
All checks passed!

$ python -m scripts.check_actions
PASS: acks=100 accepted=100 p50=2.20ms p95=3.12ms max=3.53ms

$ python -m scripts.check_actions --video
PASS: acks=100 accepted=100 p50=1.63ms p95=2.64ms max=5.48ms
SCENE: frames=22 resolution=512x512 fps=10.0
action_to_frame_ms(count=3,p50=99.6,p95=109.9,max=109.9)
probe_ack_max=5.79ms

$ python -m models.dit.train ... --steps 5000 --device cuda ...   # TRAIN_EXIT=0
... 0.0415 s/step; checkpoint 88,881,074 bytes; reload on cuda:0 step=5000 episodes=21
$ python -m pytest models/dit/tests/test_checkpoint.py -q
4 passed in 6.38s
```

Git/artifact isolation check on the final tree:

```text
$ git ls-files | grep -icE 'backend/uploads|dataset/raw/hm3d|dataset/processed/latents|models/checkpoints|docs/team|\.hermes'
0
$ git status --short      # clean after the report commit
```

All Week 2 captures, uploads, HM3D frames/depth, latents, and checkpoints stay
local/gitignored; the committed Week 1 manifest is unchanged.

## 9. Known limitations

- The DiT is small (7,395,344 parameters at `hidden_dim=256, depth=6,
  num_heads=8`) and trained 5000 steps on 21 HM3D episodes / 1176 windows. The
  5000-step loss oscillates (~0.04–0.45, final `0.206320`) and has not
  converged; held-out PSNR/SSIM is from the 20-step CPU checkpoint and is low
  (`~11.2 dB`, SSIM `~0.22`). By design the DiT refines unobserved regions only;
  the renderer guarantees camera motion.
- CPU live refinement is slow: ~665 ms `refine_ms` / ~8.1 s elapsed on the
  laptop; CUDA reduces it to ~158 ms / ~0.8 s elapsed, which is still not
  real-time. A GPU is required for interactive refinement.
- The WebRTC 512×512 renderer is NumPy CPU code at 10 FPS; the RTX 4060 GPU is
  not used by the renderer. 1024×1024 fits the 100 ms budget on the 4060 host
  but the default remains 512×512.
- One photo gives a room-scale scene only; unphotographed areas are generated
  and labelled, and house scale is not demonstrated. No physics, object-state
  persistence, or robotics-simulator validity is claimed. `PICK_OBJECT` is
  imagined only and has 0 HM3D nav labels (AI2-THOR stays the fallback label
  source).
- The depth model stays pinned to CPU in the upload path; its GPU benchmark was
  one-off. The 4060 CUDA environment uses `transformers 4.57.6` and
  `torch 2.4.1+cu121`, not the `requirements/reconstruction.txt` pins
  (`transformers==5.27.1`, `torch==2.15.0`); CUDA claims are from that host.
- Temporary uploads are removed on last-peer disconnect; a running local
  backend must have `torch`/`transformers` and the depth model cache available
  or `POST /api/scenes` returns 503.
- No automatic WebRTC reconnection and no TURN server; local connectivity is
  required. The in-app Chromium on the 4060 host returned zero ICE candidates,
  so the browser capture used headless Chrome via CDP.

## 10. Not measured

- 30-frame open-loop autoregressive DiT rollout / object-permanence metric: not
  measured. The 40-frame mid-review capture uses renderer geometry plus
  single-step hole refinement with generated labels, not a 30-frame chain of
  DiT-only predicted frames.
- 100-step rollout drift / long-run stability metric and multi-room/house-scale
  alignment.
- Multi-photo pose estimation (SfM or phone AR) and video input (deferred).
- Official HM3D `val` split (not downloaded); the reported `val` is the
  held-out subset of the 10 recorded minival scenes.
- PSNR/SSIM for the 5000-step CUDA checkpoint (only the 20-step CPU checkpoint
  has PSNR/SSIM in `docs/models/DIT.md`); no 100-step comparative rollout.
- GPU end-to-end upload/depth latency inside the pipeline (depth stays pinned
  to CPU; the 4060 benchmark measured standalone depth inference).
- Browser layout measurements at 1280×720, 1280×900, and 1280×1080 for the
  Week 2 report; the frozen UI layout/CSS was not redesigned in Week 2, and the
  captures above record the runtime flow, not responsive layout checks.
- Non-Chromium browsers; the validated browser is Chrome.

## 11. Reproduce

```bash
python -m pytest -q
ruff check backend reconstruction models scripts dataset training
cd frontend && npm test -- --run && npx tsc --noEmit && npm run build && cd ..

python -m uvicorn backend.app.main:app --port 8000
python -m scripts.check_week1 --full
python -m scripts.check_actions
python -m scripts.check_actions --video
```

Optional 4060 checks (WSL2 CUDA environment, from the local team runbook):

```bash
python -m pytest backend/tests models/dit/tests models/vae/tests training/tests -q
python -m reconstruction.benchmark_depth --scene-dir backend/uploads/sample --device cuda --runs 3 --warmup 1
python -m models.dit.eval_hm3d --checkpoint models/checkpoints/dit_hm3d.pt --split val --batch-size 16 --eval-refine-samples 9 --steps 8 --seed 42
```
