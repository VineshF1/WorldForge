# WorldForge — Week 3 Report

Week 3 (Days 15–21) turns the Week 2 8-step DDIM refinement baseline into a
measured few-step path: a **4-step consistency distillation student** of the
5,000-step `dit_hm3d.pt` teacher on the aligned 4-point grid
(`[999, 666, 333, 0]`), selected over 3-step consistency and reduced-step DDIM;
a **GPU-only `DA3METRIC-LARGE` depth upgrade** with V2 Small as explicit-config
fallback; a measured 30/100-step open-loop rollout and history-noise ablation;
and merged-tree live WebRTC and browser verification of the paired student
configuration.

Status: Week 3 scope complete on `main` at `ad84538` (30 December 2026). GPU
evidence was collected on the RTX 4060 Laptop GPU (8 GB) host in WSL2 Ubuntu
22.04 on 24–29 December 2026; the local Windows CPU host was used for the
Day 21 evidence audit, regression gate, and dead-code/artifact checks. No physics, object-state
persistence, or robotics-simulator validity is claimed. The renderer geometry
controls camera motion; the DiT refines unobserved hole pixels only.

Entry gate: PR #51 merged as `00a2e10` and tag `mid-review` points at
`00a2e10` (`Merge pull request #51 from VineshF1/Vinesh`).

Evidence base: all measured runs, commands, and verbatim output are recorded
in [`EVALUATION.md`](EVALUATION.md); the model card is
[`docs/models/DIT.md`](../models/DIT.md). Day 21 member documentation updates
are all merged: #73 (frontend Week 3 notes) and #74 (final data and evidence
audit) on 30 December 2026, and Pavan's DiT model card update as #72 on
29 December. The merged Week 3 PR ledger is §2.

## 1. Team and ownership

| Member | Branch | Week 3 ownership |
|---|---|---|
| Bhargav — Pair 1 lead / Data | `Bhargav` | Verified HM3D held-out latents/raw frames, 4060 run execution and evidence log, data/evidence audit, depth benchmark execution |
| Pavan — Model / DiT | `Pavan` | Few-step sampler/distillation, history-noise ablation, 30/100-step rollout metric, checkpoint/reload tests, DiT model card |
| Vinesh — Team lead / Backend | `Vinesh` | Depth benchmark and integration, `HoleRefiner` step/sampler/noise config, context anchor, live turn probe, browser regression, report, merges |
| Omkarnadh — Frontend | `Omkarnadh` | Frame-metadata parsing for refinement telemetry, browser/UI regression, layout/console checks, real-browser capture |

## 2. Day gates and PR ledger

| Day | Date | Gate | Outcome and evidence |
|---|---|---|---|
| 15 | 24 Dec | Baseline 8-step held-out evaluation + 30/100-step rollout harness on 4060; DA3 benchmark prep | 5,000-step teacher `dit_hm3d.pt` evaluated on the recorded minival held-out subset (9 episodes / 504 windows): full `19.2619 dB / 0.695431`, hole `13.8064 / 0.220720`; rollout baseline recorded; DA3 harness accepts candidate IDs; `EVALUATION.md` Day 15 |
| 16 | 25 Dec | Sweep 8/4/3/2-step DDIM; benchmark DA3 candidates + output compatibility | 4/3/2-step DDIM all fail the quality gate; DA3 candidates benchmarked on 4060 (all 4 completed, `378x504`); output compatibility tests added; `EVALUATION.md` Day 16 |
| 17 | 26 Dec | Depth GO/NO-GO; explicit DiT step/noise/sampler config | **GO** `depth-anything/DA3METRIC-LARGE` (Apache-2.0), GPU-only on RTX 4060 CUDA, merged PR #60; V2 Small sign bug fixed; `WORLDFORGE_NUM_INFERENCE_STEPS`/`WORLDFORGE_HISTORY_NOISE_STD` wired; `EVALUATION.md` Day 17 |
| 18 | 27 Dec | Consistency distillation productionization and PR #64 review fixes | Aligned-grid retrain (`n_timesteps=3`, schedule `[999,666,333,0]`) selected; schedule convention documented + tested; 3-step officially evaluated and demoted; official student evidence recorded; `EVALUATION.md` Day 18 |
| 19 | 28 Dec | Merged-tree paired-config live probe; merged GPU-only depth confirmation; anchor + pairing guard | Merged-tree 4060 turn probe (40 frames) and `check_actions.py --video`; `RefinementPairingError` guard merged PR #68; selected-path viewport browser acceptance merged PR #69; `EVALUATION.md` Day 19 |
| 20 | 29 Dec | Full 4060 regression, held-out re-confirmation, 15-run browser matrix, cleanup | 4060 `294 passed, 2 skipped, 3 warnings` in `34.60s`; quality/drift numbers reproduce Day 18; all 15 browser runs pass at 1280×720/900/1080 automated-only; local CPU gate green; `EVALUATION.md` Day 20 |
| 21 | 30 Dec | Final evidence audit; `docs/week3/REPORT.md`; root README verified updates; final gates | Day 21 member PRs #72–#74 merged (DiT card, frontend notes, final evidence audit); this report and README update; final local gate in §8; artifact audit `0` |

Merge state: all Week 3 PRs #52–#74 are merged into `main` (no open PRs). The
latest `main` is `ad84538`, and its GitHub check runs are green: `Python 3.11`,
`Frontend`, and `Detect frontend` all `success`.

| PR | Day | Owner | Title (as merged) | Merge commit |
|---|---|---|---|---:|
| #51 | entry | Vinesh | Week 2: report and mid-review evidence | `00a2e10` |
| #52 | 15 | Vinesh | Week 3: DA3 depth benchmark prep | `d3f5177` |
| #53 | 15 | Pavan | Week 3: DiT rollout and baseline evaluation | `e6b20e5` |
| #54 | 15 | Omkarnadh | Week 3: parse refinement telemetry | `6d115ea` |
| #55 | 15 | Bhargav | Week 3: HM3D rollout baseline on 4060 | `0ac2d93` |
| #56 | 16 | Bhargav | Week 3: few-step sweep and depth benchmark | `d9b136e` |
| #57 | 16 | Vinesh | Week 3: depth output compatibility | `69addab` |
| #58 | 16 | Omkarnadh | Title: Week 3: validate refinement telemetry handling and browser baseline | `3286719` |
| #59 | 16 | Pavan | Feat: few-step DiT refinement sweep | `b777ee8` |
| #60 | 17 | Vinesh | Week 3: depth decision and step config | `30ec572` |
| #61 | 17 | Pavan | Feat: history noise stabilisation | `d2f5be2` |
| #62 | 17 | Omkarnadh | Week 3: optional telemetry metadata tests | `60f74b8` |
| #63 | 17 | Bhargav | Week 3: Day 17 sampler and depth re-test verification | `e5e696f` |
| #64 | 18 | Bhargav | Week 3: productionize 4-step consistency refinement | `3688ff8` |
| #65 | 18 | Omkarnadh | Week 3: refinement telemetry and sampler compatibility | `0a150c7` |
| #66 | 18 | Vinesh | Week 3: anchor refinement context | `e1eec05` |
| #67 | 19 | Bhargav | Week 3: merged-tree consistency turn probe | `75c8989` |
| #68 | 19 | Vinesh | Week 3: verify consistency refinement live | `e549b33` |
| #69 | 19 | Omkarnadh | Week 3: refinement telemetry in label | `4855892` |
| #70 | 20 | Bhargav | Week 3: 4060 regression and evidence audit | `8722939` |
| #71 | 20 | Vinesh | Week 3: full regression and browser check | `7c1451d` |
| #72 | 20 | Pavan | Week 3: DiT model card update | `fd717d9` |
| #73 | 21 | Omkarnadh | Week 3: frontend week 3 notes | `3bd4a2f` |
| #74 | 21 | Bhargav | Week 3: final data and evidence audit | `ad84538` |

Process observations from the merged history: every Week 3 change entered
`main` through a PR (the `00a2e10..ad84538` first-parent line is 23 PR merge
commits; no direct commits). Merge commits for #52, #53, #55, #59 and #68 were
authored by Bhargav and #60 by Omkarnadh rather than Vinesh, which deviates
from the single-merger plan rule; PR #58 kept a leading `Title:` in its title
and #59/#61 used `Feat:` rather than the `Week 3:` title prefix.

## 3. Week 2 carry-over corrections: resolved vs remaining

| Week 2 carry-over correction | Status | Evidence |
|---|---|---|
| Verification must prove contract behavior (parameter-use tests, cross-module tests, browser layout at 1280×720/900/1080, 4060 output for CUDA claims) | Resolved | Tests cover env override through executed calls, sampler/step pairing, absent/present optional metadata, context anchor; real cross-module renderer/refiner tests; browser viewports covered in PR #69 and the Day 20 15-run matrix; CUDA claims come from 4060 runs |
| No direct commits to `main` | Resolved | All Week 3 changes merged via PRs #52–#74; first-parent history contains PR merge commits only (merge-author deviation noted in §2) |
| PR flow/hygiene (own branch → `main`, green CI, real counts, two-section body) | Mostly resolved | All PRs from member branches to `main`; `main` `ad84538` CI 3/3 green; PR #64 hygiene (title/body/labels/date) resolved before merge; title-prefix deviations remain on #58/#59/#61 |
| Pip-installable requirements + dry-run check on dependency touch | Partial | `requirements/reconstruction.txt` pins the tested 4060 stack (`torch==2.4.1+cu121`, `transformers==4.57.6`, `depth-anything-3==0.1.1`, `addict==2.4.0`); a `pip install --dry-run` transcript is not recorded in tracked `EVALUATION.md` |
| Step count consistent across code/docs; explicit in metadata; every number states its step count | Resolved | `Settings` and `refine_latents` default `8` as safe DDIM fallback; paired student uses `steps=4`; `num_inference_steps`/`sampler` reported in metadata and live probes; `RefinementPairingError` rejects student+8 and teacher+4 (PR #68) |
| Checkpoint confusion; every table states checkpoint/step/host; 5000-step baseline | Resolved | Day 15 re-baseline on `dit_hm3d.pt` step 5000; every Week 3 table identifies checkpoint/step/SHA/host; official student identity recorded in §4 |
| Held-out `val` labeled as recorded minival subset, never official HM3D `val` | Resolved | `EVALUATION.md` and this report call it the recorded minival held-out subset (`ep_1022`–`ep_1030`, 9 episodes / 504 windows); official HM3D `val` not downloaded |
| Live-context mismatch (`LatentContextBuffer` vs real live context) | Resolved | PR #66 anchors refinement to current observed renderer latents; generated pixels are never written back as observed context; RESET/new scene clear state; backend tests cover the renderer path |
| Eval caveats: full-frame and hole-only PSNR/SSIM, sample-weighted MSE, `episode.frame_indices`, exact pasted output | Resolved | Day 15/16/18 evaluations report full-frame and 25% hole PSNR/SSIM vs VAE and raw frames, sample-weighted MSE, raw lookup via frame indices; report copies exact recorded values |
| Depth benchmark/test host assumptions (device-gated CUDA stats, per-model error capture, host-agnostic tests, actual 4060 versions) | Resolved | Pre-install Day 16 run recorded each DA3 model error without aborting while V2 completed; device stats follow resolved device; `EVALUATION.md` reports actual 4060 stack (`Python 3.11.18`, `torch 2.4.1+cu121`, `vision 0.19.1+cu121`, `transformers 4.57.6`) |
| Report/evidence hygiene (daily committed evidence, accurate capture format, no personal/absolute paths, report from logged numbers) | Resolved | Measured runs logged daily in `EVALUATION.md`; Day 20 docs audit confirms no internal-folder links or personal/absolute paths in tracked docs; this report is built from those logs; capture formats stated per section |
| Checkpoint distribution/handoff | **Remaining (open)** | `dit_hm3d.pt` and `dit_hm3d_cd.pt` stay local/gitignored under `models/checkpoints/`; never committed; tracked `models/dit/train_consistency.py` + recorded SHA256/metadata is the reproduce path; distribution decision is still open |
| Day 21 member documentation updates (eval notes, DiT card sync, frontend Week 3 notes) | Resolved | PR #72 (DiT model card update) merged 29 Dec; PR #73 (frontend Week 3 notes) and PR #74 (final data and evidence audit) merged 30 Dec. `frontend/README.md` now carries Week 3 run notes and limitations; `docs/week3/EVALUATION.md` includes the Day 21 audit |

## 4. Selected few-step refinement

### Selected path and checkpoint identity

Selected: **4-step consistency distillation** of the 5,000-step
`dit_hm3d.pt` teacher, using the official aligned-grid student checkpoint.
Local gitignored paths and identities:

| Checkpoint | Size | SHA256 | Training / metadata |
|---|---:|---|---|
| `models/checkpoints/dit_hm3d.pt` (legacy 8-step DDIM teacher, fallback) | `88,881,074` B (`84.76 MB`) | `554bd9e975ed1affcc6c569661e6659bfa645e971d48a139cbf965fd76bab9be` | 5,000 steps, 21 train episodes / 1,176 windows, seed 42, final loss `0.20632047951221466`, 7,395,344 parameters, `0.0415 s/step` |
| **`models/checkpoints/dit_hm3d_cd.pt` (official consistency student, aligned grid)** | **`59,237,952` B (`56.49 MB`)** | **`bd32c7d6050ab25ebcf7afe3c8b5d07442633eff3340aae17a5c2883522e053c`** | 2,000 steps, seed 42, 21 episodes / 1,176 windows, `sampler=consistency`, `sigma_data=0.7`, `teacher_step=5000`, `n_timesteps=3`, `schedule=[999, 666, 333, 0]`, `lr=3e-5`, `batch_size=32`, `ema_decay=0.995`, `final_loss=0.363046795129776`, `train_s=440.196080742` (~7.3 min) |
| Archived mismatched run `models/checkpoints/dit_hm3d_cd_n4.pt` | `59,237,502` B | `0b10461bfb70b2c027cdfa9efd7a9e90576ef691de5641c0a5c42aef6853097f` | 2,000 steps, schedule `[999, 749, 500, 250, 0]`, `final_loss=0.222450`, `train_s=355.4`; superseded locally, not a deliverable |

Official student reload check: `exact_match=True`, `eval_mean=-0.014897901564836502`,
action swap (3 vs 4) `max_abs_diff=0.15621840953826904`,
`mean_abs_diff=0.03856140375137329`, `outputs_differ=True`. Training command
(tracked `models/dit/train_consistency.py`):

```bash
python -u -m models.dit.train_consistency \
  --device cuda --steps 2000 --batch-size 32 --lr 3e-5 --seed 42 \
  --n-timesteps 3 --ema-decay 0.995 --sigma-data 0.7 --log-every 100 \
  --out-dir models/checkpoints --checkpoint-name dit_hm3d_cd.pt
```

The student checkpoint is local and gitignored, not committed. The final
training losses of the `n4` and `n3` runs are not comparable because their
schedule grids differ.

### Schedule convention (resolved in `6150302`)

- **Training:** `--n-timesteps N` means N consistency transitions over N+1
  schedule points `linspace(999, 0, N+1).round().long()`. Default
  `DEFAULT_N_TIMESTEPS = 3` gives `[999, 666, 333, 0]`.
- **Inference:** `--steps S` evaluates at S grid points `linspace(999, 0, S)`
  (S−1 transitions plus the trivial `t=0` boundary). `steps=4` gives the same
  `[999, 666, 333, 0]`; `steps=3` gives `[999, 499, 0]`; legacy 8-step DDIM
  uses `[999, 856, 713, 570, 428, 285, 142, 0]`.
- The convention is documented in `models/dit/train_consistency.py` and
  cross-referenced in `models/dit/refine.py`; the equality
  `consistency_timestep_schedule(3) == linspace(999, 0, steps=4)` is locked by
  `test_consistency_schedule_convention_matches_four_step_inference`.

### Selection screen and 3-step status

Held-out evaluation on the recorded minival held-out subset (`val` in
`hm3d_split.json`, `ep_1022`–`ep_1030`, 9 episodes / 504 windows), seed 42,
9 refine samples, 25% right-region hole. Teacher rows use `dit_hm3d.pt`
(step 5000) at 8- or 4-step DDIM; consistency rows use `dit_hm3d_cd.pt`
(step 2000, `sampler=consistency`); scratch rows are the pre-retrain scratch
student (not a deliverable).

| Path | Full vs VAE PSNR / SSIM | Hole vs VAE PSNR / SSIM | Hole vs raw PSNR / SSIM |
|---|---:|---:|---:|
| 8-step DDIM teacher | `19.2619 dB / 0.695431` | `13.8064 dB / 0.220720` | `13.6508 dB / 0.213507` |
| 4-step DDIM teacher (rejected) | `18.0371 dB / 0.615953` | `12.9755 dB / 0.228667` | `12.8355 dB / 0.219445` |
| Scratch 4-step consistency student | `21.1558 dB / 0.756575` | `15.5602 dB / 0.268365` | `15.4495 dB / 0.257811` |
| Scratch 3-step consistency student | `20.6978 dB / 0.746756` | `15.0666 dB / 0.236823` | `14.8961 dB / 0.226949` |
| **Official 4-step consistency student (aligned grid)** | **`21.8195 dB / 0.768787`** | **`16.3473 dB / 0.337820`** | **`16.2068 dB / 0.324169`** |
| Official 3-step consistency student (not selected) | `21.6876 dB / 0.758805` | `16.2450 dB / 0.334647` | `16.0860 dB / 0.321117` |

The official 4-step student beats the 8-step DDIM teacher by `+2.5576 dB`
full-frame PSNR / `+0.073356` SSIM and `+2.5409 dB` hole PSNR / `+0.117100`
hole SSIM on this protocol. 1–2-step consistency failed the gate (best 1-step
full PSNR `17.03 dB`, hole PSNR `11.56 dB`, hole SSIM `0.0957`); 4/3/2-step
DDIM failed the Day 16 sweep (4-step lost `1.2248 dB` full PSNR and `0.8309 dB`
hole PSNR vs 8-step; 3-step lost `5.3644 dB`; 2-step lost `7.1013 dB`).

**3-step consistency is not selected**, despite being officially evaluated on
the same official checkpoint: held-out full `21.6876 / 0.758805` and hole
`16.2450 / 0.334647` are slightly below 4-step; on the production-style
~50% hole check its SSIM is clearly worse than the 8-step teacher (full
`0.412763` vs `0.448467`, hole `-0.157345` vs `-0.079321`); its
production-wired latency (`28.43 / 92.79 / 106.34 ms`) is a small, inconsistent
gain (it was slower in an earlier run), so 4-step is selected on quality.

### Config pairing and mis-pairing guard

| Checkpoint | `WORLDFORGE_NUM_INFERENCE_STEPS` | `WORLDFORGE_HISTORY_NOISE_STD` | `WORLDFORGE_REFINEMENT_SAMPLER` | Status |
|---|---:|---:|---|---|
| Legacy teacher `dit_hm3d.pt` | 8 | 0.0 | `auto` (→ `ddim`) | Fallback, tested |
| **Consistency student `dit_hm3d_cd.pt`** | **4** | **0.0** | `auto` (→ `consistency`) | **Selected** |
| Consistency student `dit_hm3d_cd.pt` at `steps=3` | 3 | 0.0 | `auto` (→ `consistency`) | Not selected (evaluated; lower quality, worse production-style SSIM than teacher, small/inconsistent latency gain) |

`Settings.num_inference_steps` and `models.dit.refine.refine_latents` keep
default `8` as the safe DDIM fallback. `RefinementPairingError` (PR #68,
merged `e549b33`) rejects mis-paired configurations at load time instead of
running them silently:

```text
student + steps=8 + auto  -> RefinementPairingError: mis-paired refinement config: the consistency student requires num_inference_steps=4, got 8
teacher + steps=4 + auto  -> RefinementPairingError: mis-paired refinement config: the legacy DDIM teacher cannot use num_inference_steps=4 (fails the quality gate); use 8 steps
```

## 5. Measured quality, latency, and rollout

### Held-out evaluation (`models.dit.eval_hm3d`)

Host: WSL2 Ubuntu 22.04, `worldforge311`, Python `3.11.18`,
`torch 2.4.1+cu121`, `torchvision 0.19.1+cu121`, `transformers 4.57.6`,
NVIDIA GeForce RTX 4060 Laptop GPU (`8188 MiB`), CUDA available. Split:
recorded minival held-out subset `val` (`ep_1022`–`ep_1030`, 9 episodes,
504 windows), seed 42, 9 refine samples, 25% right-region hole.

| Method / checkpoint | Diffusion MSE | Full vs VAE PSNR / SSIM | Hole vs VAE PSNR / SSIM | Full vs raw PSNR / SSIM | Hole vs raw PSNR / SSIM |
|---|---:|---:|---:|---:|---:|
| 8-step DDIM teacher `dit_hm3d.pt` step 5000 | `0.147739 ± 0.241669` | `19.2619 / 0.695431` | `13.8064 / 0.220720` | `18.5917 / 0.584808` | `13.6508 / 0.213507` |
| **4-step consistency student `dit_hm3d_cd.pt` step 2000** | **`0.176459 ± 0.280961`** | **`21.8195 / 0.768787`** | **`16.3473 / 0.337820`** | **`20.4381 / 0.637942`** | **`16.2068 / 0.324169`** |
| 3-step consistency student (not selected) | `0.176459 ± 0.280961` | `21.6876 / 0.758805` | `16.2450 / 0.334647` | `20.3985 / 0.632668` | `16.0860 / 0.321117` |

Day 20 re-confirmation on merged `main` (`4855892`) reproduced all
quality/drift values exactly; only wall-clock timing varied (student eval
`dit_refine_mean / median / total_elapsed` `69.51 / 55.59 / 5790.89 ms` vs Day
18 `40.93 / 27.20 / 4926.80 ms`; teacher `92.36 / 93.01 / 5948.90 ms`; rollout
elapsed `45.15s` student / `76.20s` teacher vs Day 18 `47.17s` / `65.80s`).

### Production-style held-out check (real `HoleRefiner`, ~50% hole)

Protocol: 9 held-out `val` samples, target VAE frame at `128x128` with the
right half painted renderer background `(12, 13, 14)`, through real
`HoleRefiner` (`128` resize → SDVAE encode → refine → SDVAE decode → hole-only
composite), seed 42, action `TURN_LEFT`. This is fidelity under production
conditioning on held-out latents, **not** ground-truth quality on real rendered
holes; there is no real-hole ground truth.

| Path | Full vs VAE PSNR / SSIM | Hole vs VAE PSNR / SSIM |
|---|---:|---:|
| 8-step DDIM teacher | `10.0963 dB / 0.448467` | `7.0860 dB / -0.079321` |
| 4-step DDIM teacher | `9.7326 dB / 0.431530` | `6.7223 dB / -0.110008` |
| **4-step consistency student** | **`11.9645 dB / 0.458313`** | **`8.9542 dB / -0.058434`** |
| 3-step consistency student (not selected) | `12.4054 dB / 0.412763` | `9.3952 dB / -0.157345` |

Hole SSIM is negative for every path under this protocol. The 4-step student's
full and hole SSIM are slightly better (less negative for the hole) than the
8-step teacher here, but remain negative; 3-step SSIM is clearly worse than the
teacher. Do not claim good production hole SSIM or ground-truth real-hole
quality.

### Production-wired latency on RTX 4060

Interleaved benchmark, 12 rounds per config, real uploaded production scene
`turn_left` frame (`512x512`, pixel hole fraction `0.4766`), real `HoleRefiner`
+ production `refine_latents` (no monkeypatch), device CUDA, seed 42, warm-up
before timing. Official aligned-grid student (`dit_hm3d_cd.pt`) vs 8-step
DDIM teacher (`dit_hm3d.pt`, step 5000):

| Config | `refine_ms` median (mean) | `elapsed_ms` median (mean) | Wall+sync median (mean) |
|---|---:|---:|---:|
| 8-step DDIM teacher | `58.28 ms` (60.46) | `120.70 ms` (126.83) | `132.78 ms` (141.19) |
| 4-step DDIM teacher (rejected on quality) | `34.72 ms` (37.48) | `91.15 ms` (99.08) | `104.19 ms` (113.19) |
| **4-step consistency student** | **`36.85 ms` (38.45)** | **`101.68 ms` (104.31)** | **`114.76 ms` (117.40)** |
| 3-step consistency student (not selected) | `28.43 ms` (33.12) | `92.79 ms` (96.31) | `106.34 ms` (110.46) |

Versus the 8-step DDIM teacher in this run, the 4-step student reduces median
`refine_ms` by `36.8%`, median `elapsed_ms` by `15.8%`, and median wall+sync by
`13.6%` (`~1.16x` median wall; mean wall reduction `16.9%` / `~1.20x`). An
earlier official run with the mismatched `n_timesteps=4` checkpoint measured
`38.79 / 107.37 / 120.81 ms` vs teacher `75.62 / 154.93 / 168.68 ms`
(`~1.40x` median wall); an earlier scratch-student run measured `~1.21x` wall.
Laptop 4060 timings are noisy across runs (the teacher median `refine_ms` moved
from `75.62` to `58.28 ms`). Honest summary: **~1.15–1.4x total median speedup
across runs, refine loop roughly 1.6–1.8x faster, not 2x end-to-end**. VAE
encode/decode and renderer work bound the end-to-end step. The live probe's
first refined turn (`refine_ms=881.794` Day 18, `1133.168` Day 19,
`213.035` Day 20) is cold/not steady-state; use this warm benchmark for latency.

### 30/100-step rollout and history-noise ablation

Metric definition: open-loop rollout on held-out episodes (`val`, 9 episodes,
seed 42, start index 3, `post_gt_policy=repeat_last`, `history_noise_std=0.0`).
`latent_mse` and decoded PSNR/SSIM are grounded only where recorded ground
truth exists (`pos < T`); `drift` is the step-to-step latent change across
rollout steps. Episodes have 60 frames, so H=30 has 30 grounded steps and 0
unsupervised steps; H=100 has 56 grounded steps followed by 44 unsupervised
steps using `repeat_last`. Values are aggregate episode mean ± population std.

| Horizon | Path | latent MSE | drift | vs VAE full / 25%-region | vs raw full / 25%-region |
|---|---|---:|---:|---|---|
| H=30 | **4-step consistency student** | `0.478557 ± 0.073141` | `0.086535 ± 0.020720` | `14.93 dB / 0.2955`; `15.87 dB / 0.3676` | `14.75 dB / 0.2805`; `15.73 dB / 0.3539` |
| H=100 | **4-step consistency student** | `0.618420 ± 0.148316` | `0.156827 ± 0.066466` | `13.45 dB / 0.3122`; `14.19 dB / 0.3595` | `13.30 dB / 0.2963`; `14.06 dB / 0.3442` |
| H=30 | 8-step DDIM teacher | `1.845455 ± 0.516533` | `1.860918 ± 0.434118` | `10.92 dB / 0.0909`; `11.15 dB / 0.1062` | `10.86 dB / 0.0874`; `11.11 dB / 0.1032` |
| H=100 | 8-step DDIM teacher | `2.288544 ± 0.409806` | `2.958550 ± 0.696026` | `9.45 dB / 0.0574`; `9.65 dB / 0.0693` | `9.40 dB / 0.0551`; `9.61 dB / 0.0672` |
| H=30 | archived mismatched `n_timesteps=4` student | `0.492733 ± 0.047553` | `0.177494 ± 0.005143` | not recorded | not recorded |
| H=100 | archived mismatched `n_timesteps=4` student | `0.521626 ± 0.075691` | `0.182654 ± 0.014270` | not recorded | not recorded |

The aligned-grid student is far closer to the recorded trajectory than the
8-step DDIM teacher at both horizons. Against the archived `n4` checkpoint the
H=100 result is mixed: higher latent MSE (`0.618420` vs `0.521626`), lower
drift (`0.156827` vs `0.182654`), lower full-frame PSNR (`13.45` vs `14.56 dB`),
and higher full-frame SSIM (`0.3122` vs `0.1781`). No object-permanence claim is
made from these open-loop latent rollouts.

History-noise ablation (teacher `dit_hm3d.pt`, step 5000, 8-step DDIM, `val`,
seed 42, same rollout protocol):

| `history_noise_std` | H=30 latent MSE | H=30 drift | H=100 latent MSE | H=100 drift |
|---:|---:|---:|---:|---:|
| `0.0` | `1.845455 ± 0.516533` | `1.860918 ± 0.434118` | `2.288544 ± 0.409806` | `2.958550 ± 0.696026` |
| `0.05` | `1.835543 ± 0.503137` | `1.861266 ± 0.440735` | `2.268622 ± 0.380464` | `2.960844 ± 0.724381` |

`0.05` gives only marginal latent-MSE change and slightly worse drift, so
`WORLDFORGE_HISTORY_NOISE_STD=0.0` stays the default.

Day 16 DDIM sweep (teacher `dit_hm3d.pt`, same held-out protocol) for the
rejected reduced-step DDIM paths:

| Steps | `dit_refine_mean` | Full vs VAE PSNR / SSIM | Hole vs VAE PSNR / SSIM | Full vs raw PSNR / SSIM | Hole vs raw PSNR / SSIM |
|---:|---:|---|---|---|---|
| 8 | `105.64 ms` | `19.2619 / 0.695431` | `13.8064 / 0.220720` | `18.5917 / 0.584808` | `13.6508 / 0.213507` |
| 4 | `55.60 ms` | `18.0371 / 0.615953` | `12.9755 / 0.228667` | `17.6665 / 0.551069` | `12.8355 / 0.219445` |
| 3 | `51.18 ms` | `13.8975 / 0.374343` | `8.7443 / 0.063270` | `13.7945 / 0.358891` | `8.6873 / 0.063916` |
| 2 | `30.58 ms` | `12.1606 / 0.235898` | `7.2193 / 0.075992` | `12.1042 / 0.229274` | `7.1746 / 0.073327` |

## 6. Live integration and browser evidence

### Live WebRTC turn probe (RTX 4060, paired student config)

Day 18 probe on the official aligned-grid student (real `uvicorn` backend +
aiortc, paired env: `WORLDFORGE_DIT_CHECKPOINT=models/checkpoints/dit_hm3d_cd.pt`,
`WORLDFORGE_NUM_INFERENCE_STEPS=4`, `WORLDFORGE_HISTORY_NOISE_STD=0.0`,
`WORLDFORGE_REFINEMENT_SAMPLER=auto`): `health` ok, scene activated HTTP 200,
30 frames received, `TURN_LEFT` ack accepted, refined metadata `filled=true`,
`reason=refined`, `pixel_fraction=0.4766`, `latent_fraction=0.546875`,
`num_inference_steps=4`, `sampler=consistency`, `seed=42`,
`observed_mean_abs_diff_vs_render=1.838622294782465`,
`geometry_observed_region_sanity_ok=true`, `refined_metadata_contract_ok=true`.

Day 19 merged-tree probe re-confirmed the same paired config and metadata
(`40` frames received; `refine_ms=1133.168`, `elapsed_ms=3432.005`,
`observed_mean_abs_diff_vs_render=3.4699401377996755`; timing and VP8 lossy
frame counts differ from Day 18). Day 20 fresh-upload probe on merged `main`
also returned `frame_index=8`, `action=TURN_LEFT`, `filled=true`,
`reason=refined`, `pixel_fraction=0.4766082763671875`, `num_inference_steps=4`,
`sampler=consistency`, `seed=42`, `refine_ms=213.035`, `elapsed_ms=555.944`,
`observed_mean_abs_diff_vs_render=2.382177876252393`, contract/sanity checks
true. These are first-refined-turn probes, not steady-state latency.

The paired action-stream probe on the merged tree (`scripts.check_actions.py
--video`) reported `PASS: acks=100 accepted=100 p50=1.67ms p95=2.25ms max=2.94ms`
and `SCENE: frames=23 resolution=512x512 fps=10.2 ...`; Day 20 merge re-run
reported `p50=1.59ms p95=2.02ms max=3.03ms`, `frames=22`, `fps=10.2`. The
script stops at the first matching frame per probe, so its labels are the
pending/empty-mask states; the refined metadata and generated label are
verified by the turn probe above.

### Browser evidence (headless Chrome; automated vs manual QC stated)

- **Day 18 acceptance (headless Chrome `159.0.0.0`, Playwright, paired
  student config)**: upload via the real Vite frontend succeeded, connection
  `connected`, `TURN_LEFT` ack accepted, generated label
  `Generated region · 48% of view` with detail `generated (DiT hole
  refinement; unobserved regions synthesized, not ground truth)`, stats
  `10 FPS / 23 ms`, no console or page errors. Screenshots (PNG) were captured
  for the initial stream and the turned view. **Automated only; no manual
  visual QC; viewport was not recorded in that capture.**
- **PR #69 selected-path viewport acceptance (merged `4855892`, RTX 4060)**:
  explicit `1280x720`, `1280x900`, and `1280x1080` viewports with the paired
  student config (`steps=4`, `sampler=consistency`, noise `0.0`), `0`
  console/page/network errors, `0.0 px` layout shift, shown
  `4 steps · <ms> ms` detail matching frame metadata, and **manual visual QC
  of the three headless captures**.
- **Day 20 15-run matrix (PR #71, RTX 4060, clean `origin/main` `4855892`)**:
  five approved licensed demo images × three viewports (`1280x720`, `1280x900`,
  `1280x1080`), Chrome `159.0.8154.113` headless via Playwright, DA3 depth on
  CUDA, paired student config. All 15 uploads returned `200`, `/offer` `200`,
  `TURN_LEFT` accepted at `seq=1`, and `0` console errors/warnings, page
  errors, failed requests, or HTTP errors (`C/W/P/F/H = 0/0/0/0/0`). Every run
  passed layout checks: no horizontal overflow; generated label, stats overlay
  and Reset button inside `.stage-frame`; no clipping/overlaps; maximum layout
  shift `0.0 px`; label box `320 x 62.84 px` with one-line title and two-line
  detail; screenshots at exact requested pixel dimensions (15 PNGs). Every
  refined frame metadata check passed (`num_inference_steps=4`,
  `sampler=consistency`, `seed=42`, `filled=true`, `reason=refined`). Every
  upload returned the `~65°` FOV-assumed warning because the images lack usable
  EXIF focal length/sensor width. `pixel_fraction` was
  `0.4733734130859375` for `warehouse_1`, `house_5`, `house_6`;
  `0.473297119140625` for `warehouse_2`; `0.4766082763671875` for `house_7`.
  Labels were `Generated region · 47% of view` (48% for `house_7`) with detail
  `generated (DiT hole refinement; unobserved regions synthesized, not ground
  truth) · 4 steps · <refine_ms> ms` matching metadata, and the pending state
  showed `Refining unobserved region · 47%/48% of view` without steps/ms text.
  **This matrix was automated-only (DOM/layout assertions, browser-event
  capture, metadata/label checks, screenshots); no manual visual inspection of
  rendered pixels was performed.**

| Image | 1280×720 `refine_ms` / `elapsed_ms` | 1280×900 | 1280×1080 | Result |
|---|---|---|---|---:|
| `warehouse_1_kin4519` | `381.918 / 914.334` | `196.676 / 536.642` | `209.359 / 577.27` | PASS all |
| `warehouse_2_wollschlager` | `209.762 / 605.325` | `211.792 / 612.772` | `42.268 / 135.769` | PASS all |
| `house_5_ossian_sweet` | `240.813 / 659.255` | `203.212 / 593.003` | `240.741 / 611.122` | PASS all |
| `house_6_knaut_rhuland` | `223.364 / 594.471` | `223.877 / 588.125` | `132.984 / 356.759` | PASS all |
| `house_7_lvg_living_room` | `219.374 / 612.858` | `110.876 / 330.797` | `125.754 / 350.761` | PASS all |

FPS/latency overlay observations across the 15 runs: `10–11 FPS` and
`10–18 ms` latency. `warehouse_2_wollschlager@1280x1080` was unusually fast
(`42.268 ms`) but valid and consistent with the metadata. The backend log
showed unrelated `/v1/models` 404 probes from a non-browser client while
per-run browser HTTP errors were `0`.

- **Local CPU browser smoke (Windows, not 4060/selected-path evidence)**:
  explicit V2 Small CPU depth fallback, local smoke checkpoint at 8 steps
  (`auto` → `ddim`), synthetic upload through the real UI; label
  `Generated region · 48% of view` with `8 steps · 3219.716 ms`, no console
  errors, layout checks pass at 1280×720/900/1080. This verifies UI plumbing
  only and is **not** evidence for the official consistency student, `steps=4`,
  `sampler=consistency`, DA3 CUDA, or 4060 performance.

## 7. Depth upgrade

### Benchmark and quality verdict (RTX 4060)

Source: team-owned synthetic `backend/uploads/sample_alt/source.png`
(`1,038,887` bytes, 1280×960 PNG, SHA256
`8d6c0240f4ce67b24938a0bda21d81f68d5d6d7602d722ebc3a78e27a212cb99`;
gitignored, never a personal photo). Post-install second-run benchmark, CUDA,
warmup 1, 3 runs; first-run cold `load_ms` values included weight
download/cache (`DA3-SMALL 204240.8`, `DA3-BASE 584728.0`, `DA3MONO-LARGE
114048.6`, `DA3METRIC-LARGE 165247.6 ms`). Clean second run:

| Model | `load_ms` | `median_ms` | `mean_ms` | Peak alloc / reserved (MB) | `depth_shape` | Raw range |
|---|---:|---:|---:|---|---|---|
| `depth-anything/Depth-Anything-V2-Small-hf` | 8602.0 | 121.8 | 124.56 | 244.0 / 366.0 | 960×1280 | -0.2328 to 5.9755 |
| `depth-anything/DA3-SMALL` | 5641.4 | 264.8 | 324.22 | 302.1 / 368.0 | 378×504 | 0.6337 to 1.1118 |
| `depth-anything/DA3-BASE` | 4066.7 | 165.8 | 172.48 | 924.5 / 1120.0 | 378×504 | 0.4568 to 1.2561 |
| `depth-anything/DA3MONO-LARGE` | 6751.2 | 133.2 | 138.44 | 2082.6 / 2286.0 | 378×504 | 0.4640 to 1.5825 |
| `depth-anything/DA3METRIC-LARGE` | 5999.4 | 122.6 | 126.97 | 2082.6 / 2286.0 | 378×504 | 1.6110 to 2.6678 |

Quality re-test on all 600 HM3D frames (10 episodes, scale-shift-aligned
metrics): V2 Small raw HF-pipeline depth was direction-inverted (`599/600`
negative slope, mean raw rho `-0.9300`; production `depth.npy` rho `-0.8725`,
near-quartile mean `0.7774` > far `0.1233`). After sign correction (`-raw`),
V2 Small's delta1/AbsRel stay `0.7726 / 0.2085`; corrected rho becomes `0.9300`
(aligned `0.9307`), slightly above DA3 raw rho `0.8860..0.9160`.
**`DA3METRIC-LARGE`** wins the aligned error metrics: delta1 `0.9437` vs
`0.7726`, AbsRel `0.0721` vs `0.2085`, better on `10/10` episodes, paired 95%
CIs excluding 0 (delta1 `+0.1711 [+0.1584, +0.1840]`, AbsRel `-0.1365
[-0.1490, -0.1246]`), frame wins `90.7%` / `93.0%`. GPU median latency
`122.6 ms` vs V2 `121.8 ms`, peak VRAM `2082.6 / 2286.0 MB`, fitting the 8 GB
4060.

**GO/NO-GO outcome:** GO for `depth-anything/DA3METRIC-LARGE` (Apache-2.0),
**GPU-only on RTX 4060 CUDA**, merged via PR #60 (`30ec572`). The licence
review cleared the Apache-2.0 candidate; NC/custom candidates (MoGe-2, Depth
Pro, UniDepth) remained research-only and were not adopted. Pinned tested
stack in `requirements/reconstruction.txt`: `torch==2.4.1+cu121`,
`transformers==4.57.6`, `depth-anything-3==0.1.1`, `addict==2.4.0`
(host Python `3.11.18`, `torchvision 0.19.1+cu121`). `depth-anything-3` was
installed after user approval; `addict` is required because
`depth_anything_3.api` imports it without declaring it.

### Production wiring, high-resolution uploads, fallback

- Defaults in `backend/app/config.py`: `depth_model_id=depth-anything/DA3METRIC-LARGE`,
  `depth_device=cuda`, `depth_target_long_side=1280`. DA3 `process_res` is
  rounded to a multiple of 14; target `1280` → `process_res=1288` → depth
  `966x1288`; target `1920` → `process_res=1932` → `1456x1932` with an 80%
  OOM step-down ladder to `504`. Probes: `1288` `664 ms`, peak reserved
  `4880 MB`; `1456` `922 ms`, `5688 MB`; `1932` `2796 ms`, `8472 MB` reserved
  vs `8188 MiB` nominal (borderline, handled by step-down).
- Pre-merge `POST /api/scenes` on CUDA: target `1280` HTTP `200`,
  `scene_ready=true`, depth `966x1288`, forward `1.603 s`, request total
  `24.957 s`; target `1920` HTTP `200`, depth `1456x1932`, forward `3.246 s`,
  request total `20.131 s`.
- Post-merge on `main` `d2f5be2`: target `1280` HTTP `200`, `scene_ready=true`,
  `depth_shape=966x1288`, `depth_process_res=1288`, finite `0..1`, normals
  decoded length `1.000015..1.001859`, forward `1.813 s`, request total
  `24.487 s`; target `1920` HTTP `200`, `depth_shape=1456x1932`,
  `depth_process_res=1932`, finite `0..1`, normals length
  `0.997367..1.002227`, forward `3.594 s`, request total `28.432 s`.
- Day 20 real upload on merged `main` returned frozen keys
  `['height', 'scene_id', 'warnings', 'width']` (exact shape unchanged),
  `scene_ready=true` with `37842` triangles, and wrote `source.png` `2,127,667`
  B, `depth.npy` `4,976,960` B, `depth.png` `101,751` B, `normals.png`
  `172,712` B, `scene/scene.json` `2,479` B. Server log showed DA3 inference at
  `torch.Size([1, 3, 966, 1288])`.
- **Fallback:** V2 Small remains the explicit-config fallback after its sign
  fix (`WORLDFORGE_DEPTH_MODEL_ID=depth-anything/Depth-Anything-V2-Small-hf`,
  `WORLDFORGE_DEPTH_DEVICE=cpu`); post-merge production V2 check on
  `ep_1001/000000` saved `depth.npy` shape `128x128`, rho vs GT `+0.871402`,
  fitted slope `+0.332967`, near-quartile mean `0.223265` < far `0.875746`.
  DA3 load/inference failures return `503` with no silent model/sign takeover;
  **DA3 CPU fallback is out of scope** and no CPU-fallback claim is made for
  DA3.

## 8. Verification

### Final local gate (30 Dec 2026, Windows CPU host, branch synced to `main` `ad84538`)

This is the final verification run for this report; the code tree on `ad84538`
is identical to the gated `fd717d9` tree (PRs #73/#74 changed docs only), and
the docs-only report/README edits do not change code. Real output:

```text
$ .venv/Scripts/ruff.exe check backend reconstruction models scripts dataset training
All checks passed!
ruff_exit=0

$ .venv/Scripts/python.exe -m pytest -q
372 passed, 2 skipped, 2 warnings in 242.48s (0:04:02)
pytest_exit=0

$ cd frontend && npm test -- --run
Test Files  12 passed (12)
Tests       184 passed (184)
Duration  43.45s

$ npm run build
dist/index.html                        0.60 kB │ gzip:   0.36 kB
dist/assets/index-fc6NO5xF.css         9.64 kB │ gzip:   2.71 kB
dist/assets/index-BsIaE32y.js        241.86 kB │ gzip:  75.74 kB
dist/assets/SceneViewer-BR06fue0.js  617.77 kB │ gzip: 154.42 kB
✓ built in 1.15s
frontend_build_exit=0

$ npx tsc --noEmit
tsc_exit=0

$ .venv/Scripts/python.exe -m scripts.check_week1 --full
CHECK               | STATUS | DETAIL
layout:backend      | PASS   | 4 files
layout:dataset      | PASS   | 4 files
layout:models       | PASS   | 3 files
layout:training     | PASS   | 3 files
layout:frontend     | PASS   | 3 files
layout:scripts      | PASS   | 3 files
layout:requirements | PASS   | 2 files
network:health      | PASS   | 200 status=ok
network:video       | PASS   | 10 frames 640x480 10.7fps
network:action      | PASS   | seq=1 accepted=True
network:frontend    | PASS   | frontend\dist\index.html
data:manifest       | PASS   | valid
data:episodes       | PASS   | 2 episode(s) on disk with >=60 frames
data:latents        | PASS   | ep_0001.npz (60, 4, 16, 16)

14 passed, 0 failed
check_week1_exit=0

$ .venv/Scripts/python.exe -m scripts.check_actions
PASS: acks=100 accepted=100 p50=2.93ms p95=5.26ms max=6.66ms
check_actions_exit=0
```

Warnings: the two pytest warnings are the existing unknown `integration` mark
entries in `models/vae/tests/test_cogvideo.py` and `test_sdvae.py`; the build
warning is the pre-existing `SceneViewer` chunk over 500 kB. No failures.

### RTX 4060 verification recorded on merged `main`

- Day 20 full regression: `python -m dataset.validate --manifest
  dataset/raw/hm3d/manifest.json --root dataset/raw/hm3d` → `OK: 30 episode(s),
  1800 frame(s)`; `python -m pytest backend/tests models/dit/tests
  models/vae/tests training/tests -q` → `294 passed, 2 skipped, 3 warnings in
  34.60s`, exit 0.
- Day 19 post-PR #68 re-verification: `pytest backend/tests models/dit/tests -q`
  → `243 passed, 1 warning in 44.97s`; `ruff check backend reconstruction` →
  `All checks passed!`; paired config accepted `steps=4, sampler=auto →
  consistency`; mis-paired student+8 and teacher+4 raise
  `RefinementPairingError`.
- Day 18 PR #64 review-fix checks: `models/dit/tests` `46 passed in 25.17s`;
  `backend/tests models/dit/tests` `229 passed, 1 warning in 25.97s`;
  `ruff check models backend/app backend/tests` clean.
- Checkpoint reload: official student `reload_exact_match=True`,
  action-swap max/mean abs diff `0.156218` / `0.038561`; teacher
  `exact_match=True`, action-swap max/mean abs diff `0.160766` / `0.043111`.
- CI on `main` `ad84538`: GitHub check runs `Python 3.11`, `Frontend`, and
  `Detect frontend` all `success`.

### Day 21 member documentation verification (30 Dec 2026)

Recorded in the merged PR bodies and `EVALUATION.md`; not re-run on this host:

- PR #73 (Omkarnadh, `frontend/README.md` only): `npm test -- --run` 12 test
  files / 184 tests passed; `npm run lint`, `npm run build`, and
  `npx tsc --noEmit` passed; `git diff --check` clean; no frontend source or
  test files changed.
- PR #74 (Bhargav, `docs/week3/EVALUATION.md` only): `python -m pytest
  dataset/tests -q` → `78 passed in 2.42s`; `ruff check dataset scripts` →
  `All checks passed!`; `dataset.validate` → `OK: 30 episode(s), 1800 frame(s)`
  and `OK: 2 episode(s), 120 frame(s)`; no forbidden paths tracked; no GPU
  measurement re-taken.

### Artifact audit and docs hygiene

Final audit on this tree:

```text
$ git ls-files | grep -iE 'backend/uploads|dataset/raw/hm3d|dataset/processed/latents|models/checkpoints|weights|docs/team|\.hermes|\.env$|\.pt$|\.pth$|\.ckpt$|\.npz$'
(empty; exit 1 from grep because there are no matches)

$ git ls-files dataset/raw/hm3d dataset/processed/latents models/checkpoints backend/uploads weights
(empty)

$ git status --short
 M README.md
?? docs/week3/REPORT.md
```

Tracked file count is 322 files; no uploads, HM3D frames/depth, latents,
checkpoints, weights, `.env` files, or internal team docs are tracked. All
scratch logs, JSON, screenshots, checkpoints, and training artifacts remain
local and gitignored. Tracked docs contain no personal/absolute local paths and
no internal-folder or external file-hosting links.

## 9. Known limitations

- **Scope/claims:** no physics, object-state persistence, or
  robotics-simulator validity is claimed; the renderer geometry controls
  camera motion and the DiT refines unobserved hole pixels only; synthesized
  pixels carry generated labels and are not ground truth. `PICK_OBJECT` is an
  imagined action label only (0 HM3D navigation labels).
- **Production hole quality:** production-style ~50% hole SSIM is negative for
  every path (4-step student `-0.058434` vs 8-step teacher `-0.079321`; 4-step
  DDIM `-0.110008`; 3-step student `-0.157345`); there is no real-hole ground
  truth. Live/browser acceptance verifies labels, metadata, observed-region
  preservation, and harness behavior, not perceptual quality of generated
  holes.
- **Held-out evaluation set:** the recorded minival held-out subset (`val`,
  9 episodes / 504 windows, `ep_1022`–`ep_1030`) is not the official HM3D
  `val` split, which was not downloaded; production-style check uses 9 held-out
  samples; no claim of broad generalization.
- **Training convergence:** teacher (5,000 steps) and student (2,000 steps) are
  finite-budget runs, not full convergence; final losses across different
  schedule grids are not comparable.
- **Few-step selection:** 3-step consistency was officially evaluated and is
  not selected; 1–2-step consistency and 4/3/2-step DDIM failed the quality
  gate; student at `steps=8` is unmeasured; teacher at `steps=4` fails the
  quality gate and is rejected by the guard; mis-paired settings are not
  quality/latency-measured. 3-step rollout (30/100-step) was not measured.
- **Latency:** 4060 timings are noisy across runs; honest total median speedup
  is ~1.15–1.4×, not 2× (refine loop ~1.6–1.8×). Turn-step refinement is
  ~100–115 ms median plus rendering/queueing, so it is not a guaranteed
  100 ms / 10 FPS action loop; the browser stream itself runs at 10 FPS. Live
  turn-probe `refine_ms` is a cold first turn, not steady-state latency. VAE
  encode/decode and the CPU splat renderer bound the end-to-end step.
- **Rollouts:** ground-truth metrics are valid only while grounded; H=100 has
  44 unsupervised `repeat_last` steps; no object-permanence claim is made from
  open-loop latents; rollouts beyond H=100 and per-episode breakdowns were not
  measured/printed. H=100 is mixed against the archived `n4` checkpoint
  (higher latent MSE and lower full PSNR, lower drift and higher full SSIM).
- **Browser:** validated browser is headless Chrome 159 (Playwright), not a
  headed interactive manual session; non-Chromium, mobile/touch, and
  perceptual quality of generated holes in the browser were not measured.
  Manual visual QC covered only the three PR #69 captures; the Day 20 15-run
  matrix was automated-only; the Day 18 capture did not record its viewport.
  Every Day 20 upload returned the ~65° FOV-assumed warning. Steady-state live
  end-to-end action RTT in the browser was not measured.
- **Depth:** production DA3METRIC-LARGE is GPU-only on RTX 4060 CUDA; DA3 CPU
  fallback is out of scope; V2 Small is fallback only via explicit config after
  its sign fix; DA3 failures return 503 with no silent takeover. Daily DA3
  inference peak reserved memory at `process_res=1932` is `8472 MB` vs
  `8188 MiB` nominal, so high-resolution targets rely on OOM step-down.
- **Checkpoint handoff (open):** `dit_hm3d.pt` and `dit_hm3d_cd.pt` stay local
  and gitignored and are never committed; the tracked training script plus
  recorded SHA256/metadata is the reproduce path; distribution/sharing is an
  open lead decision.
- **Deferred Week 4 / out of scope:** 3D causal VAE and video input were not
  started (2D framewise SD VAE latent `(4, 16, 16)` retained); no headless
  agent API, GT-vs-imagined comparison view, UI redesign, multi-photo pose,
  house-scale scene, or long-run drift/public benchmark claim.
## 10. Not measured

- Official HM3D `val` split (not downloaded); all held-out numbers use the
  recorded minival subset `ep_1022`–`ep_1030`.
- Real rendered-hole ground-truth quality (no ground truth exists for real
  disocclusion holes); perceptual quality of generated holes in the browser.
- Student at non-paired settings such as `steps=8`; teacher at `steps=4`
  (rejected by the quality gate); any quality/latency for mis-paired configs
  (rejected by `RefinementPairingError`).
- 3-step consistency rollout at H=30/100; rollouts beyond H=100; per-episode
  rollout breakdown; 1–2-step consistency and 4/3/2-step DDIM beyond the
  recorded gate failures.
- CPU fallback gate (out of scope; repo tests use tiny CPU synthetic models);
  DA3 CPU deployment; DA3 depth benchmark was not re-run on Day 20 because the
  selected model/code (PR #60) was unchanged.
- A live headed (manual interactive) browser session; non-Chromium browsers;
  mobile/touch; steady-state live end-to-end action RTT in the browser (the
  warm production-wired `HoleRefiner` benchmark is the latency evidence).
- Checkpoint distribution/handoff; 3D causal VAE/video input; multi-photo pose
  estimation; house-scale reconstruction; long-run object-permanence metrics;
  `pip install --dry-run` transcript for the Week 3 requirements pins.

## 11. Reproduce

Local gate (backend running on port 8000, frontend built):

```bash
python -m pytest -q
ruff check backend reconstruction models scripts dataset training
cd frontend && npm test -- --run && npm run build && npx tsc --noEmit && cd ..
python -m scripts.check_week1 --full
python -m scripts.check_actions
git ls-files | grep -iE 'backend/uploads|dataset/raw/hm3d|dataset/processed/latents|models/checkpoints|weights|docs/team|\.hermes|\.env$|\.pt$|\.pth$|\.ckpt$|\.npz$'
```

RTX 4060 / CUDA checks (WSL2 `worldforge311`, local gitignored checkpoints
and data; from the team runbook):

```bash
python -m models.dit.train_consistency \
  --device cuda --steps 2000 --batch-size 32 --lr 3e-5 --seed 42 \
  --n-timesteps 3 --ema-decay 0.995 --sigma-data 0.7 --log-every 100 \
  --out-dir models/checkpoints --checkpoint-name dit_hm3d_cd.pt

python -m models.dit.eval_hm3d \
  --checkpoint models/checkpoints/dit_hm3d_cd.pt \
  --split val --batch-size 16 --eval-refine-samples 9 \
  --steps 4 --device cuda --seed 42

python -m models.dit.eval_hm3d \
  --checkpoint models/checkpoints/dit_hm3d.pt \
  --split val --batch-size 16 --eval-refine-samples 9 \
  --steps 8 --device cuda --seed 42

python -m models.dit.rollout_eval \
  --checkpoint models/checkpoints/dit_hm3d_cd.pt \
  --rollout-horizons 30 100 --split val --steps 4 --device cuda --seed 42

python -m models.dit.rollout_eval \
  --checkpoint models/checkpoints/dit_hm3d.pt \
  --rollout-horizons 30 100 --split val --steps 8 --device cuda --seed 42

python -m reconstruction.benchmark_depth \
  --scene-dir backend/uploads/sample_alt --device cuda --runs 3 --warmup 1 \
  --models depth-anything/Depth-Anything-V2-Small-hf \
    depth-anything/DA3-SMALL depth-anything/DA3-BASE \
    depth-anything/DA3MONO-LARGE depth-anything/DA3METRIC-LARGE
```

Paired backend environment for the selected path:

```bash
WORLDFORGE_DIT_CHECKPOINT=models/checkpoints/dit_hm3d_cd.pt
WORLDFORGE_NUM_INFERENCE_STEPS=4
WORLDFORGE_HISTORY_NOISE_STD=0.0
WORLDFORGE_REFINEMENT_SAMPLER=auto
```

Full measured logs, including the Day 15–21 command transcripts, browser
metadata excerpts, and depth re-test outputs, are in
[`EVALUATION.md`](EVALUATION.md).

## 12. Claims discipline

The renderer geometry controls camera motion; the DiT refines unobserved hole
pixels only and never generates the world alone. Generated regions are
labelled synthesized, not ground truth. No physics, object-state persistence,
or robotics-simulator validity is claimed, and no object-permanence claim is
made from open-loop rollouts. The 3D causal VAE/video path was not started.
CPU smoke output is never presented as selected-path, CUDA, or 4060 evidence;
automated browser checks are reported as automated, and manual visual QC is
claimed only for the three PR #69 captures. Every number above is taken from
the committed evidence log or the final gate output in §8; where a metric was
not measured, it is listed in §10 rather than inferred.
