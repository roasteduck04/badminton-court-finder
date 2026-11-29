# CourtVisionNet: status and plan (2026-11-30)

Draft for approval. Nothing in here has been built yet.

## 1. Status

### What is built (branch `overhaul/review-2026-10-31`, 5 commits ahead of `main`, 434 tests pass)
- **Model:** ResNet-50 + FPN, 7-channel input, heatmap keypoints (DARK), line-segmentation head, visibility head, MAGSAC homography.
- **Training:** format-v2 checkpoints with exact resume, canonical labels, symmetric (rot180) loss.
- **Evaluation:** leak-free group splits (`data/colab_data_v2`), bootstrap CIs, breakdowns by group, keypoint and number of visible points.
- **Baselines and data tools:** nearest-neighbour baseline, Blender generator with per-image auto-FOV, browser annotator with suggestion review, RunPod/lab driver.
- **Last commit (4d50de4, 2026-11-06):** `CourtPredictor` relabels its output canonically before the fit, and model selection uses canonical PCK. This came *after* the lab runs below.

### Latest numbers (lab RTX 5090, 2026-11-06, `lab_in/cvn_runs.tgz`; baseline config, 3 seeds)
PCK@10px is at the 640-px long side. "sym" = best of the 4 court symmetries, so it ignores labeling errors.

| split | model | PCK@10px | sym PCK@10px | median err (px) | court-plane err median | court IoU | H success |
|---|---|---|---|---|---|---|---|
| test_real (103 imgs, 7 groups) | seed 0 | 77.5 | 94.1 | 2.19 | 0.18 m | 92.5 | 98.1 |
| | seed 1 | **16.6** | 89.4 | 243 | 8.3 m | 89.5 | 98.1 |
| | seed 2 | 75.0 | 90.0 | 2.59 | 0.20 m | 90.4 | 98.1 |
| | mean ± sd | 56.3 ± 34.5 | 91.1 | | | | |
| | NN label copy | 0.0 | 0.1 | 351 | 14.3 m | 42.7 | – |
| | classical (B2 branch, 2026-11-01, older split) | 37.9 | 46.7 | | | | |
| test_roboflow (46 imgs, 2 broadcast events) | seed 0 / 2 | 100 / 100 | 100 / 100 | 0.84 / 1.04 | 3 cm | 99.6 | 100 |
| | seed 1 | **0.0** | 100 | 346 | | 99.5 | 100 |
| | NN label copy | 1.0 | 1.0 | 29.9 | 1.2 m | 78.7 | – |
| | classical (B2) | 73.9 (98.1 without threshold) | | | | | |

How to read this:
- **Seed 1 is not a bad model.** It output the rot180 labeling for every image: 89–100% sym PCK, ~0% strict PCK. Its best val PCK was 0.21, so the old selection rule picked a poor epoch too. Commit 4d50de4 fixes both, but these numbers were produced before it. **The three checkpoints must be re-evaluated on the lab PC with current code** before any number is quoted.
- **Where the strict-vs-sym gap comes from (seed 0):** almost all of it is one group, `session_20260815_2015` (40% strict vs 92% sym). The far baseline points K0/K1 are labeled the wrong way round there. The canonical relabel should remove most of this.
- **Remaining errors:** images with only 8–14 visible GT points (52% PCK; partial views) and the per-group spread.
- **test_roboflow is solved**, by the model and by pure geometry (classical 98%). Broadcast views prove nothing for the paper.
- **test_real is weak evidence:** 94 of its 103 images come from 2 sessions in one hall. A diverse test set (A2) is still the biggest gap.

### Half-done work
| branch | content | state |
|---|---|---|
| `feat/line-aware-refinement` | C1 line-aware homography refinement + C2 multi-hypothesis verification, `--line-refine` in evaluate, 455-line test file | Validated on GT-derived/synthetic input (about half the H error). Only smoke-tested on the legacy Run-7 checkpoint. Contains 4d50de4; merges cleanly. |
| `classical-baseline` | B2 Farin/MonoTrack line-fitting detector + doc + tests | Results on the 2026-11-01 split. Does not contain 4d50de4; merges cleanly. |
| `claude/jolly-margulis-3f8ab7`, `claude/kind-margulis-115b6a` | old worktree branches | To check; probably stale |
| `main` | Run-7 era (Aug) | 103 files behind |

Not done from the improvement plan: A2 diverse test set, A3 CourtKeyNet data check, A4 view-type breakdown, C3–C5, all of D, E2–E4.

### Annotation state
- **Labelled:** 294 hand-labelled images with points (313 annotation files, 5,111 points). CLAUDE.md still says 116.
- **Machine suggestions:** all 80 in `annotations_suggested/` have been reviewed.
- **Backlog:** 1 image in `data/images/` has no annotation; `data/scraped/` is empty.
- **Dataset build** (`colab_data_v2`): train has 147 manual, 686 Roboflow and 3,991 Blender images; val 62; test_real 103; test_roboflow 46.
- **Coverage:** about 9 distinct real scenes. Nothing labelled yet from new halls, adjacent-court views or the BadmintonVR cameras.

## 2. Plan by version

### v1.0: trustworthy baseline (no new model code; about 1 day of my work plus 1 lab session)
1. **Merges** (each through a PR into `overhaul/review-2026-10-31`, run tests after each):
   - `classical-baseline` first. It is independent; re-run its numbers on the current split.
   - then `feat/line-aware-refinement`.
   - then open a PR `overhaul/review-2026-10-31` → `main`.
   - The `claude/*` branches: inspect them, and if they are stale, list them for you to delete (I won't delete branches).
2. **Lab, re-evaluate:** the 3 existing checkpoints with current code: canonical relabel, line-refine on and off, classical baseline, NN. Train nothing new until those numbers are in.
3. **Docs:** fix CLAUDE.md's stale counts and add a `results/` summary table.

Lab commands. The first line is my guess, since the lab repo path is not recorded; tell me the real one:
```text
cd ~/cvn/badminton-court-finder && git fetch && git checkout overhaul/review-2026-10-31 && git pull
for s in 0 1 2; do for sp in test_real test_roboflow; do
  python -m src.evaluation.evaluate --checkpoint ~/cvn/runs/baseline_s$s/best_model.pt --manifest ~/cvn/colab_data_v2/manifest.json --split $sp --out ~/cvn/reeval/baseline_s${s}_$sp.json
  python -m src.evaluation.evaluate --checkpoint ~/cvn/runs/baseline_s$s/best_model.pt --manifest ~/cvn/colab_data_v2/manifest.json --split $sp --no-line-refine --out ~/cvn/reeval/baseline_s${s}_${sp}_nolr.json
done; done
cd ~/cvn && tar czf cvn_reeval.tgz reeval
```

### v1.1: BadmintonVR link (symposium deliverable)
**Key fact:** BadmintonVR's 30 floor points (`data/calib/court_geometry.json`) are exactly CVN's 6×5 grid. They match one-to-one:
- rows: baseline, long service, short service on each half;
- columns: doubles, singles and centre lines;
- the world map is `X = y − 3.05`, `Z = x − 6.70`.

**The one real difficulty is the rot180 ambiguity.** CVN's canonical labels fix the mirror but not which end is "near". BadmintonVR needs one shared world frame across cameras: front cameras sit at +Z, back cameras at −Z. Hand clicks have already got this wrong at least 4 times: `backleft_cam`, `backright_cam`, `frontleft_cam` and `frontright_21` have camera centres on the wrong side.

1. **Test set from BadmintonVR (in this repo):** `scripts/bvr_to_cvn.py` converts each `data/calib/<view>_cam.json` + `frames/<view>.jpg` into a CVN annotation, as a test-only split `test_bvr`.
   - **Points:** the hand clicks, plus the solved camera's projection of the unclicked points (marked `suggested`).
   - **Size:** about 25 views across 6 camera positions, including 0.5× ultra-wide (95° FOV) and 4K portrait. One group per camera position.
   - **Hygiene:** no images are committed; the manifest only stores hashes.
2. **Adapter (new file only, in BadmintonVR):** `tools/court_autocalib.py`.
   - **Detector:** loads `CourtPredictor` from the sibling repo (path and checkpoint in a config entry; no copy of the model code) and runs it on the calibration frame.
   - **Point names:** maps K-index → point name, drops low-visibility points.
   - **rot180 choice**, in this order: (a) the camera centre of the previous calibration of that view, (b) a view-name hint (`back*` → −Z, `front*` → +Z), (c) otherwise both candidates come back for the user to pick.
   - **Camera solve:** existing `multiview.solve_camera(...)` (auto-FOV PnP; net line optional), so the result has the same shape as `/calib/api/calibrate`.
   - **CLI:** `--dry-run` compares the result with the hand calibration: rotation Δ°, camera-centre Δ cm, FOV Δ, reprojection px of the hand clicks.
   - **Saving:** writing a `_cam.json` goes through the existing archive-then-save path.
3. **Page hook:** an "Auto points" button in `calib.js` fills the detector's points as *suggestions* (the existing dashed-ring review flow); the user accepts or moves them and then Saves as today. `calib.js` and `calib.py` belong to the live-rig session (uncommitted v0.9.2), so this step is a small hand-over to that session, not an edit from here.

### v1.2: following handheld drift
- **Tracking:** `court_autocalib.py track --view V` runs the detector on a live/clip frame every N s (default 2 s). K stays fixed from the initial calibration; it refits R, t only. A new pose is accepted only if:
  - line-refine F1 ≥ threshold;
  - the inlier count is ≥ 8;
  - the rot180 choice matches the previous pose (continuity, not canonical order).
- **Smoothing:** EMA plus a jump limit.
- **Output:** a runtime override `runs/<run>/calib_live/<view>.json` with a time series. It never overwrites `data/calib`. The live engine reading it is a later, opt-in change in BadmintonVR (again the live-rig session's files).
- **Adjacent courts:** when tracking, pick the court hypothesis closest to the previous pose (C2 multi-hypothesis already scores alternatives).

### How to test on BadmintonVR's camera views
1. **Static accuracy:** run `test_bvr` through `evaluate.py`: PCK, court-metre error, and per-view tables by position and lens.
2. **Calibration accuracy:** the adapter's `--dry-run` over all views against the hand calibrations. These measures are in camera terms, which is what BadmintonVR cares about.
   - **Targets:** centre < 10 cm, rotation < 0.5°, FOV < 1°.
   - **Rebuild check:** rebuild one offline clip with auto vs hand calibrations and compare the pose-accuracy session's metrics (floor height, player stature).
3. **Hard cases:**
   - Pi cameras `cam1`/`cam2`: hand RMS 44 / 16 px, FOV stuck at the search edge. Auto may beat the clicks here.
   - the 0.5× ultra-wide views: lens distortion, which motivates C4.
   - the 11-12 court footage: other courts in view, and recorded upside down.
4. **Drift:**
   - (a) Synthetic: take a static clip and apply a known smooth homography jitter + crop. Measure tracking error against the known truth.
   - (b) Real: you record about 1 min of handheld phone video at the lab court. I compare against hand-clicked frames at a few timestamps.

### v2.0: paper track (beat CourtKeyNet on phone angles, partial views, adjacent courts)
1. **A2 diverse test set** (blocking for the paper): 150–300 frames from 20+ unseen halls.
   - **Tags per image:** view type (end-on, side, high, phone-low), visible fraction, adjacent courts yes/no, lens.
   - **Splits:** `test_diverse` plus `test_bvr`. I can pre-label with the model so you only review in the annotator.
2. **CourtKeyNet comparison (A3):**
   - our 4 outer corners on their dataset;
   - their model on our `test_diverse`, if weights are public (to check);
   - a table broken down by our tags. The claim is about the phone, partial and adjacent rows, not broadcast.
3. **Data:**
   - Blender: adjacent courts side by side, crops for partial views, community-hall lighting (E3);
   - occlusion copy-paste (D4);
   - **BadmintonVR footage as cheap labels:** static, calibrated cameras give labels for every frame, with players as natural occluders. Group by hall so it never leaks into the test sets.
4. **Model:**
   - C3 uncertainty-weighted fit;
   - C4 k1 distortion inside line-refine (ultra-wide);
   - D3 line-heatmap head;
   - backbone ablation: HRNet-W32 (D1) vs DINOv2 (D2).
   - Each change gets 3 seeds, with both test splits reported next to the NN and classical baselines.
5. **E2 semi-supervised** on unlabeled BadmintonVR and YouTube amateur video, if `test_diverse` shows a large cross-venue gap.

### v2.1: write-up
A4 metrics (IoU_whole, completeness, court-metre error, view-type breakdown), figures, dataset release notes.

## 3. Proposed order
v1.0 → v1.1 steps 1–2 (test set + adapter, both CPU work on the laptop) → v1.1 step 3 hand-over → v1.2. A2 labelling can start in parallel at any time. v2.0 training waits for the v1.0 re-evaluation.
