# Results so far

All numbers are on the leak-free `data/colab_data_v2` splits:
- `test_real`: 103 images, 7 groups.
- `test_roboflow`: 46 images, 2 broadcast events.

PCK@10px is at the 640-px long side. "sym" takes the best of the 4 court symmetries, so it ignores labeling errors. Each bracket gives the 95% bootstrap CI over images. The raw files live under `results/` (not tracked).

## Baseline model: lab RTX 5090, 2026-11-06 (needs re-evaluation)

- **Config:** `configs/baseline.json`, seeds 0/1/2.
- **Code:** evaluated with the code *before* 4d50de4, i.e. without canonical relabeling of predictions. Selection was on raw val PCK.
- **Seed 1:** it output the rot180 labeling everywhere, and its best val PCK was 0.21.
- **Status:** re-evaluate with current code before quoting any of these.

| split | seed | PCK@10px | sym PCK@10px | median err (px) | court-plane err median | court IoU | H success |
|---|---|---|---|---|---|---|---|
| test_real | 0 | 77.5 [70.3, 84.3] | 94.1 | 2.19 | 0.18 m | 92.5 | 98.1 |
| | 1 | 16.6 | 89.4 | 243 | 8.3 m | 89.5 | 98.1 |
| | 2 | 75.0 | 90.0 | 2.59 | 0.20 m | 90.4 | 98.1 |
| test_roboflow | 0 | 100 | 100 | 0.84 | 0.03 m | 99.7 | 100 |
| | 1 | 0.0 | 100 | 346 | 13.2 m | 99.5 | 100 |
| | 2 | 100 | 100 | 1.04 | 0.04 m | 99.5 | 100 |

## Baselines (current split)

| split | method | PCK@10px | sym PCK@10px | median err (px) | completeness | court IoU |
|---|---|---|---|---|---|---|
| test_real | nearest-neighbour label copy (2026-11-06) | 0.0 | 0.1 | 351 | n/a (no fit) | 42.7 |
| | classical B2, val threshold (2026-12-03) | 13.2 [7.3, 19.6] | 13.2 | – (> 50% missed) | 18.4 | 17.8 |
| | classical B2, every fit accepted (2026-12-03) | 17.9 [11.6, 25.3] | 17.9 | 377 | 99.0 | 32.2 |
| test_roboflow | nearest-neighbour label copy (2026-11-06) | 1.0 | 1.0 | 29.9 | n/a (no fit) | 78.7 |
| | classical B2, val threshold (2026-12-03) | 73.9 [60.9, 87.0] | 73.9 | 0.71 | 73.9 | 73.7 |
| | classical B2, every fit accepted (2026-12-03) | 98.1 [94.4, 100] | 98.1 | 0.55 | 100 | 99.2 |

How to read this:
- **Classical re-run on 2026-12-03 after review fixes:** labels from in-view points only (strict PCK now equals sym PCK), the +0.5 pixel-centre offset (about 1 px), and failed fits now count against completeness. Completeness = share of images with GT points that got a homography.
- **The classical baseline has dropped on test_real.** `docs/classical-baseline.md` reports 37.9 / 44.1% PCK@10, but that was on the 2026-11-01 split, which had 41 test_real images. The current split adds the harder phone sessions. Line fitting alone mostly fails there and its fits are accepted in only 18% of images at its val threshold.
- **Broadcast views are solved by geometry alone** (98%), so test_roboflow cannot separate methods.

## Pending

Lab re-evaluation of the three baseline checkpoints with current code: canonical relabel, line-aware refinement on (the default) and off (`--no-line-refine`).
