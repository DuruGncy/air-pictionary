## Learning curve: augmented CNN vs train images per class (AI difficulty levels)

Same model, augmentation (configs/augment.json, p = 1), seed, batch 256, AdamW + OneCycle, 10 epochs and early-stopping rule as `cnn_28_aug.pt`; the only change is `--train-per-class N` (first N TRAIN images per class in cache order). Validation (30000) and QD test (30000) are the FULL splits. The batch size is fixed, so a small N also means few optimizer steps: that is part of 'trained less'. Air = frozen TEST set data/air (n = 90, no filter, preprocessing as eval_air.py), report only; Wilson 95% CIs.

| level | N / class | train images | steps (run / to best) | train s | QD val top-1 | QD val share at p >= 0.95 | QD val accuracy at p >= 0.95 [95% CI] | QD test top-1 | QD test top-3 | air top-1 [95% CI] | air top-3 [95% CI] | air mean p(true) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|  | 5 | 150 | 10 / 10 | 133 | 13.2% | 0.0% (0) | - | 13.2% | 22.7% | 16.7% [10.4%, 25.7%] | 27.8% [19.6%, 37.8%] | 0.041 |
|  | 10 | 300 | 20 / 20 | 138 | 11.8% | 0.0% (0) | - | 11.7% | 44.8% | 14.4% [8.6%, 23.2%] | 45.6% [35.7%, 55.8%] | 0.076 |
|  | 20 | 600 | 30 / 30 | 148 | 43.0% | 0.0% (0) | - | 42.8% | 71.7% | 41.1% [31.5%, 51.4%] | 72.2% [62.2%, 80.4%] | 0.201 |
|  | 25 | 750 | 30 / 30 | 139 | 47.1% | 0.0% (0) | - | 46.8% | 75.5% | 51.1% [41.0%, 61.2%] | 75.6% [65.8%, 83.3%] | 0.244 |
|  | 26 | 780 | 40 / 40 | 139 | 50.9% | 0.0% (7) | 100.0% [64.6%, 100.0%] | 50.6% | 74.3% | 51.1% [41.0%, 61.2%] | 71.1% [61.0%, 79.5%] | 0.268 |
|  | 28 | 840 | 40 / 40 | 142 | 61.1% | 1.0% (294) | 100.0% [98.7%, 100.0%] | 60.8% | 80.9% | 58.9% [48.6%, 68.5%] | 80.0% [70.6%, 87.0%] | 0.365 |
|  | 30 | 900 | 40 / 40 | 137 | 65.2% | 1.6% (469) | 100.0% [99.2%, 100.0%] | 65.1% | 84.0% | 57.8% [47.5%, 67.5%] | 80.0% [70.6%, 87.0%] | 0.398 |
|  | 40 | 1200 | 50 / 50 | 152 | 70.5% | 9.3% (2805) | 99.6% [99.3%, 99.8%] | 70.4% | 87.4% | 68.9% [58.7%, 77.5%] | 85.6% [76.8%, 91.4%] | 0.495 |
|  | 50 | 1500 | 60 / 60 | 146 | 73.3% | 16.9% (5067) | 99.6% [99.3%, 99.7%] | 73.3% | 89.4% | 70.0% [59.9%, 78.5%] | 92.2% [84.8%, 96.2%] | 0.555 |
|  | 70 | 2100 | 90 / 90 | 156 | 77.3% | 26.0% (7809) | 99.7% [99.5%, 99.8%] | 77.3% | 91.2% | 73.3% [63.4%, 81.4%] | 91.1% [83.4%, 95.4%] | 0.619 |
| **easy** | 100 | 3000 | 120 / 120 | 159 | 80.7% | 35.5% (10663) | 99.4% [99.2%, 99.5%] | 80.3% | 93.0% | 80.0% [70.6%, 87.0%] | 92.2% [84.8%, 96.2%] | 0.682 |
| **normal** | 300 | 9000 | 360 / 360 | 235 | 86.2% | 53.0% (15901) | 99.4% [99.2%, 99.5%] | 86.1% | 95.8% | 85.6% [76.8%, 91.4%] | 97.8% [92.3%, 99.4%] | 0.790 |
|  | 1000 | 30000 | 1180 / 1180 | 425 | 90.3% | 66.0% (19812) | 99.4% [99.3%, 99.5%] | 90.3% | 98.0% | 91.1% [83.4%, 95.4%] | 100.0% [95.9%, 100.0%] | 0.854 |
| **hard** | 6000 | 180000 | 7040 / 7040 | 2087 | 93.0% | 74.7% (22403) | 99.5% [99.4%, 99.6%] | 93.0% | 98.9% | 95.6% [89.1%, 98.3%] | 97.8% [92.3%, 99.4%] | 0.908 |

**Level rule (QD VALIDATION only; air test never used to choose):** the say rule is the SAME for every level (top-1 at p >= 0.95 for 3 consecutive classifications, no delay); the levels differ only in training data. c(N) = share of validation images with max p >= 0.95 ('sure enough to speak'). hard = `cnn_28_aug.pt` (all 6000 per class), c = 74.7%. easy = the rung whose c is closest to half of hard's (37.3%); normal = the rung whose c is closest to halfway between easy's target and hard (56.0%); ties go to the smaller N.

- easy: `cnn_28_aug_n100` (N = 100/class), c = 35.5% vs target 37.3% (QD val top-1 80.7%) -> `models/cnn_28_easy.pt`
- normal: `cnn_28_aug_n300` (N = 300/class), c = 53.0% vs target 56.0% (QD val top-1 86.2%) -> `models/cnn_28_normal.pt`
- hard: `cnn_28_aug` (N = 6000/class), c = 74.7%, QD val top-1 93.0%; reproduces 93.0% QD test and 86/90 air.

**Rejected earlier choices** (kept as documented negative results):

1. Levels by QD val top-1 bands (easy = closest to 50-60% -> N = 26, normal = closest to 75-80% -> N = 70) at the fixed 0.95 x 3 rule: those models are almost never sure enough (c = 0.0% / 26.0%), so on the air replay easy never says a word and normal is silent on 60% of the drawings (rows N = 26 / 70 in `results/calibration/levels_say_rule.md`).
2. 'Matched eagerness' on those same N = 26 / 70 models: a per-level threshold (0.21 / 0.51 / 0.95) so every level covers about as much validation as hard at 0.95 (`results/calibration/level_thresholds.md`): on the air replay easy says 3.73 wrong words per drawing and normal 2.49, both blurt words early and are never silent (`results/calibration/levels_say_rule_matched.md`).

Train seconds are wall time on this laptop's CPU (16 logical cores, 8 DataLoader workers) and include the per-epoch validation pass over the full 30000-image split, which dominates for small N.

**Small-N regime:** with batch 256 fixed, a rung below ~N = 100 gets only ceil(30 N / 256) optimizer steps per epoch (N = 5: 1, N = 25: 3, N = 26: 4), and its val accuracy is still climbing at epoch 10. Accuracy there tracks the step count as much as the data (N = 10 is not better than N = 5; N = 25 -> 26 adds one step per epoch and about 4 pp), so neighbouring small rungs are noisy and not a smooth curve; one seed per rung, no repeats.
