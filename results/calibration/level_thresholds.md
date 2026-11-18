## REJECTED: AI say threshold per level by matched eagerness (QD validation only)

**Negative result, not the current design.** Computed for the EARLIER level models: easy = `cnn_28_aug_n26`, normal = `cnn_28_aug_n70`, hard = `cnn_28_aug` (the rejected QD-accuracy-band choice), not the current `airdraw/game/difficulty.py` levels. Rejected because on the air replay (`results/calibration/levels_say_rule_matched.md`) easy says about 3.7 wrong words per drawing and both weak levels blurt words early and are never silent. Final design: 0.95 x 3 for every level, levels = other rungs (`results/training/learning_curve.md`).

QD validation split (n = 30000, `cache_28.npz` split 1, torch forward as `scripts/eval/eval_levels.py`). The air TEST set is not read.

**Rule:** coverage(t) = share of validation images with max p >= t. Target c* = coverage of hard (`cnn_28_aug`) at 0.95 = **74.7%**. A level's threshold = the LARGEST t on the grid 0.01..0.99 (2 decimals) with coverage(t) >= c* (= the exact quantile t_exact rounded DOWN to 2 decimals), so no level speaks less often than hard on finished validation images. Hard keeps 0.95. lock_frames 3 and delay 0 for every level. Reference rows: the same rule at coverage targets 50.0% and 60.0%.

| rule | level | model | QD val top-1 | coverage at 0.95 | t_exact | **threshold** | coverage at threshold | selective accuracy [95% CI] |
|---|---|---|---|---|---|---|---|---|
| matched (74.7%) | easy | `cnn_28_aug_n26` | 50.9% | 0.0% | 0.2109 | **0.21** | 74.9% (22470) | 59.8% [59.2%, 60.5%] |
| matched (74.7%) | normal | `cnn_28_aug_n70` | 77.3% | 26.0% | 0.5136 | **0.51** | 75.0% (22491) | 89.1% [88.6%, 89.5%] |
| matched (74.7%) | hard | `cnn_28_aug` | 93.0% | 74.7% | 0.9500 | **0.95** | 74.7% (22403) | 99.5% [99.4%, 99.6%] |
| ref50 (50.0%) | easy | `cnn_28_aug_n26` | 50.9% | 0.0% | 0.3083 | **0.30** | 51.8% (15554) | 69.2% [68.5%, 70.0%] |
| ref50 (50.0%) | normal | `cnn_28_aug_n70` | 77.3% | 26.0% | 0.7871 | **0.78** | 50.8% (15236) | 96.9% [96.6%, 97.2%] |
| ref50 (50.0%) | hard | `cnn_28_aug` | 93.0% | 74.7% | 0.9983 | **0.99** | 63.1% (18931) | 99.8% [99.8%, 99.9%] |
| ref60 (60.0%) | easy | `cnn_28_aug_n26` | 50.9% | 0.0% | 0.2664 | **0.26** | 61.5% (18462) | 64.8% [64.1%, 65.5%] |
| ref60 (60.0%) | normal | `cnn_28_aug_n70` | 77.3% | 26.0% | 0.6782 | **0.67** | 60.8% (18234) | 94.1% [93.8%, 94.5%] |
| ref60 (60.0%) | hard | `cnn_28_aug` | 93.0% | 74.7% | 0.9935 | **0.99** | 63.1% (18931) | 99.8% [99.8%, 99.9%] |

Sanity: hard at its own coverage 74.7% gives back 0.95 by the grid rule: PASS.

The hard reference rows hit the top of the grid (0.99) and so cover more than their target: they are listed for completeness only, hard keeps 0.95.

Reading: matched coverage means each level tries to speak about as often as hard on finished drawings; the selective accuracy column is how often that speech is right on validation, so the levels differ in wrong words and missed targets rather than in silence. Validation images are finished QD drawings: live the say rule runs on every prefix (3 consecutive classifications), see `results/calibration/levels_say_rule_matched.md` for the air replay (report only).
