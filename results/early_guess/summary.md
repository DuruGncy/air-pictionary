## Day 5 early-guess comparison

Prefix = first ceil(f*N) raw points (drawing order), re-preprocessed by each model's live `classify()`; 20 steps of 5%. Air = frozen test set (n=90); QD = Quick, Draw! test split, 50/class (n=1500, seed 0). AUC = mean top-1 over the 20 fractions. f_stable 'never' = wrong at 100%. Lock = single-step game rule (top-1 = target and p >= 0.5). Confident wrong = top-1 wrong with p >= 0.5 at some prefix.

**Sanity check (air, f = 100%, points axis vs Day 4 filter none):**

- `cnn_28`: air top-1 at 100% = 83/90; Day 4 = 83/90; per-drawing top-1 mismatches 0; max |p(true) diff| 1.0e-05 -> PASS
- `cnn_28_aug`: air top-1 at 100% = 86/90; Day 4 = 86/90; per-drawing top-1 mismatches 0; max |p(true) diff| 0.0e+00 -> PASS
- `rnn_seq`: air top-1 at 100% = 61/90; Day 4 = 61/90; per-drawing top-1 mismatches 0; max |p(true) diff| 0.0e+00 -> PASS
- `rnn_seq_aug`: air top-1 at 100% = 76/90; Day 4 = 76/90; per-drawing top-1 mismatches 0; max |p(true) diff| 0.0e+00 -> PASS

**QD input path at f = 100%** (live `classify()` re-simplifies QD strokes; Day 2 rasters do not):

- `cnn_28`: top-1 Day 2 rasters 93.3% vs live path 93.3%; top-1 prediction agreement 99.5% (8/1500 differ)
- `cnn_28_aug`: top-1 Day 2 rasters 93.1% vs live path 93.0%; top-1 prediction agreement 99.5% (7/1500 differ)

**Air TEST, x = % of points (primary)**

| Model | n | AUC top-1 | Top-1 @25 / 50 / 75 / 100% | Top-3 @50% | Median f_first | Median f_stable | Mean f_stable (stable only) | Stably correct by 25 / 50 / 75% | Median f_lock | Locked by 50% | Confident wrong ever |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `cnn_28` | 90 | 0.523 | 20.0 / 51.1 / 80.0 / 92.2% | 71.1% | 43% | 57% | 53% (n=83) | 14 / 44 / 76% | 50% | 54% | 83/90 |
| `cnn_28_aug` | 90 | 0.528 | 16.7 / 51.1 / 81.1 / 95.6% | 73.3% | 43% | 55% | 54% (n=86) | 13 / 47 / 78% | 55% | 49% | 80/90 |
| `rnn_seq` | 90 | 0.369 | 12.2 / 34.4 / 54.4 / 67.8% | 62.2% | 55% | 80% | 61% (n=61) | 4 / 27 / 47% | 60% | 42% | 89/90 |
| `rnn_seq_aug` | 90 | 0.437 | 11.1 / 43.3 / 66.7 / 84.4% | 71.1% | 50% | 60% | 58% (n=76) | 8 / 38 / 66% | 55% | 46% | 86/90 |

**Quick, Draw! test, x = % of points**

| Model | n | AUC top-1 | Top-1 @25 / 50 / 75 / 100% | Top-3 @50% | Median f_first | Median f_stable | Mean f_stable (stable only) | Stably correct by 25 / 50 / 75% | Median f_lock | Locked by 50% | Confident wrong ever |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `cnn_28` | 1500 | 0.528 | 18.9 / 49.2 / 83.9 / 93.3% | 74.0% | 45% | 55% | 54% (n=1399) | 11 / 42 / 79% | 55% | 50% | 1295/1500 |
| `cnn_28_aug` | 1500 | 0.531 | 20.8 / 49.3 / 84.0 / 93.0% | 74.1% | 45% | 55% | 54% (n=1395) | 14 / 42 / 79% | 55% | 48% | 1253/1500 |
| `rnn_seq` | 1500 | 0.467 | 10.3 / 39.7 / 78.6 / 92.0% | 65.8% | 55% | 60% | 58% (n=1380) | 6 / 35 / 75% | 60% | 39% | 1304/1500 |
| `rnn_seq_aug` | 1500 | 0.461 | 11.5 / 39.9 / 79.3 / 90.5% | 65.2% | 55% | 60% | 58% (n=1357) | 7 / 35 / 76% | 60% | 37% | 1226/1500 |

**Air TEST, x = % of drawing time**

| Model | n | AUC top-1 | Top-1 @25 / 50 / 75 / 100% | Top-3 @50% | Median f_first | Median f_stable | Mean f_stable (stable only) | Stably correct by 25 / 50 / 75% | Median f_lock | Locked by 50% | Confident wrong ever |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `cnn_28` | 90 | 0.524 | 20.0 / 52.2 / 80.0 / 92.2% | 71.1% | 45% | 57% | 52% (n=83) | 18 / 44 / 76% | 50% | 52% | 82/90 |
| `cnn_28_aug` | 90 | 0.534 | 20.0 / 52.2 / 78.9 / 95.6% | 74.4% | 40% | 55% | 53% (n=86) | 18 / 48 / 74% | 50% | 52% | 78/90 |
| `rnn_seq` | 90 | 0.371 | 15.6 / 35.6 / 51.1 / 67.8% | 65.6% | 52% | 80% | 61% (n=61) | 8 / 28 / 46% | 60% | 46% | 89/90 |
| `rnn_seq_aug` | 90 | 0.444 | 15.6 / 42.2 / 67.8 / 84.4% | 70.0% | 50% | 65% | 57% (n=76) | 9 / 38 / 66% | 55% | 48% | 86/90 |

**Paired comparisons, air TEST, points axis** (A vs B). f_stable: 'never' ranks worst; sign test (exact binomial, ties dropped; scipy not installed, so no Wilcoxon). Top-1 at checkpoints: exact McNemar (A-only correct / B-only correct).

| A | B | f_stable A earlier / B earlier / tie | Median diff A-B (both stable) | Sign test p | @25%: A-only / B-only, p | @50% | @75% | @100% |
|---|---|---|---|---|---|---|---|---|
| `cnn_28` | `cnn_28_aug` | 20 / 22 / 48 | +0.0 pp | 0.878 | 5 / 2, p=0.453 | 3 / 3, p=1.000 | 1 / 2, p=1.000 | 0 / 3, p=0.250 |
| `cnn_28` | `rnn_seq` | 61 / 10 / 19 | -5.0 pp | 0.000 | 12 / 5, p=0.143 | 21 / 6, p=0.006 | 25 / 2, p=0.000 | 26 / 4, p=0.000 |
| `cnn_28` | `rnn_seq_aug` | 53 / 16 / 21 | -5.0 pp | 0.000 | 12 / 4, p=0.077 | 12 / 5, p=0.143 | 13 / 1, p=0.002 | 11 / 4, p=0.118 |
| `cnn_28_aug` | `rnn_seq` | 67 / 10 / 13 | -5.0 pp | 0.000 | 10 / 6, p=0.454 | 19 / 4, p=0.003 | 27 / 3, p=0.000 | 27 / 2, p=0.000 |
| `cnn_28_aug` | `rnn_seq_aug` | 62 / 16 / 12 | -5.0 pp | 0.000 | 8 / 3, p=0.227 | 11 / 4, p=0.118 | 15 / 2, p=0.002 | 12 / 2, p=0.013 |
| `rnn_seq` | `rnn_seq_aug` | 19 / 45 / 26 | +0.0 pp | 0.002 | 4 / 3, p=1.000 | 5 / 13, p=0.096 | 3 / 14, p=0.013 | 4 / 19, p=0.003 |

Runtime: 95.6s total (cnn_28: cached, cnn_28_aug: cached, rnn_seq: 39.7s, rnn_seq_aug: 39.3s; 8 workers).
