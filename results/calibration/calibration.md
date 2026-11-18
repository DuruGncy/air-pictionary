## Day 7: confidence calibration of `cnn_28_aug` (torch backend)

Top-1 confidence, 10 equal-width bins; air ECE also with 5 bins (n = 90 is small). Overconf = mean conf - accuracy (positive = overconfident).

| set | n | top-1 | ECE (10 bins) | ECE (5 bins) | MCE | mean conf | overconf | NLL | Brier |
|---|---|---|---|---|---|---|---|---|---|
| qd_test | 30000 | 93.0% | 0.002 | 0.002 | 0.174 | 0.929 | -0.001 | 0.207 | 0.100 |
| air_test | 90 | 95.6% | 0.042 | 0.029 | 0.449 | 0.927 | -0.029 | 0.183 | 0.079 |

**Game rule view (single classification, full drawing):** accuracy of the guesses the AI would be allowed to make (p_top1 >= t), coverage = share of drawings with p_top1 >= t, confidently wrong = count of wrong guesses above t. Wilson 95% CI.

| set | t | coverage | selective acc [95% CI] | confidently wrong |
|---|---|---|---|---|
| qd_test | 0.5 | 97.6% | 94.3% [94.0%, 94.6%] | 1668 |
| qd_test | 0.7 | 90.5% | 97.1% [96.9%, 97.3%] | 793 |
| qd_test | 0.9 | 79.7% | 99.1% [99.0%, 99.2%] | 213 |
| air_test | 0.5 | 95.6% | 97.7% [91.9%, 99.4%] | 2 |
| air_test | 0.7 | 90.0% | 100.0% [95.5%, 100.0%] | 0 |
| air_test | 0.9 | 80.0% | 100.0% [94.9%, 100.0%] | 0 |

**Reliability bins** (10 bins; empty bins omitted):

| set | bin | n | mean conf | acc [95% CI] |
|---|---|---|---|---|
| qd_test (10b) | 0.1-0.2 | 13 | 0.174 | 0.0% [0.0%, 22.8%] |
| qd_test (10b) | 0.2-0.3 | 79 | 0.257 | 25.3% [17.0%, 35.9%] |
| qd_test (10b) | 0.3-0.4 | 229 | 0.357 | 33.2% [27.4%, 39.5%] |
| qd_test (10b) | 0.4-0.5 | 390 | 0.455 | 46.4% [41.5%, 51.4%] |
| qd_test (10b) | 0.5-0.6 | 1078 | 0.551 | 53.5% [50.5%, 56.5%] |
| qd_test (10b) | 0.6-0.7 | 1074 | 0.650 | 65.2% [62.3%, 68.0%] |
| qd_test (10b) | 0.7-0.8 | 1382 | 0.754 | 76.5% [74.2%, 78.6%] |
| qd_test (10b) | 0.8-0.9 | 1856 | 0.853 | 86.3% [84.6%, 87.8%] |
| qd_test (10b) | 0.9-1.0 | 23899 | 0.991 | 99.1% [99.0%, 99.2%] |
| air_test (10b) | 0.4-0.5 | 4 | 0.446 | 50.0% [15.0%, 85.0%] |
| air_test (10b) | 0.5-0.6 | 1 | 0.551 | 100.0% [20.7%, 100.0%] |
| air_test (10b) | 0.6-0.7 | 4 | 0.650 | 50.0% [15.0%, 85.0%] |
| air_test (10b) | 0.7-0.8 | 6 | 0.764 | 100.0% [61.0%, 100.0%] |
| air_test (10b) | 0.8-0.9 | 3 | 0.861 | 100.0% [43.8%, 100.0%] |
| air_test (10b) | 0.9-1.0 | 72 | 0.990 | 100.0% [94.9%, 100.0%] |
| air_test (5b) | 0.4-0.6 | 5 | 0.467 | 60.0% [23.1%, 88.2%] |
| air_test (5b) | 0.6-0.8 | 10 | 0.719 | 80.0% [49.0%, 94.3%] |
| air_test (5b) | 0.8-1.0 | 75 | 0.985 | 100.0% [95.1%, 100.0%] |

Temperature scaling skipped: QD-test ECE 0.002 <= 0.03.

**Mid-drawing (from `results/early_guess/per_drawing.csv`, not recomputed):** prefixes at 5% steps; confidently wrong = top-1 wrong with p >= 0.5 at some prefix; f = first such prefix.

| axis | drawings | ever confidently wrong | median first f | at f <= 10% | at f >= 50% | most common wrong names |
|---|---|---|---|---|---|---|
| points | 90 | 80 | 10.0% | 52 | 1 | moon 24, lightning 21, moustache 17 |
| time | 90 | 78 | 10.0% | 53 | 1 | moon 21, moustache 20, lightning 19 |
