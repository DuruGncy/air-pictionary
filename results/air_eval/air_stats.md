## Day 4 air vs Quick, Draw! stroke statistics

Median [p25, p75] over drawings. QD = 50 train-split drawings per class. Jitter: 1-unit arc-length resampling, Gaussian sigma 4 units along arc length. Hooks: turn angle of the last/first 8 units vs the 8-24 units before, strokes >= 40 units. The air TEST column is reference only (not for tuning).

| Metric | air_dev (n=16) | qd_train_sample (n=1500) | air_test_REFERENCE_ONLY (n=90) |
|---|---|---|---|
| Jitter RMS, simplified (0-255 units) | 0.44 [0.40, 0.58] | 0.30 [0.24, 0.39] | 0.51 [0.43, 0.59] |
| Jitter RMS, raw scaled, no RDP (0-255 units) | 0.46 [0.39, 0.62] | - | 0.53 [0.46, 0.62] |
| Strokes per drawing | 1.50 [1.00, 3.25] | 3.00 [2.00, 5.00] | 2.00 [1.00, 4.00] |
| Points per stroke, simplified | 19.75 [12.90, 26.10] | 11.40 [8.00, 17.00] | 23.83 [17.12, 34.38] |
| Points per stroke, raw (camera frames) | 38.10 [25.75, 56.00] | - | 73.58 [50.50, 108.75] |
| Ink length, simplified (0-255 units) | 616.99 [500.90, 996.86] | 913.26 [762.93, 1083.66] | 1072.51 [894.64, 1312.57] |
| Ink length, raw scaled (0-255 units) | 621.52 [508.95, 1027.76] | - | 1091.23 [912.00, 1357.51] |
| Aspect ratio w/h | 1.52 [0.79, 1.92] | 1.13 [0.80, 1.62] | 1.13 [0.77, 1.53] |
| Raw point spacing per camera frame, median (0-255 units) | 9.61 [6.59, 11.92] | - | 5.39 [4.31, 7.45] |
| Stroke-end turn angle, median deg (simplified) | 25.18 (n=66 ends) | 0.00 (n=9843 ends) | 41.24 (n=488 ends) |
| Stroke ends turning > 45 deg (simplified) | 34.8% | 8.1% | 48.8% |
| Stroke-end turn angle, median deg (raw scaled) | 30.75 (n=66 ends) | - (n=0 ends) | 46.86 (n=492 ends) |
| Stroke ends turning > 45 deg (raw scaled) | 39.4% | - | 50.4% |
