# Day 6 latency bench (offline replay)

- CPU: AMD Ryzen 7 5800H with Radeon Graphics
- Logical cores: 16 (torch default threads: 8)
- OS: Windows-11-10.0.26300-SP0, Python 3.13.15
- torch 2.15.0+cpu, onnxruntime 1.31.1, onnx 1.23.2, numpy 2.5.4

Data: 2240 raw prefixes (data/air + data/air_rounds, 5% point steps), used for timing only. Per-call perf_counter timing, first 30 samples of each variant/cell discarded. Run (repeat 3), total 185 s.
Order: variants are interleaved and randomized (A and C per call, B per chunk of 30 calls with shuffled cell order) so thermal/turbo drift does not favour one variant. torch.set_num_threads is set explicitly per cell and restored; each ORT thread count has its own session.

## A. Preprocess by raw-point bucket (prepare('air') + rasterize(28)): reference vs optimized

| raw points | n | old median (ms) | old p95 | new median (ms) | new p95 | speedup (median) |
|---|---|---|---|---|---|---|
| 1-50 | 2597 | 1.396 | 2.230 | 1.341 | 1.752 | 1.04x |
| 51-100 | 1747 | 2.233 | 3.525 | 1.684 | 2.195 | 1.33x |
| 101-200 | 1674 | 3.188 | 5.019 | 2.004 | 2.726 | 1.59x |
| 201-300 | 492 | 4.774 | 7.301 | 2.417 | 3.152 | 1.98x |
| 301+ | 180 | 6.362 | 9.959 | 2.827 | 3.624 | 2.25x |
| all | 6690 | 2.177 | 5.576 | 1.670 | 2.709 | 1.30x |

## B. Model forward only (batch 1, real preprocessed inputs, >= 600 timed calls per cell)

| model | variant | threads | n | median (ms) | p95 (ms) |
|---|---|---|---|---|---|
| CNN | torch | 1 | 600 | 1.681 | 2.379 |
| CNN | torch | 2 | 600 | 1.371 | 1.975 |
| CNN | torch | 4 | 600 | 1.327 | 3.164 |
| CNN | torch | default | 600 | 1.008 | 3.023 |
| CNN | onnx | 1 | 600 | 0.367 | 0.475 |
| CNN | onnx | 2 | 600 | 0.243 | 0.402 |
| CNN | onnx | 4 | 600 | 0.191 | 0.298 |
| CNN | onnx | default | 600 | 0.182 | 0.362 |
| CNN | onnx-int8 | 1 | 600 | 0.403 | 0.503 |
| CNN | onnx-int8 | 2 | 600 | 0.282 | 0.385 |
| CNN | onnx-int8 | 4 | 600 | 0.230 | 0.343 |
| CNN | onnx-int8 | default | 600 | 0.218 | 0.402 |
| CNN | onnx-int8dyn | 1 | 600 | 6.463 | 7.582 |
| CNN | onnx-int8dyn | 2 | 600 | 4.062 | 5.183 |
| CNN | onnx-int8dyn | 4 | 600 | 2.633 | 3.855 |
| CNN | onnx-int8dyn | default | 600 | 2.164 | 3.055 |
| GRU (short<=36) | gru-torch | 1 | 600 | 2.950 | 5.403 |
| GRU (long=100) | gru-torch | 1 | 600 | 10.719 | 15.682 |
| GRU (short<=36) | gru-torch | default | 600 | 3.857 | 7.917 |
| GRU (long=100) | gru-torch | default | 600 | 16.300 | 21.504 |

'default' = torch default thread count / ORT intra-op default (0).

## C. End-to-end classify() (preprocess + forward), threads = 1 for every config

Threads fixed to 1 because the live app also runs MediaPipe; thread count is evaluated live separately. Each change is isolated: 1->2 optimized preprocess, 1->3 ONNX, 3->4 / 2->4 combination, 4->5 int8. 

| config | 1-50 med / p95 | 51-100 med / p95 | 101-200 med / p95 | 201-300 med / p95 | 301+ med / p95 | all med / p95 |
|---|---|---|---|---|---|---|
| 1 torch + reference preprocess (Day 3 baseline) | 3.22 / 4.15 | 4.09 / 5.51 | 5.04 / 7.12 | 6.60 / 9.27 | 8.17 / 11.29 | 4.04 / 7.51 |
| 2 torch + optimized preprocess | 3.15 / 3.75 | 3.53 / 4.10 | 3.85 / 4.64 | 4.30 / 5.17 | 4.74 / 5.62 | 3.53 / 4.69 |
| 3 onnx fp32 + reference preprocess | 1.93 / 2.77 | 2.76 / 4.08 | 3.71 / 5.67 | 5.23 / 7.70 | 6.84 / 10.09 | 2.70 / 6.09 |
| 4 onnx fp32 + optimized preprocess | 1.87 / 2.33 | 2.21 / 2.71 | 2.52 / 3.25 | 2.94 / 3.79 | 3.35 / 4.25 | 2.20 / 3.26 |
| 5 onnx-int8 + optimized preprocess | 1.86 / 2.33 | 2.19 / 2.71 | 2.51 / 3.17 | 2.95 / 3.80 | 3.33 / 4.19 | 2.19 / 3.22 |

Speedup vs config 1 (median, all prefixes): 1: 1.00x, 2: 1.15x, 3: 1.49x, 4: 1.84x, 5: 1.85x

Stage split (median ms, all prefixes pooled):

| config | preprocess | forward |
|---|---|---|
| 1 torch + reference preprocess (Day 3 baseline) | 2.250 | 1.780 |
| 2 torch + optimized preprocess | 1.744 | 1.771 |
| 3 onnx fp32 + reference preprocess | 2.240 | 0.465 |
| 4 onnx fp32 + optimized preprocess | 1.734 | 0.462 |
| 5 onnx-int8 + optimized preprocess | 1.732 | 0.452 |
