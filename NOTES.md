# Engineering notes (feeds the README)

## Day 1: baseline latency
Setup: 640x480, debounce 3, hysteresis on, CAP_DSHOW, default camera format.

| Stage | n | Median (ms) | Mean (ms) | p95 (ms) |
|---|---|---|---|---|
| capture | 490 | 68.9 | 69.9 | 85.3 |
| hand_tracking | 490 | 20.3 | 22.3 | 40.3 |
| logic | 490 | 0.1 | 0.1 | 0.2 |
| render | 490 | 7.6 | 10.5 | 8.7 |
| frame_total | 490 | 96.5 | 103.0 | 113.7 |

End-to-end FPS: 10.4.

Diagnosis: camera-limited. Capture takes ~69 ms, so the webcam delivers ~14 fps, while processing alone (~28 ms) could reach ~35 fps. Capture also runs sequentially with processing, so the delays add up.

Earlier run before the dashboard UI (n=1839): capture 73.0 / tracking 19.5 / render 3.2 / frame 96.6 ms median.

## Day 1b: capture fix

Why MJPG: it is a compressed format over USB, so the camera can send 30 fps at 640x480 where uncompressed YUY2 often can't.

Why a threaded reader: it overlaps capture with processing, always uses the newest frame, and never processes the same frame twice (which would inflate FPS).

### Table A: Camera alone (bench_camera.py, no processing)

| Config | Reported FOURCC | Reported FPS | Measured delivery fps | Read median (ms) | Read p95 (ms) | Exposure |
|---|---|---|---|---|---|---|
| default | YUY2 | -1 | 10.0 | 96.4 | 112.3 | -6 (auto -1) |
| MJPG | YUY2 (MJPG not honoured) | -1 | 10.0 | 96.3 | 112.5 | -6 (auto -1) |
| MJPG + 30 fps | YUY2 (MJPG not honoured) | 30 | 10.0 | 96.4 | 112.6 | -6 (auto -1) |

Lighting: current room lighting, time of run: 17:52 local. Auto exposure -1 means the driver did not report it.

### Table B: End-to-end (day1_draw.py, same lighting, ~60 s, hand moving)

| Config | Loop fps | Camera fps | capture med/p95 | frame_total med/p95 | frame_age med | dropped % |
|---|---|---|---|---|---|---|
| baseline (sync, default format) | 29.7 | 31.2 | 4.2 / 19.7 | 32.1 / 48.4 | 0.0 | 0% |
| sync + MJPG/30 | 29.6 | 31.1 | 3.4 / 17.9 | 32.3 / 47.8 | 0.0 | 0% |
| threaded + MJPG/30 | 29.6 | 31.2 | 3.6 / 18.7 | 32.0 / 48.4 | 0.1 (p95 1.7) | 0.4% (7/1606), 0 duplicates |

Runs at 18:02-18:04. In threaded mode "capture" = time waiting for a new frame, not read time. All runs show hand_tracking ~19 ms median, render ~8.5 ms.

### Table C: Lighting check

| Light | Auto exposure | Exposure value | Delivery fps |
|---|---|---|---|
| bright / auto | -1 | -6 | 16.6 (read median 64 ms, brightness 141.2) |
| dim / auto | -1 | -6 | 10.0 (read median 96 ms, brightness 56.8) |
| dim / manual -6 | TBD | TBD | TBD |
| room light (unknown) / auto | -1 | -6 | 10.0 |
| room light (unknown) / manual -6 | -1 | -6 | 18.3 |

Result: more light raised delivery from 10.0 to 16.6 fps (+66%) and brightness from 57 to 141, confirming exposure time as the limiter. Even in bright light auto mode stays at ~64 ms per frame, so the camera's auto exposure favours image brightness over frame rate (many laptop webcams have a low-light compensation setting that does this). Only fixed exposure (-6) reached 30 fps, at the cost of a dark image (brightness 45).

Method: webcams with auto-exposure lengthen the exposure time in dim light, and a 66 ms exposure caps the camera at ~15 fps. If fps rises in bright light, and also in dim light with manual exposure, then exposure is the limit, not USB or decoding.

### Table D: Auto-exposure check (bench_camera.py, default config, 8 s, ~18:15)

| Run | Flags | Delivery fps | Read median / p95 (ms) | Mean brightness (0-255) |
|---|---|---|---|---|
| a | none (driver state as left) | 30.1 | 31.9 / 47.8 | 107.7 |
| b | --auto-exposure | 19.8 | 48.8 / 64.4 | 98.9 |
| c | none | 16.6 | 63.7 / 64.7 | 132.7 |
| d | --manual-exposure -6 | 30.1 | 31.9 / 47.8 | 45.5 |
| e | --auto-exposure (camera left in auto) | 17.8 | 63.5 / 64.5 | 115.6 |

### Day 1b conclusion
- The webcam, not our code, sets the frame rate. Under DSHOW the driver ignores the MJPG request and stays on YUY2 (all runs). At 640x480 YUY2 can still carry 30 fps, so format was never the bottleneck.
- Auto exposure is the limiter: in evening room light, auto exposure gives 10-20 fps (read median 49-96 ms, i.e. long exposure times). Fixed exposure -6 gives a steady 30 fps but a ~2.5x darker image (brightness 45 vs ~110), which may hurt hand tracking. Better light lets auto exposure stay short.
- The 10 -> 30 fps jump in Table B is NOT from the code changes: all three configs (including the unchanged baseline) ran at ~30 fps in that moment's conditions, so the code changes show no gain when the camera delivers 30 fps and processing (~28 ms) fits inside one frame (33 ms). Threading pays off when processing approaches or exceeds the camera period (Day 3+ adds the classifier to the loop, so re-measure then).
- Run a (30 fps at auto-like brightness) is unexplained (transient driver state after release, or lighting change); conditions are noisy, so always benchmark configs back to back under the same light.
- MSMF backend not tried: with the camera already at its 30 fps maximum, an MJPG-capable backend would not raise throughput at this resolution.
- Methodology lesson: the driver's readback (CAP_PROP_FPS=30, AUTO_EXPOSURE=-1, EXPOSURE=-6 always) cannot be trusted; measure delivered fps and image brightness instead.

## Day 1: gesture reliability

Method: hold each pose ~15 s with its label key (1 draw, 2 hover, 3 palm, 4 no hand), then 0; run `analyze_day1.py` with a 500 ms grace per segment.

Partial result already logged (`results/day1_gestures_debounce3_hyst.csv`, only hover and none were labelled):

| Gesture | Frames | Raw acc. | Debounced acc. | Raw flicker/min | Debounced flicker/min |
|---|---|---|---|---|---|
| hover | 115 | 28.7% | 27.8% | 50.3 | 20.1 |
| none | 33 | 100.0% | 100.0% | 0.0 | 0.0 |

Full run, all 4 gestures (run 1, `results/day1_gestures_run1_distance.csv`, 18:2x, brighter room, distance method + hysteresis, debounce 3):

| Gesture | Frames | Raw acc. | Debounced acc. | Raw flicker/min | Debounced flicker/min |
|---|---|---|---|---|---|
| draw | 254 | 78.0% | 79.5% | 34.3 | 15.2 |
| hover | 534 | 65.2% | 66.7% | 65.0 | 20.5 |
| none | 401 | 100.0% | 100.0% | 0.0 | 0.0 |
| palm | 371 | 92.2% | 92.2% | 5.3 | 5.3 |

What the errors are (gt -> raw prediction, all frames incl. grace):

| Held pose | Correct | Hand lost (none) | Wrong gesture |
|---|---|---|---|
| draw | 198 | 48 | 17 (other 15, palm 2) |
| hover | 348 | 118 | 77 (draw 32, other 31, palm 14) |
| palm | 342 | 38 | 0 |

Diagnosis: most errors are tracking dropouts (MediaPipe loses the hand), not finger misreads. Counting only frames where the hand was found, draw is ~92% and hover ~82%. Debouncing barely helps (78.0 -> 79.5%), so dropouts last several frames. Likely cause: motion blur from long auto exposure (~64 ms per frame, see Day 1b). Hover's remaining errors (read as draw) mean the middle finger is read as curled, likely 2D foreshortening when it points toward the camera.

### Day 1c: gesture tuning (record once, evaluate offline)

Method: while labelling, `day1_draw.py` now also saves every frame's image + 3D world landmarks (`results/day1_landmarks_<tag>.npz`). `eval_gestures_offline.py` replays one recording through every variant without the camera, so all variants are compared on identical frames. Only MediaPipe's detection confidence needs a separate recording.

Run 2 (18:58, default settings: distance 1.15/1.0, confidence 0.5, debounce 3):

| Gesture | Frames | Raw acc. | Debounced acc. | Hand found % | Acc. when found |
|---|---|---|---|---|---|
| draw | 415 | 92.8% | 95.4% | 95.7% | 97.0% |
| hover | 419 | 67.1% | 69.9% | 90.0% | 74.5% |
| none | 337 | 100.0% | 100.0% | - | - |
| palm | 281 | 88.3% | 88.3% | 88.6% | 99.6% |

Offline variants on run 2 (hold-0, raw / debounced):

| Variant | draw | hover | palm | none |
|---|---|---|---|---|
| distance 1.15/1.0 (default) | see run 2 table | see run 2 table | see run 2 table | 100% |
| distance 1.1/0.9 (sweep best) | 93.3% / 96.9% | 68.0% / 69.9% | 88.3% / 88.3% | 100% |
| angle3d 160/140 (initial guess) | ~91% | ~70% | 0% | 100% |
| angle3d 130/110 (calibrated) | 94.0% / 96.9% | 72.3% / 74.5% | 88.3% / 88.3% | 100% |

Hold-N (dropout bridging, 2-6 frames): +0.2-0.6 pts, and it lowers "none" accuracy (a held hand when the hand is really gone). Debounce k=3 already bridges 1-2 frame dropouts, so hold stays off (default 0).

Lower detection confidence (0.3, separate recording at 19:00): hand found 100% for every pose, but 11% of "no hand" frames got a ghost detection (palm 15, other 20, draw 3, hover 2 frames), and draw recall was lower (85.4% raw). Different recording, so not a clean comparison; kept at 0.5.

The metric that matters: pen state. Only DRAW puts ink down; hover, other, palm and none all mean "pen up", so hover misread as other/palm is harmless. Pen-down recall / false pen-down rate (after 500 ms grace, gt=draw vs all other gt):

| Run | Pen-down recall raw / deb | False pen-down raw / deb |
|---|---|---|
| run 1 (18:2x, dimmer) | 78.0% / 79.5% | 2.5% / 1.8% |
| run 2 (18:58, defaults) | 92.8% / 95.4% | 1.4% / 0.9% |
| run 3 (19:00, confidence 0.3) | 85.4% / 88.5% | 1.3% / 0.8% |

Conclusions:
- Same code and settings, run 1 -> run 2: pen-down recall 79.5% -> 95.4% (debounced). The gain came from conditions (light, steadier hand), not code — the same lesson as Day 1b.
- angle3d needed calibration from data: with MediaPipe world landmarks an open, straight finger only reaches ~145 deg at the PIP (median: index 144, middle 144, ring 150, pinky 142), and curled ring/pinky in hover sit near 90 deg. The initial 160/140 guess therefore read every open palm as curled (palm 0%). Calibrated 130/110 gives the best hover (72.3% vs 67-68%), but the gain (~+4 pts hover, +1.5 pts mean) is within run-to-run noise of one ~400-frame recording, so the default stays distance; angle3d is available via `--finger-method angle3d`.
- Decision: keep defaults (distance 1.15/1.0, confidence 0.5, hold 0, debounce 3). At 95% pen-down recall and <1% false pen-down, gestures are good enough for Day 2; further tuning has diminishing returns.

## Day 2: Quick, Draw! subset + shared rasterizer + baseline CNN

### Data
- 30 categories (`configs/categories.txt`): 16 easy, 5 deliberately confusable pairs (cat/dog, cup/mug, apple/pear, car/van, bird/duck), 4 AR-sticker classes (hat, eyeglasses, moustache, crown).
- 8000 recognized drawings per class from the *simplified* stroke files (streamed; ~95% of scanned drawings are recognized; 101 MB; ~40 s).
- Split per class by md5(key_id): 6000 / 1000 / 1000 train / val / test (180k / 30k / 30k total).
- Known bias: first-N recognized drawings in file order; recognized-only favours finished, cleaner drawings than a player will produce.

### Shared pipeline (`airdraw/strokes.py`)
- Why: air drawings (raw pixel coords + timestamps) go through `simplify_like_quickdraw` (align top-left, scale longest side to 255, 1 px resample, RDP eps 2.0), so both sources end in identical `[[xs],[ys]]` 0-255 strokes. Quick, Draw! data is NOT re-simplified.
- One `rasterize()` for both: 288 px canvas (pad 16), anti-aliased lines of width 16 units, centred by bounding box, INTER_AREA down to 28x28 (~1.6 px lines).
- Test: an air-format drawing vs the same shape pre-simplified gives rasterize IoU 0.919.
- `truncate(frac)` is prepared for the Day 5 early-guess test. Sanity grid: `results/day2_samples.png`.

### Model and training
DoodleCNN: 3x (conv3x3-BN-ReLU-maxpool, 32/64/128 channels) + dropout 0.3 + linear, 127,486 params. AdamW (wd 1e-4), OneCycle max lr 3e-3, batch 256, 10 epochs, no augmentation (clean baseline for Day 4), seed 0.

| Metric | Value |
|---|---|
| Val top-1 / top-3 | 92.63% / 98.78% |
| Test top-1 / top-3 | 92.79% / 98.87% |
| Best epoch | 9 of 10 |
| Train time | 1324 s total (~132 s/epoch) |
| CPU batch-1 latency median / p95, 16 threads | 1.37 / 2.17 ms |
| CPU batch-1 latency median / p95, 1 thread | 1.90 / 2.46 ms |
| CPU throughput, batch 256, 16 threads | 4594 img/s |
| CPU throughput, batch 256, 1 thread | 923 img/s |

Training curve (`results/day2_cnn_curve.csv`):

| Epoch | Train loss | Val loss | Val acc |
|---|---|---|---|
| 1 | 1.031 | 0.482 | 85.3% |
| 2 | 0.419 | 0.477 | 84.8% |
| 3 | 0.328 | 0.310 | 89.8% |
| 4 | 0.285 | 0.278 | 90.4% |
| 5 | 0.254 | 0.251 | 91.4% |
| 6 | 0.230 | 0.239 | 92.0% |
| 7 | 0.203 | 0.230 | 92.1% |
| 8 | 0.179 | 0.226 | 92.4% |
| 9 | 0.158 | 0.219 | 92.6% |
| 10 | 0.148 | 0.219 | 92.6% |

### Hardest classes (test accuracy) and confusions

| Class | Test acc. |
|---|---|
| bird | 72.2% |
| cup | 72.4% |
| mug | 79.1% |
| duck | 82.7% |
| dog | 84.3% |
| car | 89.7% |
| cat | 90.2% |
| van | 90.4% |

| Top confused pair | A as B | B as A |
|---|---|---|
| cup / mug | 24.2% | 18.8% |
| bird / duck | 15.8% | 14.2% |
| car / van | 8.3% | 8.2% |
| cat / dog | 7.0% | 5.2% |
| apple / pear | 2.8% | 4.0% |

The 4 worst pairs are exactly the deliberately confusable ones; apple/pear is mostly separable. For the game this argues for a top-3 display and calibrated confidence (Day 5) rather than forcing a single guess.

### Observations
- Early stopping never triggered; val loss is flat/slightly falling at epoch 10, so more epochs may add a little.
- Batch-1 latency gains little from 16 vs 1 thread (1.37 vs 1.90 ms): a tiny model is overhead-bound. Relevant for Day 6 (ONNX Runtime, thread settings) and for leaving CPU for MediaPipe + Whisper.
- At ~1.4 ms the classifier is ~7% of the 19 ms hand-tracking cost, so it can run every frame.

### Next
The air-drawing TEST set (frozen, never trained on) must be recorded by the user. Day 3 runs the CNN live with top-3 + 20 s timer.

## What went wrong
1. **Camera-limited pipeline**: the Day 1 capture bottleneck (~69 ms capture, camera delivering 10-14 fps) was auto exposure in low light, not serial capture or pixel format (see Day 1b conclusion).
2. **Gesture errors are mostly tracking dropouts.** The partial log showed hover at 28%; the full run shows draw 78% / hover 65%, but ~2/3 of the errors are frames where MediaPipe lost the hand (likely motion blur from long exposure). Resolved enough for now: in better conditions (run 2) pen-down recall is 95.4% with <1% false pen-down; see Day 1c. Lesson: evaluate the task metric (pen up/down), not 5-class accuracy, and calibrate thresholds from recorded data (the 3D-angle guess of 160 deg made palm 0%).
3. **The dashboard UI raised the render median from 3.2 to 7.6 ms** (now mitigated with a cached background; worth re-measuring).
4. **Camera driver settings (DSHOW) can persist across processes and the readback is unreliable, which confounded the before/after comparison**; fixed by benchmarking back to back and adding a brightness column.
