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
| bright / auto | TBD | TBD | TBD (run overwritten: re-run with --tag bright) |
| dim / auto | -1 | -6 | 10.0 (read median 96 ms, brightness 56.8) |
| dim / manual -6 | TBD | TBD | TBD |
| room light (unknown) / auto | -1 | -6 | 10.0 |
| room light (unknown) / manual -6 | -1 | -6 | 18.3 |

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

Full run (all 4 gestures): TBD

## What went wrong
1. **Camera-limited pipeline**: the Day 1 capture bottleneck (~69 ms capture, camera delivering 10-14 fps) was auto exposure in low light, not serial capture or pixel format (see Day 1b conclusion).
2. **HOVER is detected only ~28% of the time** in the partial log, with 50 raw flickers/min. Suspects to check: the middle finger looks short in 2D when pointed toward the camera, so it reads as curled; with hysteresis off=1.0, the ring finger may stay "extended" once it was. Must fix before Day 2, because broken strokes poison every later accuracy number.
3. **The dashboard UI raised the render median from 3.2 to 7.6 ms** (now mitigated with a cached background; worth re-measuring).
4. **Camera driver settings (DSHOW) can persist across processes and the readback is unreliable, which confounded the before/after comparison**; fixed by benchmarking back to back and adding a brightness column.
