# Engineering log: what was done and why

This is the full day-by-day record behind the [README](../README.md). The README has the summary and the headline results. This file has every measurement table, the reasoning for each decision, the negative results, and what is still not verified.
Raw data is in `results/<topic>/`. Paths written in backticks are relative to the repo root.
The day sections are in the order the work was done. Later sections can supersede earlier numbers, and they say so where it matters.

## Contents

- [Project goals](#project-goals)
- [Design decisions at a glance](#design-decisions-at-a-glance)
- [Day 1: baseline latency](#day-1-baseline-latency)
- [Day 1b: capture fix](#day-1b-capture-fix)
- [Day 1: gesture reliability](#day-1-gesture-reliability)
- [Day 2: Quick, Draw! subset + shared rasterizer + baseline CNN](#day-2-quick-draw-subset--shared-rasterizer--baseline-cnn)
- [Day 3: live guesses and rounds](#day-3-live-guesses-and-rounds)
- [Day 4: smoothing, augmentation, air-vs-screen gap](#day-4-smoothing-augmentation-air-vs-screen-gap)
- [Day 5: stroke model, early-guess comparison, voice race](#day-5-stroke-model-early-guess-comparison-voice-race)
- [Day 6: latency, ONNX, quantization](#day-6-latency-onnx-quantization)
- [Day 7: calibration, charts, demo recording](#day-7-calibration-charts-demo-recording)
- [Two-screen two-player mode](#two-screen-two-player-mode)
- [WhatsApp call mode](#whatsapp-call-mode)
- [What went wrong](#what-went-wrong)
- [2026-11-10: Rule change](#2026-11-10-rule-change)
- [2026-11-10: Game design: Humans vs AI](#2026-11-10-game-design-humans-vs-ai)
- [2026-11-11: AI difficulty levels (three models of the same CNN)](#2026-11-11-ai-difficulty-levels-three-models-of-the-same-cnn)
- [2026-11-11: Call word routing (two windows, optional deck)](#2026-11-11-call-word-routing-two-windows-optional-deck)
- [2026-11-15: The 50-word model on air drawings](#2026-11-15-the-50-word-model-on-air-drawings)

## Project goals

Air-pictionary is a one-week edge AI project. It is an air-drawing guessing game, humans against an AI. The player draws in the air with the index finger in front of the laptop webcam. A friend guesses out loud (local speech-to-text) and a doodle classifier also guesses. The first correct guess wins the round. Everything runs locally on the laptop CPU.

### Core features

1. MediaPipe fingertip tracking and gestures: pen down, pen up, clear.
2. One Euro path smoothing.
3. A doodle classifier trained on Quick, Draw! (30 categories, within a 20-50 category target).
4. Live AI guesses while drawing. The AI DECIDES on a word once it is top-1 at p >= 0.95 for 3 consecutive classifications (any label, each once per round, wrong words are public; `--threshold` / `--lock-frames`) and SAYS it at once. The AI level `--difficulty easy|normal|hard` (default normal) picks which MODEL classifies: the same CNN trained on 100 / 300 / 6000 images per class, with the same say rule on every level (key `l` cycles the level between rounds; table in `airdraw/game/difficulty.py`; optional reaction delay `--ai-delay`, off by default). Top-3 is only shown in the debug dashboard and the classic UI. Rounds are UNTIMED by default (elapsed clock). The old 20 s timer is opt-in (`--round-seconds 20`).
5. The friend guesses by voice with local Whisper (faster-whisper) and smart word matching (synonyms, plurals, similar-sounding words).
6. Race logic "Humans vs AI": one human draws, the other human and the AI race, and the first correct guess wins the point. The team score is Humans x : y AI and the drawer rotates after every round. It is played as a match, first to N (`--first-to`, default 5), in the game window (`--ui game`, default).

### Engineering goals

These are the most important part of the project.

- **Air-vs-screen accuracy gap**: the accuracy drop from Quick, Draw! to the user's air drawings, reduced with smoothing and augmentation (simulated shakiness). The air drawings are a small FROZEN TEST set, never used for training.
- **Image CNN vs stroke-sequence model**, including how early each guesses correctly (% of the drawing needed).
- **Confidence calibration**: the AI only guesses when reasonably sure.
- **Latency per stage** (hand tracking, classifier, STT) and total FPS, then optimization with ONNX and quantization.
- Priority if time ran short: protect the air-vs-screen gap and latency/ONNX first, then early-guess. Calibration could shrink to one reliability diagram.

### Optional extras

In order of priority: round replay with a graph of AI guesses per stroke; doodles as AR stickers with face tracking (the classifier decides placement, for example "hat" on the head); few-shot custom categories (frites, Atomium); two players at once.
Two of them became real modes and have their own sections: [Two-screen two-player mode](#two-screen-two-player-mode) and [WhatsApp call mode](#whatsapp-call-mode).

### Environment

- Windows 11, PowerShell, Python 3.13, a venv in `.venv` (run with `.venv\Scripts\python.exe`).
- opencv 5.0, mediapipe 1.2.2, numpy 2.5, matplotlib, Pillow (GIF), onnx and onnxruntime (Day 6). `soundcard` (WASAPI loopback, optional) and `mss` (screen-region capture) are used for call mode. Both are pure Python with cp313 wheels.
- MediaPipe: Tasks API only (HandLandmarker, VIDEO running mode). The legacy `mp.solutions` module does not exist in this version.
- Tests run with pytest, which is in `requirements-dev.txt` and not in `requirements.txt`: `.venv\Scripts\python.exe -m pytest tests`.
- Before adding any dependency (torch, onnxruntime, faster-whisper), check that it has Python 3.13 Windows wheels. Setup steps and the hardware used are in the [README](../README.md).

## Design decisions at a glance

Each decision is explained with its measurements in the day sections below. This list is the short version.

- **Strokes are saved RAW** in the Quick, Draw! raw format `[[x],[y],[t_ms]]` in ndjson, with `frame_size`. Day 4 could then replay identical drawings through different filters.
- **Smoothing is display-only** (`airdraw/tracking/filters.py`, One Euro). This keeps the saved data unbiased.
- **ONE shared rasterizer** for both Quick, Draw! stroke data (not the 28x28 bitmaps) and air drawings. Air drawings are first converted with the same simplification as Quick, Draw! simplified data (align, scale to 0-255, 1 px resample, RDP eps 2), so the CNN-vs-stroke and air-vs-screen comparisons are fair.
- **Air drawings are never used for training.** They are the frozen test set.
- **Distance-based finger extension** (tip vs PIP distance from the wrist): robust to hand rotation.
- **Hysteresis** on extension (on 1.15 / off 1.0) stops flicker near the threshold.
- **Gestures**: DRAW = index only, HOVER = index+middle, PALM = 4 fingers held (clear), NONE, OTHER.
- **Debouncer k=3 frames**, with pen-down backfill and pen-up tail drop: no broken strokes and no stray tail points.
- **VIDEO mode needs strictly increasing timestamps**, so the tracker input must guarantee this.
- **`HandTracker` returns numpy (21,3) pixel coordinates**, so backends can be swapped (Day 6) without touching game logic.
- **AI say rule** (`airdraw/game/rounds.py`): any label that is top-1 at p >= threshold (default 0.95) for 3 consecutive classifications is said, each label once per round. Saying the target is an AI point. A wrong word is public and the round goes on. The rule was chosen from the replay in `results/calibration/say_rule.md`, not from live rounds. The Day 7 numbers at 0.5 are single-shot analyses and stay valid as such.
- **Optional reaction delay** (`--ai-delay SECONDS`, off by default, no level uses it). It was the first attempt at difficulty levels and was dropped as the level mechanism, see `results/calibration/difficulty.md`. The decision is unchanged and the word is said `say_delay_ms` later. Only one say is pending at a time. It is cancelled by a different top-1 at any p or by an empty classification, but NOT by a dip of the same label below the threshold. It fires in `tick`, at the start of `update`, or in `friend_guessed`, and is stamped at the DUE time. `t_decided_ms` appears in the said entry only when the say was delayed. The earlier event wins and a tie goes to the AI. Any round end drops a pending say. Human guess times are the frame time at which the key or the finished transcription is handled (voice: recognition time, not the end of speech), so a voice guess carries the STT latency. Delay 0 (the default on every level) is exactly the old rule. Measured by replay in `results/calibration/difficulty.md`.
- **AI levels are models** (`airdraw/game/difficulty.py`): easy, normal and hard are three checkpoints of the same CNN (same architecture, recipe, augmentation and seed). They differ only in training images per class (`train_cnn.py --train-per-class N`, which limits TRAIN only; val and test stay full): 100 / 300 / 6000. The say rule is the same on all levels. The choice rule uses QD VALIDATION only: c(N) is the share of validation images with max p >= 0.95, hard has c = 74.7%, easy is the rung closest to half of that (N = 100, 35.5%), and normal is the rung closest to halfway between easy's target and hard (N = 300, 53.0%). `LevelSet` holds one classifier per level and switches the classifier and `Game.set_level` together (key `l`, between rounds only). All three are loaded and warmed up at startup. A missing level model makes that level unavailable (`l` skips it). A missing STARTING level exits with the commands to create it (`missing_model_message`). `--model` overrides the starting level's model. `--threshold`, `--lock-frames` and `--ai-delay` stay in force across level changes. Weak models are under-confident rather than confidently wrong, which is why accuracy bands and matched thresholds failed (see [2026-11-11: AI difficulty levels](#2026-11-11-ai-difficulty-levels-three-models-of-the-same-cnn)).
- **GameView whitelist**: the game window (`airdraw/ui/game_view.py`, one renderer for local, two-screen and call) only gets what `game_view_args` in `play.py` passes: strokes, `Game.public_round_info`, `Match.public`, whitelisted voice fields, names, countdown, key bar, the threshold constant, and the difficulty level name (only known names are drawn, never the model name or path). It never gets `game.info()`, the target, the deck, or classifier guesses and probabilities. Public on purpose: `ai_said`, `ai_conf` (the bare top-1 probability) and `ai_thinking` (a bare bool: a say is pending; never its label, p or due time). The drawer's word goes to a separate private window (`render_word_card`) in local and two-screen mode. In call mode there is no word window, the word goes to the word strips.
- **Call word routing**: `--call` with the game UI shows two windows built from ONE `GameView` frame plus a `STRIP_H` = 64 px strip each (`airdraw/game/session_ui.py`). The secret is routed in exactly one pure place, `compose_call_views` / `CallViews.compose` (`word_owner(role)`: host in role DRAW, shared in role GUESS). The owner view gets the word strip ("YOUR WORD" + target, and "CARD N" with a deck). The other view gets the hidden strip "<drawer> is drawing - word hidden", built without target or card_no. Outside PLAYING (and during the intro, since `call_word_args` passes the target only while PLAYING) both strips are the same neutral one. `GameView.render` and `game_view_args` never get the target. The deck is optional (`needs_deck`: only `--ui classic` role guess). `--share-cover on` (default) puts the host window topmost exactly over the shared one (the host leads, the shared one follows via `sync_call_windows` every 0.5 s; both are kept off the partner's video region by `warn_overlap`). `off` means side by side or stacked, with a startup warning (`call_window_layout`). Closing either window quits. The terminal line in role guess never prints the word. `--record` records the shared view including its strip. Leak limits: the host can move the cover or use WhatsApp's share preview.
- **Sound ducking**: our own beeps reach the loopback and the mic, so `VoiceListener.duck(ms)` mutes the VAD during a sound plus a 120 ms tail. An utterance already in progress is FROZEN (audio kept, hangover not advanced), not cut, so a real guess over a beep is not lost.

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

### Table A: Camera alone (scripts/bench/bench_camera.py, no processing)

| Config | Reported FOURCC | Reported FPS | Measured delivery fps | Read median (ms) | Read p95 (ms) | Exposure |
|---|---|---|---|---|---|---|
| default | YUY2 | -1 | 10.0 | 96.4 | 112.3 | -6 (auto -1) |
| MJPG | YUY2 (MJPG not honoured) | -1 | 10.0 | 96.3 | 112.5 | -6 (auto -1) |
| MJPG + 30 fps | YUY2 (MJPG not honoured) | 30 | 10.0 | 96.4 | 112.6 | -6 (auto -1) |

Lighting: current room lighting, time of run: 17:52 local. Auto exposure -1 means the driver did not report it.

### Table B: End-to-end (play.py, same lighting, ~60 s, hand moving)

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

### Table D: Auto-exposure check (scripts/bench/bench_camera.py, default config, 8 s, ~18:15)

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

Method: hold each pose ~15 s with its label key (1 draw, 2 hover, 3 palm, 4 no hand), then 0; run `scripts/eval/analyze_gestures.py` with a 500 ms grace per segment.

Partial result already logged (`results/gestures/log_debounce3_hyst.csv`, only hover and none were labelled):

| Gesture | Frames | Raw acc. | Debounced acc. | Raw flicker/min | Debounced flicker/min |
|---|---|---|---|---|---|
| hover | 115 | 28.7% | 27.8% | 50.3 | 20.1 |
| none | 33 | 100.0% | 100.0% | 0.0 | 0.0 |

Full run, all 4 gestures (run 1, `results/gestures/log_run1_distance.csv`, 18:2x, brighter room, distance method + hysteresis, debounce 3):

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

Method: while labelling, `play.py` now also saves every frame's image + 3D world landmarks (`results/gestures/landmarks_<tag>.npz`). `scripts/eval/eval_gestures_offline.py` replays one recording through every variant without the camera, so all variants are compared on identical frames. Only MediaPipe's detection confidence needs a separate recording.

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

### Shared pipeline (`airdraw/ml/strokes.py`)
- Why: air drawings (raw pixel coords + timestamps) go through `simplify_like_quickdraw` (align top-left, scale longest side to 255, 1 px resample, RDP eps 2.0), so both sources end in identical `[[xs],[ys]]` 0-255 strokes. Quick, Draw! data is NOT re-simplified.
- One `rasterize()` for both: 288 px canvas (pad 16), anti-aliased lines of width 16 units, centred by bounding box, INTER_AREA down to 28x28 (~1.6 px lines).
- Test: an air-format drawing vs the same shape pre-simplified gives rasterize IoU 0.919.
- `truncate(frac)` is prepared for the Day 5 early-guess test. Sanity grid: `results/training/samples.png`.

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

Training curve (`results/training/cnn_curve.csv`):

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

## Day 3: live guesses and rounds

What was added: `airdraw/ml/classifier.py` (`LiveClassifier`: simplify + RDP + rasterize = stage `preprocess`, CNN forward = stage `cnn`, top-3 softmax), `airdraw/game/rounds.py` (20 s round; the AI "locks" when top-1 is the target with p >= 0.5 for 3 consecutive classifications; the friend wins via key `y`, no speech yet) and a round mode in `play.py`. The classifier only runs on frames where the drawing changed (`Drawing.version`). Model: Day 2 `models/cnn_28.pt` (30 classes, no augmentation), torch default threads.

Rounds are saved to `data/air_rounds/*.ndjson` (with `guess_history`). They are BIASED (the player sees the live guesses and adapts the drawing to them), so they are NOT the frozen air test set; that stays `data/air/` (27 drawings, never used for training).

### Table E: End-to-end latency, 4 configs (median / p95 ms, first 30 samples skipped)

Same code except the classifier; DSHOW + MJPG/30 request (driver stays on YUY2), 640x480, auto exposure. Runs: Day 1c baseline 18:58; threaded cls ~20:57-21:02 (incl. 12 rounds); threaded nocls 21:02-21:10; sync cls 21:11-21:12 (incl. 4 rounds).

| Config | n frames | Loop fps | Camera fps | Dropped | frame_total | capture | hand_tracking | logic | render | preprocess | cnn | Frames with a classification |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Day 1c baseline, threaded, no cls | 1579 | 16.6 | 15.7 | 0% (0/1579) | 63.6 / 65.7 | 34.6 / 38.7 | 19.4 / 23.4 | 0.2 / 0.2 | 6.3 / 11.8 | - | - | - |
| threaded, no cls | 8171 | 16.6 | 15.6 | 0.32% (26/8197) | 63.6 / 65.6 | 35.3 / 39.0 | 19.6 / 34.6 | 0.1 / 0.2 | 6.4 / 9.7 | - | - | - |
| threaded, cls | 5144 | 16.6 | 15.7 | 0.23% (12/5156) | 63.5 / 68.6 | 31.0 / 38.6 | 22.0 / 40.9 | 0.1 / 0.2 | 7.1 / 9.6 | 2.3 / 7.2 | 1.2 / 1.5 | 33.2% (1716/5174) |
| sync, cls | 1184 | 16.6 | 15.6 | 0% (0/1184) | 63.6 / 68.6 | 30.3 / 38.6 | 22.0 / 40.5 | 0.1 / 0.2 | 7.1 / 9.1 | 2.6 / 5.6 | 1.2 / 1.5 | 32.7% (397/1214) |

The last column is raw sample counts (n preprocess / n frame_total, warm-up included). Extra numbers (post warm-up): frame_total p99 81.4 (nocls) / 82.4 (threaded cls) / 82.3 (sync cls) ms; frames over 80 ms: 1.3% / 2.1% / 2.0%. One-off stalls of 1196 ms (nocls) and 829 ms (threaded cls). Mean hand_tracking: 20.8 (baseline) / 21.5 (nocls) / 24.3 (threaded cls) / 25.1 (sync cls) ms. Classifier cost per classification (mean): preprocess 3.1 ms + cnn 1.3 ms (preprocess = 70%); amortised over all frames 1.4 ms/frame. Duplicates 0 in all runs; frame_age median 0.1 ms (threaded).

### Table F: Preprocess cost vs drawing size (replay)

Method: the 43 drawings in `data/air` (27) and `data/air_rounds` (16), median 156 points (range 19-361). Each is replayed progressively: `LiveClassifier.classify` on the first k points for k = 10, 20, ... plus the full drawing (699 prefixes), 3 repeats per prefix (median kept), 20 warm-up calls. Offline (no camera, no MediaPipe running), so absolute numbers are slightly lower than live under CPU contention.

| Points | Prefixes | preprocess median / p95 (ms) | preprocess max (ms) | cnn median (ms) |
|---|---|---|---|---|
| 1-50 | 207 | 2.3 / 3.7 | 5.6 | 1.3 |
| 51-100 | 169 | 3.8 / 6.2 | 7.8 | 1.4 |
| 101-150 | 138 | 5.1 / 8.1 | 10.6 | 1.5 |
| 151-200 | 89 | 6.2 / 10.9 | 13.4 | 1.4 |
| 201-250 | 48 | 7.6 / 11.9 | 13.3 | 1.5 |
| 251-300 | 29 | 7.7 / 16.2 | 16.9 | 1.5 |
| 301-400 | 19 | 10.5 / 18.5 | 19.5 | 1.6 |

Linear fit over all prefixes: preprocess ~ 1.6 ms + 0.030 ms per point; cnn flat at 1.3-1.6 ms. On the 7 drawings over 250 points, `prepare` (align, scale, resample, RDP) takes 4.6 ms and `rasterize` 1.1 ms, so simplification, not drawing the 28x28 image, dominates.

### Table G: Rounds (16 rounds, 2 sessions)

Rounds 1-12: threaded session; 13-16: sync session. `t_first_correct` = first time top-1 was the target (round clock, includes the pause before the first pen-down); "after draw start" subtracts `t_draw_start_ms`. `t_lock` = AI win time.

| # | Run | Target | Outcome | Round time (s) | t_first_correct (s) | t_lock (s) | First correct after draw start (s) | % points at first correct | Points | AI final top-1 (p) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | threaded | dog | ai | 12.3 | 12.2 | 12.3 | 6.0 | 98% | 103 | dog (0.70) |
| 2 | threaded | cat | time_up | 20.0 | 16.7 | - | 14.7 | 78% | 245 | bird (0.42) |
| 3 | threaded | crown | ai | 8.5 | 8.4 | 8.5 | 3.1 | 96% | 54 | crown (0.83) |
| 4 | threaded | cloud | time_up | 20.0 | - | - | - | - | 182 | umbrella (0.98) |
| 5 | threaded | eyeglasses | ai | 8.0 | 6.9 | 8.0 | 2.4 | 69% | 59 | eyeglasses (0.92) |
| 6 | threaded | cloud | ai | 6.0 | 5.9 | 6.0 | 3.4 | 96% | 52 | cloud (0.70) |
| 7 | threaded | smiley face | ai | 7.5 | 5.2 | 7.5 | 2.1 | 51% | 41 | smiley face (0.88) |
| 8 | threaded | cup | ai | 5.8 | 4.6 | 5.8 | 1.2 | 50% | 40 | cup (0.64) |
| 9 | threaded | eyeglasses | friend | 14.1 | 4.7 | - | 0.8 | 56% | 27 | moon (0.79) |
| 10 | threaded | crown | ai | 12.7 | 7.6 | 12.7 | 4.9 | 46% | 156 | crown (0.71) |
| 11 | threaded | moon | ai | 5.3 | 4.3 | 5.3 | 0.1 | 16% | 19 | moon (0.85) |
| 12 | threaded | cat | ai | 19.9 | 19.7 | 19.9 | 16.8 | 99% | 199 | cat (0.83) |
| 13 | sync | tree | ai | 6.6 | 6.5 | 6.6 | 3.1 | 96% | 55 | tree (0.52) |
| 14 | sync | bird | ai | 16.3 | 3.6 | 16.3 | 0.4 | 5% | 145 | bird (0.53) |
| 15 | sync | eye | ai | 6.7 | 4.7 | 6.7 | 2.1 | 64% | 56 | eye (0.93) |
| 16 | sync | pear | ai | 4.4 | 4.0 | 4.4 | 1.1 | 76% | 25 | pear (0.75) |

| Scope | Rounds | AI wins | Friend wins | Time up | AI win rate | Median t_lock (s) | Median % points at first correct |
|---|---|---|---|---|---|---|---|
| threaded | 12 | 9 | 1 | 2 | 75% | 8.0 | 69% (n=11) |
| sync | 4 | 4 | 0 | 0 | 100% | 6.6 | 70% (n=4) |
| all | 16 | 13 | 1 | 2 | 81% | 7.5 | 69% (n=15) |

Median time from first drawn point to first-correct (AI-win rounds): 2.4 s. Median gap first-correct to lock: 1.0 s (max 12.8 s, round 14: right after 7 points, then p stayed below 0.5 or flickered until 16.3 s).

The 3 rounds without an AI win:
- cloud (round 4, time up): never top-1 correct; AI said umbrella at p = 0.98 (confidently wrong). A second cloud round was won in 6.0 s.
- cat (round 2, time up): top-1 correct at 16.7 s (78% of points) but never held p >= 0.5 for 3 classifications; final guess bird, p = 0.42. A second cat round was won at 19.9 s, 0.1 s before the limit.
- eyeglasses (round 9, friend won at 14.1 s): the AI was top-1 correct at 4.7 s (15 of 27 points), then switched to moon (p = 0.79) and never locked.

### Day 3 interpretation
- **The classifier does not cost FPS here, but these runs cannot show it.** All four configs are camera-limited at 15.6-15.7 fps (64 ms period; auto exposure again, see Day 1b): loop fps is 16.6 and frame_total median 63.5-63.6 ms in all four. Busy time per frame with the classifier on is about hand_tracking 22.0 + render 7.1 + logic 0.1 + 1.4 amortised classifier = ~31 ms, ~48% of the 64 ms period; the rest is capture wait (35.3 -> 31.0 ms with the classifier on, which is where the added work was absorbed). At a 30 fps camera (33 ms period) the same ~31 ms leaves ~2 ms headroom, so that is where the classifier cost, and threading, would start to matter. Not measured; needs a fixed-exposure run.
- **Threaded vs sync: no difference, again.** frame_total 63.5 vs 63.6 ms, p95 68.6 vs 68.6, loop fps 16.6 vs 16.6, dropped 0.23% vs 0%. Same reason as Day 1b: processing (~31 ms) still fits inside the camera period (64 ms). The sync run is short (n=1184, 73 s), so small differences would be invisible anyway. The Day 1b deferred question stays open until a 30 fps run.
- **Preprocessing, not the CNN, is the classifier cost.** Live: preprocess 2.3 ms median (mean 3.1) vs cnn 1.2 ms; preprocess grows with drawing size (1.6 ms + 0.03 ms/point; 10.5 ms median and 18.5 p95 at 300+ points) while cnn stays flat. About 70% of classifier time is preprocess and ~80% of that is the Python simplification. For Day 6, optimise the stroke preprocessing (incremental simplification, or classify less often for long drawings) and not only ONNX for a 1.3 ms CNN. The worst case measured (19.5 ms at 361 points) fits the 64 ms period but would be ~60% of a 33 ms budget.
- **hand_tracking got slower with the classifier on:** median 19.6 -> 22.0 ms, mean 21.5 -> 24.3 ms, p95 34.6 -> 40.9 ms (threaded nocls vs cls; sync cls same). This is across all frames, not only the 33% with a classification, so it is not the classifier call itself. Candidate causes: torch's thread pool competing with MediaPipe for cores, or run/condition differences. Not tested (`--threads 1` exists as a flag). Run-to-run spread is already large: nocls p95 was 34.6 vs 23.4 in the 97 s baseline.
- **Rounds:** the AI wins most rounds (13/16, 81%; 4 sync rounds say nothing about sync vs threaded). Median 2.4 s from first drawn point to first-correct and 7.5 s to lock. Distinctive shapes won fast (moon, cup, eyeglasses, smiley face, pear); dense or ambiguous ones were slow or failed (cat, cloud, dog, bird). Two of three failures were confident (cloud -> umbrella 0.98, eyeglasses -> moon 0.79), so a 0.5 threshold alone does not protect against wrong guesses: Day 5 calibration matters. Player note: in these failed rounds the drawing itself was poor (the player's own judgement); with a clean drawing the guess was right every time. So these are partly drawing errors, not only model errors, but a confident wrong guess on a sloppy drawing is exactly what calibration should catch.
- **"% of drawing at first correct" is a weak early-guess measure so far:** it is censored (a round ends at lock, so n_points is the drawing at lock, pushing the fraction toward 100% when the lock follows first-correct closely), and first-correct can be a blip on very few points (moon: 3 points; bird: 7 points, then 12.8 s to lock). The real early-guess comparison (Day 5) should replay frozen drawings with `truncate(frac)`. The 69% median here is descriptive only.
- **Sample sizes:** 16 rounds, 12 distinct targets (cat, cloud, crown, eyeglasses twice), one player who adapts to the live guess display. Anecdotes, not measurements.

### Day 3 data notes (provenance)
- `results/live/latency_*_threaded_cls.csv` (21:02) covers ONE run: 5174 frames at ~60 ms = ~312 s, so it started ~20:57, consistent with the first round drawing at 20:58:53 and the last at 21:01:58. The `*_threaded_cls` gestures CSV (665 bytes, 22 rows) and landmarks npz (2.4 KB) date from 20:55, an earlier short session with the same tag that was not overwritten; they are not part of this run and are not used.
- The nocls run (21:02-21:10, 8201 frames = 494 s) and the sync run (21:11-21:12, 1214 frames = 73 s) do not overlap. Sync-session round files: tree, bird, eye, pear.
- `data/air_rounds/` holds one file per target word; repeated targets append.

## Day 4: smoothing, augmentation, air-vs-screen gap

### Protocol
- **Dev** = `data/air_rounds` (16 truncated live-round drawings): used to choose the smoothing filter and to set augmentation magnitudes. **Test** = `data/air` (90 drawings, 3 per class, all 30 classes, made in plain drawing mode, frozen): report only, never tuned on. 95% Wilson CIs everywhere; paired comparisons use exact McNemar and a paired bootstrap (10k resamples, seed 0).
- Smoothing is applied offline to the saved RAW strokes (`airdraw.tracking.filters.smooth_strokes`) before the shared simplification, so every filter sees the identical drawing. Raw data: `results/air_eval/eval_cnn_28*.csv`, summaries `results/air_eval/summary_cnn_28*.md`, paired analysis `results/air_eval/paired_cnn_aug.md/.csv`.

### Headline (filter none)
| Model | QD test top-1 (n=30000) | Air test top-1 (n=90) | Gap QD - air [approx 95% CI] | Air dev top-1 (n=16) |
|---|---|---|---|---|
| `cnn_28` (Day 2 baseline) | 92.8% [92.5, 93.1] | 92.2% (83/90) [84.8, 96.2] | +0.6 pp [-3.4, +8.0] | 81.2% (13/16) [57.0, 93.4] |
| `cnn_28_aug` (air-style augmentation) | 93.0% [92.7, 93.3] | 95.6% (86/90) [89.1, 98.3] | -2.6 pp [-5.3, +3.9] | 68.8% (11/16) [44.4, 85.8] |

Gap CI = QD point estimate minus the air Wilson interval (the QD CI is +-0.3 pp and negligible next to the air one). Top-3 on air test: 97.8% for both. Mean p(true) on air test: 0.902 vs 0.908.

### Smoothing (baseline `cnn_28`, top-1; `none` selected on dev, so test rows are report-only)
| Filter | Dev (n=16) | Test (n=90) | Test preds changed vs none |
|---|---|---|---|
| none | 81.2% | 92.2% | 0/90 |
| oe_display (display One Euro) | 75.0% | 93.3% | 3/90 |
| oe_strong | 56.2% | 93.3% | 4/90 |
| oe_xstrong | 6.2% | 43.3% | 47/90 |
| ma5 (moving average, 5 pts) | 68.8% | 92.2% | 4/90 |
| gauss128 | 62.5% | 90.0% | 6/90 |

Full grid (ma3/ma9, gauss64/256) in `results/air_eval/summary_cnn_28.md`. Mild filters (oe_display, ma3, gauss64) change 0-4 of 90 predictions with mixed sign; stronger ones erase real corners and cost accuracy (oe_xstrong collapses to 43%). The augmented model behaves the same way (none selected on dev too). Smoothing does not help here.

### Air vs Quick, Draw! stroke statistics (`scripts/data/air_stats.py`, median)
| Metric | air dev (n=16) | QD train sample (n=1500) | air test, reference only (n=90) |
|---|---|---|---|
| Jitter RMS, simplified (0-255 units) | 0.44 | 0.30 | 0.51 |
| Strokes per drawing | 1.5 | 3 | 2 |
| Points per stroke, simplified | 19.8 | 11.4 | 23.8 |
| Ink length, simplified | 617 | 913 | 1073 |
| Aspect ratio w/h | 1.52 | 1.13 | 1.13 |
| Stroke ends turning > 45 deg (hooks) | 34.8% | 8.1% | 48.8% |

Air strokes have about 1.5x the jitter, about 2x the points per stroke, fewer strokes and far more hooked stroke ends (pen up/down lag) than QD. Test-set reference numbers moved when the set grew from 27 to 90 drawings: jitter 0.54 -> 0.51, strokes 2.0 [1,3] -> 2.0 [1,4], points/stroke 25.5 -> 23.8, ink 1075 -> 1073, aspect 1.27 -> 1.13, hooks > 45 deg 48.0% -> 48.8%. Same picture; the dev set (truncated rounds) has less ink and a wider aspect than test, a hint that dev is not representative of the test drawings. Magnitudes were NOT re-tuned to these (test stays report only).

### Augmentation design (`airdraw/ml/augment.py`, `configs/augment.json`, `models/cnn_28_aug.pt`)
- **Where:** on the strokes, BEFORE `simplify_like_quickdraw`, then the unchanged shared rasterizer. Noise is added in the "raw" domain and shaped by RDP exactly as real fingertip noise is: jitter under ~2 units is flattened by RDP, larger jitter survives as extra corners. Augmenting after simplification or on the 28x28 image would skip that interaction and teach a noise distribution the test data never shows.
- **Components** (per drawing, ranges sampled uniformly): global affine (p 0.8: rotation +-10 deg, scale 0.85-1.15 per axis, shear 0.15); tiny-stroke drop (p 0.05); pen-up-lag connector segment between strokes (p 0.25); end hooks (p 0.4, 3-12 units, up to 60 deg) and end trims (p 0.1); resample at camera-like frame spacing 4-10 units; low-frequency wobble (p 0.7, amplitude 0.5-3, scale 25-70 units); per-point jitter (p 0.9, sigma 0.3-1.0).
- **Magnitudes from dev stats only** (`results/air_eval/air_stats.md`): jitter 0.44 vs 0.30, frame spacing from the 9.6-unit raw step, hook rate 35% vs 8%. Examples: `results/training/augment_examples.png`. Not modelled: the wider air aspect ratio (scale range is shared by x and y).
- **Cost:** training ~35 min vs ~22 min; inference cost identical (same CNN).

### Paired comparison, filter none
| | aug correct | aug wrong |
|---|---|---|
| **Air test (n=90)**: baseline correct | 83 | 0 |
| baseline wrong | 3 | 4 |
| **Air dev (n=16)**: baseline correct | 11 | 2 |
| baseline wrong | 0 | 3 |

- **Test:** 3 discordant, all in favour of aug (duck -> bird 0.81 fixed to duck 0.55; eye -> moon 0.60 fixed to eye 0.41; mug -> cup 0.48 fixed to mug 0.47). Exact McNemar p = 0.25, not significant (3-0 is the most extreme split three discordant pairs allow, and it still cannot reach p < 0.05). Mean p(true) +0.006, bootstrap 95% CI [-0.008, +0.021].
- **Dev:** 2 discordant, both in favour of baseline (bird -> star 0.43, tree -> lightning 0.45), McNemar p = 0.50. Mean p(true) -0.046, CI [-0.115, +0.028].
- The three test fixes are at p(true) 0.41-0.55: marginal flips, not confident wins.

### Error analysis (air test, filter none)
- **Baseline (7 errors):** duck -> bird x2, mug -> cup, and 4 singletons (car -> cloud, cup -> ladder, eye -> moon, mug -> fish). **Aug (4 errors):** car -> ice cream, cup -> ladder, duck -> bird, mug -> bird.
- 6/7 baseline and 4/4 aug errors have a true class inside the confusable pairs (cat/dog, cup/mug, apple/pear, car/van, bird/duck; 30/90 of the test set), concentrated in cup, mug, duck and car. But only 3/7 (baseline) and 1/4 (aug) are the partner-class confusion itself; the rest scatter (cup -> ladder, mug -> fish, car -> cloud).
- Per class, air accuracy loosely tracks QD difficulty (correlation of per-class air top-1 with QD per-class test accuracy: 0.56 baseline, 0.61 aug). The weakest QD classes (bird 72%, cup 72%, mug 79%) include two of the air error classes, though air bird was 3/3. With n=3 per class these are anecdotes. Detail: `results/air_eval/paired_cnn_aug.md`.

### Interpretation (honest)
- **The air-vs-screen gap on this player's deliberate drawings is about 0 pp** (+0.6 baseline, -2.6 aug; both CIs span 0 and are wide, roughly -5 to +8 pp). The claim is "no measurable gap at n=90"; a gap of a few pp cannot be ruled out.
- **Smoothing does not help and stays display-only.** Fingertip points are already sparse (about 5 units per frame) and RDP (eps 2) removes most jitter; filters mostly round real corners. No filter beat none on dev, and on test mild ones moved 0-4 predictions with mixed sign.
- **Augmentation: +3.3 pp on test (86 vs 83 of 90), McNemar p = 0.25, not significant**; three marginal flips. Dev goes the other way (-12.5 pp, 2 drawings, p = 0.5, n=16 truncated). Honest summary: no evidence either way. QD accuracy is unchanged (93.0 vs 92.8, within CI), so there is no cost on screen drawings.
- **Decision for the live app: `cnn_28_aug.pt` is the default.** On the 90 clean test drawings it has zero regressions (0 baseline-only wins), equal QD accuracy, identical latency, and its training distribution matches the measured air stats. The dev result is the counter-evidence, but it is 2 drawings on 16 truncated, player-adapted rounds. `cnn_28.pt` stays selectable via `--model`. The Day 5 truncation replay will compare both on frozen partial drawings (the situation dev represents); if aug is worse there, switch back.
- **Caveats:** one player; test drawings were made deliberately for the test set (cleaner than hurried live drawings); the first 27 test drawings existed before the augmentation magnitudes were set (the magnitudes come from dev stats only, but the order of events is on record); 3 per class; CIs wide.

## Day 5: stroke model, early-guess comparison, voice race

### Stroke-sequence model (GRU, `airdraw/ml/seq.py`, `scripts/train/train_rnn.py`)
- **Input:** the SAME `prepare()` output as the CNN (aligned, scaled to 0-255, 1 px resample, RDP eps 2), encoded per point as `[dx, dy, new_stroke, x, y]` (all /255). The first point of the drawing carries the pen flag too, so a prefix of a drawing encodes exactly like a shorter drawing. Capped at 100 points (keep the first 100), which covers 99% of Quick, Draw! (p99 = 97-99 points; 0.85-0.95% of drawings truncated; median 35-36 points, 3 strokes).
- **Architecture:** causal 2x Conv1d (64 ch, kernel 5) + 2-layer GRU (hidden 128) + dropout 0.3 + linear. 199,646 params vs the CNN's 127,486. Loss on the last valid state of the full drawing only. AdamW wd 1e-4, OneCycle max lr 3e-3, batch 256, length-bucketed batches, 6 epochs (best epoch = last).
- **Same data:** the Day 2 split (180k / 30k / 30k) was verified bit-exactly: row order, key_ids and labels match; 256 rasters per split are bit-identical.
- **Training cost:** 406 s/epoch clean (2435 s total), 634 s/epoch with augmentation (3805 s).
- Raw: `results/training/rnn_metrics.json`, `results/training/rnn_metrics_aug.json`, `results/training/train_rnn*.log`.

### Air-vs-screen for both model types (filter none)
| Model | QD test top-1 / top-3 (n=30000) | Air test top-1 (n=90) [95% CI] | Air test top-3 | Gap QD - air | Batch-1 median, 16 threads |
|---|---|---|---|---|---|
| `cnn_28` | 92.8% / 98.9% | 92.2% (83/90) [84.8, 96.2] | 97.8% | +0.6 pp | 1.37 ms |
| `cnn_28_aug` | 93.0% / 98.9% | 95.6% (86/90) [89.1, 98.3] | 97.8% | -2.6 pp | 1.79 ms |
| `rnn_seq` | 91.3% / 98.6% | 67.8% (61/90) [57.6, 76.5] | 93.3% | +23.5 pp | 9.53 ms (36 pts), 22.3 ms (100 pts) |
| `rnn_seq_aug` | 91.1% / 98.5% | 84.4% (76/90) [75.6, 90.5] | 96.7% | +6.7 pp | 9.13 ms (36 pts), 21.7 ms (100 pts) |

Latency is the model forward only (50 warm-up + 500 timed calls, no packing, random input of the stated length). 1 thread: GRU aug 4.9 ms (36 pts) / 12.6 ms (100 pts), CNN aug 2.2 ms. Gap CI = QD point estimate minus the air Wilson interval. Raw: `results/air_eval/summary_{cnn_28,cnn_28_aug,rnn_seq,rnn_seq_aug}.md`.

**Paired, air test (`results/air_eval/paired_gru.md`):**
| Comparison | Discordant | Exact McNemar | Mean p(true) diff [bootstrap 95% CI] |
|---|---|---|---|
| `rnn_seq` vs `rnn_seq_aug` | 19 fixed by aug, 4 broken | p = 0.0026 | +0.150 [+0.087, +0.215] |
| `cnn_28_aug` vs `rnn_seq_aug` | 12 CNN-only, 2 GRU-only | p = 0.013 | -0.130 for GRU [-0.192, -0.074] |
| `cnn_28_aug` vs `rnn_seq` | 27 CNN-only, 2 GRU-only | p < 0.0001 | -0.280 for GRU [-0.362, -0.199] |

**Smoothing (report-only on test; `none` selected on dev).** The clean GRU gains from it: ma3 / ma5 / gauss64 / gauss128 80.0%, oe_strong 81.1% (+12 to +13 pp over 67.8%), with 19-26 of 90 predictions changed. After augmentation the best filter (gauss128, 85.6%) is only +1.2 pp over none and oe_display is worse (81.1%): same pattern as the CNN. Smoothing patches a model that has not seen air data; augmentation makes it redundant.

**Interpretation.**
- The rasterizer is a built-in noise filter. Air strokes have about 2x the points per stroke, 1.5x the jitter and many more hooked stroke ends and joined strokes (Day 4 stats); a 28x28 image blurs these away, a point-sequence model reads each one directly. Result: the clean GRU loses 23.5 pp on air (CI roughly +15 to +34) while the CNN loses nothing measurable. Quick, Draw! accuracy is similar (91.3% vs 92.8%), so the gap is a domain-shift problem that the image representation hides, not a capacity problem.
- Training the GRU with the same Day 4 augmentation (magnitudes set from dev stats, NOT retuned for the GRU) closes 72% of the gap (+23.5 to +6.7 pp; 61 to 76 of 90 correct; p = 0.0026) at no QD cost (91.3 vs 91.1%, within CI). The same augmentation gave the CNN only +3.3 pp (not significant), because the CNN had little to fix.
- Even augmented, the GRU is behind the CNN (76 vs 86 of 90, p = 0.013) and about 5x slower at typical length (9.1 vs 1.8 ms).
- **Caveat on dev rows:** the dev set grew from 16 to 22 drawings with the Day 5 rounds, so dev rows are NOT comparable between the GRU runs (and the CNN dev rows are n=16). The test set is the same 90 drawings for all four models.

### Early-guess comparison (`scripts/eval/eval_early.py`, `results/early_guess/summary.md`, plot `results/early_guess/curve.png`)
**Protocol.** Raw prefixes of each drawing by points at 5% steps (20 steps), each prefix fully re-preprocessed through the model's live `classify()` like the running app (not a mask on the final raster). Air = frozen test set (n=90, primary axis = % of points; a drawing-time axis is also in the summary). QD reference: 50 per class (n=1500, seed 0) through the same live path; its top-1 at 100% agrees with the Day 2 rasters on 99.5% of drawings (8/1500 and 7/1500 differ). Sanity check: the 100% point reproduces Day 4 per drawing for all four models (0 top-1 mismatches, max |p(true) diff| 1e-5). f_stable = smallest prefix after which the prediction stays correct; "never" = wrong at 100%.

| Model | Set | AUC top-1 | Top-1 @25 / 50 / 75 / 100% | Median f_stable | Stably correct by 25 / 50 / 75% |
|---|---|---|---|---|---|
| `cnn_28` | air (n=90) | 0.523 | 20.0 / 51.1 / 80.0 / 92.2% | 57% | 14 / 44 / 76% |
| `cnn_28_aug` | air | 0.528 | 16.7 / 51.1 / 81.1 / 95.6% | 55% | 13 / 47 / 78% |
| `rnn_seq` | air | 0.369 | 12.2 / 34.4 / 54.4 / 67.8% | 80% | 4 / 27 / 47% |
| `rnn_seq_aug` | air | 0.437 | 11.1 / 43.3 / 66.7 / 84.4% | 60% | 8 / 38 / 66% |
| `cnn_28` | QD (n=1500) | 0.528 | 18.9 / 49.2 / 83.9 / 93.3% | 55% | 11 / 42 / 79% |
| `cnn_28_aug` | QD | 0.531 | 20.8 / 49.3 / 84.0 / 93.0% | 55% | 14 / 42 / 79% |
| `rnn_seq` | QD | 0.467 | 10.3 / 39.7 / 78.6 / 92.0% | 60% | 6 / 35 / 75% |
| `rnn_seq_aug` | QD | 0.461 | 11.5 / 39.9 / 79.3 / 90.5% | 60% | 7 / 35 / 76% |

Median f_stable is over the drawings that end up stably correct only (air n = 83 / 86 / 61 / 76), so read it together with the last column.

**Paired, air test, points axis (f_stable earlier / later, exact sign test; checkpoints by McNemar):**
- `cnn_28` vs `cnn_28_aug`: 20 vs 22 earlier, 48 ties, p = 0.88. Augmentation does not change when the CNN gets it right.
- `rnn_seq` vs `rnn_seq_aug`: aug earlier on 45, clean earlier on 19 (26 ties), p = 0.002.
- `cnn_28_aug` vs `rnn_seq_aug`: CNN stable earlier on 62, GRU on 16 (12 ties), p < 0.001. At 75% drawn the CNN has 15 extra correct vs 2 (p = 0.002).

**Conclusion.** The sequence model does NOT guess earlier. The hypothesis "a model that sees strokes in order recognises a drawing sooner" does not hold here, even on clean Quick, Draw! (median stable 60% vs 55%; AUC 0.46-0.47 vs 0.53). Both architectures need about half the drawing; on air the CNN is ahead at every checkpoint from 50% on. Candidate reasons (not tested): the GRU was trained on full drawings only (no intermediate-step loss), and a partial raster looks like a plausible smaller drawing to the CNN. "Confident wrong" (top-1 wrong with p >= 0.5 at some prefix) occurs on 80-89 of 90 air drawings for every model (CNN aug 80, GRU clean 89), mostly at 5-10% drawn when a single stroke looks like a line or circle; this is why the lock rule needs 3 consecutive classifications. Median lock (game rule) is at 50-55% of the points for the CNNs.

### Voice guessing (`airdraw/game/speech.py`, `airdraw/game/matching.py`, `configs/synonyms.json`)
**Design.** `sounddevice` microphone thread; own energy VAD (cuts an utterance at a pause); faster-whisper, int8, CPU, English, greedy decoding, `initial_prompt` listing the 30 categories. A `no_speech_prob > 0.6` rejection was added after a hum made the primed model hallucinate "the sun, the sun". The matcher maps a transcript to a category: plurals, synonyms (`configs/synonyms.json`), n-grams ("ice cream", "smiley face"), last mention wins, fuzzy matching only for words of >= 4/5 letters, confusable pairs (cup/mug, cat/dog, car/van, apple/pear, bird/duck) never mapped into each other, homophones not mapped. Tests: `tests/test_matching.py`, `tests/test_vad.py`.

**STT benchmark on the user's real voice** (`scripts/bench/bench_stt.py`, 38 recorded utterances, cpu_threads 2, beam 1, int8, no camera running; `results/stt/stt_bench.md`):
| Model | Match acc | Raw acc | STT median / p95 (ms) | Load (ms) |
|---|---|---|---|---|
| `tiny.en` | 76.3% | 73.7% | 872 / 1096 | 2020 |
| `base.en` | 68.4% | 65.8% | 1837 / 2253 | 1191 |
| `small.en` | 65.8% | 63.2% | 7107 / 7613 | 3234 |

Match acc = the matcher's category equals the expected word; raw acc = normalised transcript equals it. Load time may include a first-run download, so it does not rank the models. Memory (RSS) was not recorded (n/a).

**Decision: `tiny.en`**: most accurate and fastest. Bigger models second-guess short words ("tree" -> "Three." for base and small, "star" -> "Stache." -> moustache for small). With n=38 and one speaker the accuracy differences are not statistically solid, but the 8x latency of `small.en` alone rules it out for a 20 s round.

**Miss patterns (tiny.en has 9 of 38 wrong):**
- Short one-syllable words: key ("Go to the river."), mug ("Muck."), car ("Of course."), van ("Finn."), pear ("Fish."), glasses ("Bless us."). The same words fail at the larger sizes (bird "But..."/"Burt.", hat "Head.", pear "Piff."/"Bef.").
- `dog` -> "Duck." at every model size. Since `duck` is a category this is a WRONG guess, not a silent miss.
- "dog, no, cat" -> "Duck, no." at every size: the VAD cut at the pause and the corrected word was lost.
- "I think it's a car" -> "I think it's a cough." (tiny), "I think I took off." (small).

**Voice rounds in the live game** (13 rounds, `results/live/voice_rounds_debounce3_hyst_mjpg_fps30_threaded_cls_voice_tiny.en.csv`):
| | Day 3 (friend = key press) | Day 5 (friend = voice, `tiny.en`) |
|---|---|---|
| Rounds | 16 | 13 |
| AI wins | 13 | 2 (eyeglasses, ladder) |
| Friend wins | 1 (+2 time up) | 11 (all via voice) |
| Median time to friend's correct word | n/a | 6.8 s (range 2.1-14.1 s) |
| In-game STT per utterance, median of per-round medians | n/a | 606 ms (range 566-682 ms) |
| Utterances / wrong guesses / late utterances | n/a | 30 / 2 / 0 |

The two wrong guesses were mis-hearings ("tree" in the house round, "tree" in the moustache round) and the friend still won both rounds after correcting. The race flipped from 13/16 for the AI to 11/13 for the friend, but these are not the same experiment: in Day 3 the friend only pressed a key (no recognition error, no speaking time) and the drawings differ. Small n, one player; a plausibility check, not a statistic. Likely cause: the STT bench ran at 19:20 while the GRU training was still using the CPU (it finished at 19:30, results/training/train_rnn.log), whereas the voice rounds ran on an otherwise idle CPU; the bench latencies are therefore pessimistic, the relative ranking of the sizes is unaffected.

### Decisions
- **Live default stays `cnn_28_aug`:** more accurate on air than either GRU (95.6% vs 84.4%), about 5x faster (1.8 vs 9.1 ms at typical length), and it guesses earlier. The GRU stays selectable (`--model models/rnn_seq_aug.pt`) as a documented comparison, not a Day 6 ONNX target.
- **Whisper default: `tiny.en`** (`--whisper-size`).
- README headline: for air drawings the input representation mattered more than the architecture; a stroke model needs air-style augmentation just to approach the image model and does not deliver the hoped-for earlier guesses.

## Day 6: latency, ONNX, quantization

Goal: cut the classifier cost and the MediaPipe contention measured on Day 3 without changing predictions. Machine: AMD Ryzen 7 5800H (16 logical cores, torch default 8 threads), Windows 11, Python 3.13.15, torch 2.15.0+cpu, onnxruntime 1.31.1, onnx 1.23.2, numpy 2.5.4. Offline numbers: `results/latency/latency_bench.md` (2240 raw air prefixes from `data/air` + `data/air_rounds`, 5% point steps, timing only; 30 warm-up samples skipped per cell; variants interleaved and randomized; repeat 3, 185 s). Export: `results/latency/onnx_export.md`.

### Where the time went (`scripts/bench/profile_preprocess.py --breakdown`)
Preprocessing, not the CNN, was the classifier cost. Resampling to 1 px inflates the points 5-16x (e.g. 338 raw -> ~1600), and the old RDP issued one batch of numpy calls per split (~70 per drawing); RDP was 45-65% of preprocess. New: breadth-first batched RDP (~7.5 levels) plus batched align/round/dedupe in `airdraw/ml/strokes.py`. The output is **bit-identical** (`tests/test_strokes_equiv.py`: 2240 air prefixes, 2010 QD drawings + 10,050 prefixes, 1500 synthetic drawings, edge cases), so the training path is untouched. Air test stays 86/90 = 95.6% for torch old/new preprocess, onnx and onnx-int8 (checked). A fixed ~1.3 ms floor remains (cv2.resize 288->28 ~0.33 ms + numpy call overhead).

### Table H: Preprocess old vs new, by raw points (offline, ms)

| raw points | n | old median / p95 | new median / p95 | speedup (median) |
|---|---|---|---|---|
| 1-50 | 2597 | 1.396 / 2.230 | 1.341 / 1.752 | 1.04x |
| 51-100 | 1747 | 2.233 / 3.525 | 1.684 / 2.195 | 1.33x |
| 101-200 | 1674 | 3.188 / 5.019 | 2.004 / 2.726 | 1.59x |
| 201-300 | 492 | 4.774 / 7.301 | 2.417 / 3.152 | 1.98x |
| 301+ | 180 | 6.362 / 9.959 | 2.827 / 3.624 | 2.25x |
| all | 6690 | 2.177 / 5.576 | 1.670 / 2.709 | 1.30x |

The cost slope per point is ~3x flatter (1-50 -> 301+ points: old +5.0 ms, new +1.5 ms), so long drawings no longer spike.

### Table I: Model forward only (batch 1, median / p95 ms, >= 600 calls per cell)

| model | variant | 1 thread | 2 | 4 | default |
|---|---|---|---|---|---|
| CNN | torch | 1.681 / 2.379 | 1.371 / 1.975 | 1.327 / 3.164 | 1.008 / 3.023 |
| CNN | onnx fp32 | 0.367 / 0.475 | 0.243 / 0.402 | 0.191 / 0.298 | 0.182 / 0.362 |
| CNN | onnx int8 static QDQ | 0.403 / 0.503 | 0.282 / 0.385 | 0.230 / 0.343 | 0.218 / 0.402 |
| CNN | onnx int8 dynamic | 6.463 / 7.582 | 4.062 / 5.183 | 2.633 / 3.855 | 2.164 / 3.055 |
| GRU, short (<=36 pts) | torch | 2.950 / 5.403 | - | - | 3.857 / 7.917 |
| GRU, long (100 pts) | torch | 10.719 / 15.682 | - | - | 16.300 / 21.504 |

ONNX fp32 is 4-5x faster than torch at one thread (1.68 -> 0.37 ms) with identical predictions. Torch at 1 thread costs only +0.4 ms forward versus default; ONNX at 1 thread is 0.37-0.5 ms anyway. The GRU is slower at default threads than at 1 (16.3 vs 10.7 ms at 100 points).

### Table J: ONNX export and int8 (`scripts/train/export_onnx.py`, `cnn_28_aug.pt`)

opset 17, legacy TorchScript exporter. Static int8: QDQ, per-channel int8 weights with `reduce_range=True` (7-bit), uint8 activations, MinMax calibration on 500 stratified Quick, Draw! TRAIN images (seed 0); the air set is report only, never used for calibration.

| variant | size (KB) | max abs logit diff vs torch (QD / air) | QD test top-1 (n=30000) | QD agree w/ torch | air test top-1 (n=90) | air agree w/ torch |
|---|---|---|---|---|---|---|
| torch (.pt) | 508.6 | 0 / 0 | 92.99% | 100.00% | 95.56% | 100.00% |
| onnx fp32 | 499.8 | 1.14e-05 / 6.68e-06 | 92.99% | 100.00% | 95.56% | 100.00% |
| onnx int8 dynamic | 134.5 | 6.85e-01 / 2.70e-01 | 92.97% | 99.84% | 94.44% | 98.89% |
| onnx int8 static QDQ | 140.0 | 3.31e+00 / 5.04e-01 | 92.95% | 99.38% | 95.56% | 100.00% |

Static QDQ is 3.6x smaller but NOT faster: for a 127k-parameter CNN the Quantize/Dequantize nodes (28 of them) cost about what the int8 convolutions save. Without `reduce_range` the first static export lost ~2 pp on QD test (91.0%): u8s8 saturation on AVX2 CPUs without VNNI (the 5800H has none). Dynamic int8 uses the `ConvInteger` path and is 4-20x SLOWER than fp32 (negative result).

### Table K: End-to-end `classify()` (preprocess + forward), offline replay, 1 thread, median / p95 ms

| config | 1-50 | 51-100 | 101-200 | 201-300 | 301+ | all | preprocess / forward (median) |
|---|---|---|---|---|---|---|---|
| 1 torch + reference preprocess (Day 3 baseline) | 3.22 / 4.15 | 4.09 / 5.51 | 5.04 / 7.12 | 6.60 / 9.27 | 8.17 / 11.29 | 4.04 / 7.51 | 2.250 / 1.780 |
| 2 torch + optimized preprocess | 3.15 / 3.75 | 3.53 / 4.10 | 3.85 / 4.64 | 4.30 / 5.17 | 4.74 / 5.62 | 3.53 / 4.69 | 1.744 / 1.771 |
| 3 onnx fp32 + reference preprocess | 1.93 / 2.77 | 2.76 / 4.08 | 3.71 / 5.67 | 5.23 / 7.70 | 6.84 / 10.09 | 2.70 / 6.09 | 2.240 / 0.465 |
| 4 onnx fp32 + optimized preprocess | 1.87 / 2.33 | 2.21 / 2.71 | 2.52 / 3.25 | 2.94 / 3.79 | 3.35 / 4.25 | 2.20 / 3.26 | 1.734 / 0.462 |
| 5 onnx int8 + optimized preprocess | 1.86 / 2.33 | 2.19 / 2.71 | 2.51 / 3.17 | 2.95 / 3.80 | 3.33 / 4.19 | 2.19 / 3.22 | 1.732 / 0.452 |

Speedup vs config 1 (median): 1.00x, 1.15x, 1.49x, 1.84x, 1.85x. Headline: **4.04 / 7.51 -> 2.20 / 3.26 ms per classification (1.8x median, 2.3x p95)**. Each change is isolated (1->2 preprocess, 1->3 ONNX, 4 both, 4->5 int8).

### Table L: Live runs (median / p95 ms, first 30 samples per stage skipped)

`busy` is a new stage: time from frame received to the end of the loop iteration (includes `waitKey(1)`, ~1 ms).

| Run | hand_tracking | preprocess | cnn | render | busy |
|---|---|---|---|---|---|
| (a) torch, default threads, reference preprocess | 22.2 / 27.0 | 2.6 / 6.3 | 1.4 / 1.8 | 7.0 / 9.7 | 30.1 / 44.8 |
| (b) torch, `--threads 1`, reference preprocess | 19.2 / 22.8 | 2.4 / 4.8 | 1.8 / 2.0 | 6.6 / 8.2 | 29.5 / 34.5 |
| (c) torch, default threads, optimized preprocess | 21.2 / 25.2 | 1.9 / 2.6 | 1.2 / 1.6 | 6.6 / 8.9 | 29.7 / 37.4 |
| (d) onnx fp32, `--threads 1`, optimized preprocess | 19.1 / 22.4 | 1.9 / 2.4 | 0.5 / 0.5 | 6.6 / 8.2 | 28.0 / 30.8 |

- **Thread contention confirmed:** with torch at default threads MediaPipe is ~3 ms slower (22.2 vs 19.2 ms median); `--threads 1` brings it back to the Day 3 no-classifier level (19.6 ms).
- **Live busy time per frame: 30.1 / 44.8 -> 28.0 / 30.8 ms;** the p95 drop is the main win (no more spikes on long drawings). Day 3 had busy p95 ~45 ms.
- **FPS says nothing about our code:** the camera ran at ~10.4 fps in all four runs (dimmer light than Day 3's 15.6 fps, longer auto-exposure), loop ~9.9-10.0 fps. The busy time of 28 ms fits a 30 fps camera (33 ms) with ~5 ms headroom.
- **Caveat:** each live run is a different drawing session (classification counts 272-522), so preprocess/busy p95 differences partly reflect drawing length. The offline replay (Table K) is the controlled comparison; the live runs confirm it.
- Remaining budget: hand tracking ~19 ms + render ~6.6 ms dominate.

### Reproduce
- `scripts/train/export_onnx.py` -> `models/cnn_28_aug.onnx`, `.int8.onnx`, `.int8dyn.onnx` (local only) + `results/latency/onnx_export.*`
- `scripts/bench/profile_preprocess.py [--breakdown]`: preprocess profile
- `scripts/bench/bench_latency.py` -> `results/latency/latency_bench.{csv,md}`
- `tests/test_strokes_equiv.py` (old vs new preprocess bit-identical), `tests/test_onnx.py` (ONNX vs torch agreement)
- Live: `play.py --backend onnx --threads 1` (defaults); `--backend torch`, `--threads N`, `--reference-preprocess` reproduce the before rows. Result filenames now carry model, backend and a start timestamp (+ collision suffix).

### Decisions
- **Live default: `--backend onnx --threads 1`** with the optimized preprocess.
- int8 kept as an option for size only (3.6x smaller, not faster); dynamic int8 not used.
- Not done (output-changing, so they would need a new accuracy check): incremental caching of finished strokes, classifying less often, a smaller raster canvas, RDP without the 1 px resample. MediaPipe is the next bottleneck (GPU delegate, lite model, lower input resolution).

## Day 7: calibration, charts, demo recording

Raw: `results/calibration/calibration.{md,csv}`, `results/calibration/calibration_summary.csv`; reliability plot `docs/img/reliability.png`.

### Calibration of `cnn_28_aug` (torch backend; ONNX agrees to 1e-5)
Top-1 confidence, 10 equal-width bins; air ECE also with 5 bins (n = 90 is small). Overconf = mean conf - accuracy (positive = overconfident).

| set | n | top-1 | ECE (10 bins) | ECE (5 bins) | MCE | mean conf | overconf | NLL | Brier |
|---|---|---|---|---|---|---|---|---|---|
| qd_test | 30000 | 93.0% | 0.002 | 0.002 | 0.174 | 0.929 | -0.001 | 0.207 | 0.100 |
| air_test | 90 | 95.6% | 0.042 | 0.029 | 0.449 | 0.927 | -0.029 | 0.183 | 0.079 |

Game-rule view (single classification, full drawing): accuracy of the guesses the AI would be allowed to make (p_top1 >= t), coverage = share of drawings with p_top1 >= t, confidently wrong = wrong guesses above t. Wilson 95% CI.

| set | t | coverage | selective acc [95% CI] | confidently wrong |
|---|---|---|---|---|
| qd_test | 0.5 | 97.6% | 94.3% [94.0%, 94.6%] | 1668 |
| qd_test | 0.7 | 90.5% | 97.1% [96.9%, 97.3%] | 793 |
| qd_test | 0.9 | 79.7% | 99.1% [99.0%, 99.2%] | 213 |
| air_test | 0.5 | 95.6% | 97.7% [91.9%, 99.4%] | 2 |
| air_test | 0.7 | 90.0% | 100.0% [95.5%, 100.0%] | 0 |
| air_test | 0.9 | 80.0% | 100.0% [94.9%, 100.0%] | 0 |

Reliability bins are in `results/calibration/calibration.md`. Temperature scaling skipped (QD-test ECE 0.002 <= 0.03).

### Confidently wrong mid-drawing (from `results/early_guess/per_drawing.csv`, not recomputed)
Prefixes at 5% steps; confidently wrong = top-1 wrong with p >= 0.5 at some prefix; f = first such prefix.

| axis | drawings | ever confidently wrong | median first f | at f <= 10% | at f >= 50% | most common wrong names |
|---|---|---|---|---|---|---|
| points | 90 | 80 | 10.0% | 52 | 1 | moon 24, lightning 21, moustache 17 |
| time | 90 | 78 | 10.0% | 53 | 1 | moon 21, moustache 20, lightning 19 |

### Interpretation
- **On the full drawing the model is well calibrated.** QD ECE 0.002 (n = 30000), so no temperature scaling. Air ECE 0.029 (5 bins) / 0.042 (10 bins) with a slightly negative overconfidence (-0.029: under-confident); with 1-10 drawings in each mid bin the per-bin CIs are wide, so this is "no evidence of miscalibration", not proof.
- **The lock threshold 0.5 is reasonable at the end of a drawing:** on air it covers 95.6% of drawings at 97.7% accuracy (2 confidently wrong); 0.7 and 0.9 give 0 confidently wrong but cover 90% / 80%. On QD, selective accuracy rises 94.3% -> 97.1% -> 99.1% for 0.5 / 0.7 / 0.9.
- **Mid-drawing is where confidence misleads:** 80 of 90 air drawings are confidently wrong at some prefix, median first at 10% drawn (52 of them at <= 10%), mostly a single stroke read as moon, lightning or moustache. A single threshold check is not a safe stopping rule while drawing; the 3-consecutive-classifications rule in `airdraw/game/rounds.py` exists for this. How often the 3-frame rule itself locks on a wrong answer was not measured (the replay uses a single-step rule on a 5% grid).
- **Caveat:** air n = 90, one drawer; calibration was measured on the same test set used for the gap, nothing was fitted on it.

### Footnote: Table L (Day 6) vs the chart values
Table L quotes the in-app quit summary (busy p95 44.8 / 30.8 ms, hand_tracking p95 27.0, preprocess p95 6.3). `scripts/report/make_charts.py` recomputes the same statistics from the result CSVs (busy p95 45.0 / 30.9, hand_tracking p95 27.1, preprocess p95 6.4); medians agree (30.1 -> 28.0). The 0.1-0.2 ms differences are small; the cause (for example a different percentile method or sample window) was not investigated. README and `docs/img/latency.png` use the CSV-derived values.

### New tools
- `scripts/eval/calibration.py`: reliability, ECE / MCE / NLL / Brier, game-rule view, mid-drawing summary -> `results/calibration/calibration*`, `docs/img/reliability.png`.
- `scripts/report/make_charts.py`: all README charts from `results/*.csv` (`air_vs_screen`, `early_guess`, `latency`, `onnx`) -> `docs/img/`. No argparse: running it (even with `--help`) rewrites the PNGs.
- `play.py --record [--record-path P] [--record-fps N]`: records the dashboard window exactly as shown to `recordings/<stamp>_<model>_<backend>.mp4` (gitignored). Encoding runs in a background thread; the loop pays a frame copy, timed as its own stage `record`, which sits inside `busy`, so do not benchmark latency with `--record`. `tests/test_record.py` covers the recorder.
- `scripts/report/make_gif.py`: cuts a README GIF from a recording with Pillow (`--start --end --width --fps --colors --palette`).

### Reproduce
- `scripts/eval/calibration.py` (needs `data/quickdraw/cache_28.npz`, `data/air`, `models/cnn_28_aug.pt`, `results/early_guess/per_drawing.csv`)
- `scripts/report/make_charts.py` (reads `results/` only)
- Demo: `play.py --voice --record`, then `scripts/report/make_gif.py recordings/<run>.mp4 --start S --end E --width 640 --fps 10 --out docs/img/demo.gif`

### Decisions
- README headline: for air drawings the representation mattered more than the architecture; the gap is not measurable at n = 90; calibration is good at the end of a drawing but not mid-drawing.
- Not done: calibrated early-guess policy (for example a time-dependent threshold), paired live-vs-offline latency, second drawer.

## Two-screen two-player mode

Extra after Day 7 (optional extra 4, "two players"). Status: implemented and unit-tested; the fullscreen-on-a-real-second-monitor path and live rounds are NOT verified yet (this laptop has one monitor). All latency numbers below are preliminary: offline bench plus short smoke runs with no hand in view and a dark camera at ~10 fps.

### Why
- One laptop, two screens: the drawer looks at the laptop (camera, word, timer); the guesser looks at a second screen (Windows "Extend") that shows only the drawing, timer, scores and the voice transcript, and guesses out loud with the existing local STT.
- The AI runs on the laptop as before (same loop, ~2.2 ms per classify) but is hidden from BOTH players until it locks (p >= 0.5 for 3 consecutive classifications). Its top-3 is a near-perfect hint for the guesser (95.6% top-1 on air), and the drawer would adapt the drawing to it, which is the bias already documented for `data/air_rounds`. Day 5's "friend won 11/13" was measured when the friend could see the AI's top-3, so it is not a fair race.
- On the result screen both players see the AI's guess timeline (label changes over time).

### Design
- `play.py --two-screen [--guesser-screen N] [--guesser-size WxH] --voice`; the guesser window is `GuesserView` in `airdraw/ui/dashboard.py`, placed on a monitor by `airdraw/ui/screens.py`.
- `Game.public_round_info()` is the only round data the guesser window sees; `Game.ai_history` records the AI's label changes with timestamps; `format_ai_history` gives the compact string `house@1.2s>cat@3.4s`.
- Round CSVs have a new `ai_history` column (compact string); the ndjson meta keeps the list.
- `--record` in two-screen mode writes both views side by side (drawer at 720 high plus the guesser view letterboxed in 1280x720).
- Rule: the drawer must stay silent. The matcher cannot tell whose voice it hears, so a spoken word from the drawer counts as a guess. This is a limitation, not solved.

### Leak safety
- The guesser window is built only from `Game.public_round_info()` (no target and no AI labels while PLAYING) and a whitelisted voice dict.
- Tests assert this: `tests/test_two_screen.py`, `tests/test_two_screen_app.py`, `tests/test_guesser_view.py`.
- Dashboard `ai_hidden` hides the AI panel on the drawer's screen until the lock.
- Guesser camera (default; `--no-guesser-camera` for the old white canvas): the guesser view shows the drawer's camera frame, which only ever has the strokes and the cursor drawn on it (guesses, word and probabilities live in the dashboard panels, never on `frame`). Tests: camera mode keeps the target/AI-label leak checks and cached == fresh pixels (`tests/test_guesser_view.py`).

### Table M: Latency of the guesser view (median / p95 ms)
Each optimization is its own before/after row. Step 1-2 are the first version and its profile; the rest are the fixes. Offline = `render_guesser_view` alone at 1280x720; app = smoke run of the full loop (stages `render_guesser`, `render`, `busy`). Preliminary (see top of section).

| step | change | what was measured | before | after |
|---|---|---|---|---|
| 1 | first version (fresh render every frame) | offline `render_guesser_view` | n/a | 11.2 / 13.1 |
| 1 | first version | app `render` | 6.1 (single window) | 27.5 |
| 1 | first version | app `busy` | ~29 | ~60 (halves FPS) |
| 2 | profile (no change, diagnosis) | where the ~11 ms went | n/a | ~10 ms background fill (`img[:] = colour` numpy broadcast); strokes (antialiased thick polylines) 3.5-6 ms; putText ~0.08 ms each (negligible); imshow 0.35 ms |
| 3 | Fix A: cached `GuesserView` (cached background, header/footer redrawn only when their content changes, finished strokes in a base layer, only the growing tail redrawn); pixel-identical to the fresh render (604-step equivalence test) | offline, air drawing of 359 points | 11.24 / 13.12 | 0.25 / 0.38 |
| 3 | Fix A | offline, stroke leaving the canvas | n/a | 0.57 / 0.80 |
| 3 | Fix A | app `render_guesser` | n/a | 0.9 / 1.4 |
| 3 | Fix A | app `render` | 27.5 | 15.0 / 17.7 |
| 3 | Fix A | app `busy` | ~60 | 38.0 / 42.0 |
| 4 | Fix B: render at the window's real client size (`cv2.getWindowImageRect`, re-read every 0.5 s to follow resizes) | `cv2.waitKey` (1280x720 image in a 960x540 window) | 10.7 / 11.6 | 3.8 / 4.4 (image size == client size; one window only: ~1.8) |
| 4 | Fix B | app `render_guesser` | 0.9 / 1.4 | 0.7 / 0.9 |
| 4 | Fix B | app `render` | 15.0 / 17.7 | 7.9 / 9.1 |
| 4 | Fix B | app `busy` | 38.0 / 42.0 | 30.7 / 34.9 |

Reference: single-window app, `render` 5.8 / 6.6 and `busy` 28.5 / 31.8. So two-screen mode costs about 2 ms of `busy`.

### Table M2: Guesser camera (median / p95 ms, offline `GuesserView.render`)
Live camera behind the drawing on the guesser screen. Offline micro-bench: a growing synthetic air drawing (8 strokes, ~330 points, 640x480 camera, a different camera frame every call), 300 calls after 30 warm-up, median of 3 runs; OpenCV default threads (16 on this laptop, play.py does not set them), single-thread in brackets. Excludes `imshow`: with the camera the image changes every frame, so the guesser window is now repainted every frame (before: only when `version` changed). Live app not measured yet (needs the webcam).

| step | change | 1280x720 | 1920x1080 |
|---|---|---|---|
| 0 | camera off (white canvas, cached strokes) | 0.75 / 1.33 (1t: 0.73 / 1.40) | 0.83 / 2.58 (1t: 0.82 / 2.55) |
| 1 | camera, option (b): clean camera copy + all strokes redrawn crisp at guesser scale every frame (rejected) | 4.84 / 6.75 | 8.73 / 12.27 |
| 2 | camera, option (a): drawer frame (strokes already on it at 640x480), resized into the canvas, `INTER_AREA` | 1.64 / 2.35 (1t: 5.10 / 5.32) | 1.04 / 1.44 (1t: 2.31 / 2.62) |
| 3 | camera, option (a), `INTER_LINEAR` (kept) | 0.54 / 0.87 (1t: 1.10 / 1.21) | 1.01 / 1.43 (1t: 2.31 / 2.55) |

- (b) was dominated by the strokes: thick antialiased polylines over the whole drawing cost 4.5 ms (720p) / 7.4 ms (1080p) per frame once the canvas can no longer be cached. (a) reuses the strokes the drawer frame already has, so the guesser render is just a resize + paste. The price: strokes are upscaled ~1.7x at 1080p (slightly soft, still clearly readable), and strokes outside the camera frame are not shown.
- `INTER_LINEAR` is never slower than `INTER_AREA` and 3-5x faster at 720p (a downscale, 0.96x, where AREA takes its slow path); for the upscale at 1080p both are the same.

### Lesson
- Measure the whole loop. After Fix A the guesser render was 0.9 ms yet `render` was still 15 ms and `busy` 38 ms. The remaining cost was inside `cv2.waitKey`: Windows rescales the image on paint when the image size differs from the window client size. It was not in our code, so a profile of our own functions could not show it.
- The biggest single cost was not drawing at all but filling the background (~10 ms); the antialiased strokes were second.

### Table N: Fair race (TODO)
Plan: about 10 voice rounds with `--two-screen --voice`, the guesser seeing only the public view (AI hidden until lock). Compare with Day 5 (friend 11/13, when the friend could see the AI's top-3).

| run | rounds | friend wins | AI wins | time up | median time to win, friend (s) | median time to win, AI (s) |
|---|---|---|---|---|---|---|
| Day 5 voice (AI top-3 visible) | 13 | 11 | TODO | TODO | TODO | TODO |
| Two-screen voice (AI hidden) | TODO (~10) | TODO | TODO | TODO | TODO | TODO |

Caveats to state with the result: one drawer, one guesser, a small number of rounds (no significance), and the drawer must stay silent.

### Reproduce
- `play.py --two-screen --voice [--guesser-screen N] [--guesser-size WxH]` (Windows Display settings -> Extend first).
- `tests/test_guesser_view.py`, `tests/test_two_screen.py`, `tests/test_two_screen_app.py`.

## WhatsApp call mode

Note (2026-11-11): the design below is the first version (one shared window, card number for role B). With the game UI it was replaced by two windows with word strips and an optional deck, see "2026-11-11: Call word routing" at the end of this file.

Extra after the two-screen mode: play with a friend over a WhatsApp video call. Status: implemented and unit-tested (`tests/test_call_mode.py`, `test_deck.py`, `test_loopback.py`, `test_screen_source.py`); tracking of a real call video was measured once (60 s); complete rounds over a real call are NOT verified yet.

### Design
- WhatsApp has no API. WhatsApp Desktop on Windows can screen-share one window in a video call, and the partner (for example on a Mac) installs nothing. So the interface to WhatsApp is: a shared game window, the laptop's audio output, and the screen pixels of her video tile.
- No virtual camera, no virtual audio device: they are generally not accepted by WhatsApp Desktop. Windows 11 24H2+ lets the game and WhatsApp share the webcam, so the game's own camera use does not break the call.
- Shared window "air-pictionary - share this window" (1280x720) = the guesser view (drawing over the drawer's video, timer, card number, scoreboard host / partner / AI).
- Role A (you draw): webcam -> pipeline as usual; her voice is captured with WASAPI loopback (`soundcard`, pure Python) from the default output device and fed into the same VAD + Whisper queue as the mic. Random target.
- Role B (she draws): her video tile is screen-captured with `mss` in its own thread (region picked once, `results/remote/region.json`, gitignored), mirrored by default (`--remote-mirror`), then the same MediaPipe, gesture and stroke code. You guess on the mic. The word comes from a seeded deck (`--deck SEED`, `airdraw/game/deck.py`): the screen shows only the card number, she reads the word on a sheet made once by `scripts/tools/make_cards.py` and sent to her; the host never opens it. Card numbers keep increasing across cycles; the sheet covers cycles x 30 cards (default 90), so a longer session would show a number the sheet does not list.
- `r` swaps roles between rounds. `set_source()` in `airdraw/game/speech.py` switches mic <-> loopback without reloading the Whisper model.
- DPI: `mss` makes the process per-monitor DPI aware (display at 150 %); this is done in call mode only so the other modes are unchanged.
- Call-mode drawings go to `data/air_rounds` with meta source `call_remote` (or `call_local`): biased, not the test set.

### Leak safety (role B)
- While a round is playing, the host's screen never shows the target or the AI's guesses: the dashboard window is closed in role B, the shared window is built from public round info only (card number, timer, scores, drawing), and the AI stays hidden until it locks. Keys still work in the shared window. Same mechanism as the two-screen mode (`Game.public_round_info()`).
- The host must not open the card sheet. That relies on discipline, not on code.

### Table O: Tracking a real call video (`scripts/bench/bench_remote_tracking.py`, 487x279 region, mirror on, 58.7 s after a 30-frame warm-up)
One run, one partner video, evening light. Latencies are median / p95 ms.

| Metric | Value |
|---|---|
| Capture fps (published grabs) / content fps | 30.6 / 28.0 (280 of 1761 grabs repeated) |
| Tracker loop fps | 29.8 (11 frames dropped by the newest-frame policy) |
| Hand detected | 83.7 % of frames (1465/1750), includes frames with the hand out of view |
| DRAW flicker per min, debounced / raw | 4.1 / 6.1 |
| capture (waiting in read) | 3.0 / 11.9 |
| grab (mss + BGRA->BGR, in the thread) | 9.2 / 11.7 |
| hand_tracking | 19.1 / 22.4 |
| gesture | 0.1 / 0.1 |
| frame_total | 31.3 / 46.8 |

Hand tracking costs the same as on the webcam (about 19 ms); the screen grab runs in its own thread.

### Table P: Screen capture alone, synthetic (no hand, `results/remote/*_synthetic_*.md`, about 8.7 s each)

| Region | Capture fps | grab median / p95 (ms) | capture median / p95 (ms) | frame_age median / p95 (ms) |
|---|---|---|---|---|
| 640x480 | 29.5 | 10.9 / 18.2 | 0.0 / 15.1 | 1.1 / 29.1 |
| 1280x720 | 29.8 | 18.2 / 24.5 | 0.9 / 11.0 | 0.9 / 26.9 |

Grab cost scales with the pixels, so a small region is cheaper. Short runs (n = 223-249), no tracker.

### Voice source switching
- `set_source` mic <-> loopback without reloading Whisper: 70-470 ms measured. Loopback has no mic noise floor (digital silence between words), so the noise floor is reset on a switch.

### Open issues
- Complete rounds over a real call are not verified; neither is the mirror orientation with her actual drawing (use `--remote-mirror off` if reversed).
- VAD on real call audio: the energy VAD has an absolute `min_start_rms` of 0.006, so quiet call audio may not trigger it; raise the call volume. Not tuned.
- The webcam delivered only about 10 fps in evening light during the smoke test (the Day 1b auto-exposure effect).
- One unexplained stall in the first scripted run, not reproduced.
- Table O is a single 60 s run with a small region; the 83.7 % counts frames where her hand was out of view, so it is not a detection recall.

### Reproduce
- `scripts/tools/make_cards.py --seed SEED`; `play.py --call --deck SEED [--role guess] [--select-region] [--remote-mirror on|off]`.
- `scripts/bench/bench_remote_tracking.py` (writes `results/remote/`).

## What went wrong
1. **Camera-limited pipeline**: the Day 1 capture bottleneck (~69 ms capture, camera delivering 10-14 fps) was auto exposure in low light, not serial capture or pixel format (see Day 1b conclusion).
2. **Gesture errors are mostly tracking dropouts.** The partial log showed hover at 28%; the full run shows draw 78% / hover 65%, but ~2/3 of the errors are frames where MediaPipe lost the hand (likely motion blur from long exposure). Resolved enough for now: in better conditions (run 2) pen-down recall is 95.4% with <1% false pen-down; see Day 1c. Lesson: evaluate the task metric (pen up/down), not 5-class accuracy, and calibrate thresholds from recorded data (the 3D-angle guess of 160 deg made palm 0%).
3. **The dashboard UI raised the render median from 3.2 to 7.6 ms** (now mitigated with a cached background; worth re-measuring).
4. **Camera driver settings (DSHOW) can persist across processes and the readback is unreliable, which confounded the before/after comparison**; fixed by benchmarking back to back and adding a brightness column.
5. **Day 3: camera-limited again (15.6 fps), so the FPS cost of the classifier and the threaded-vs-sync question could not be measured.** All four runs sit at a 64 ms camera period. Needs a fixed-exposure (30 fps) run before Day 6 conclusions.
6. **Day 3: hand_tracking median rose ~2.4 ms (19.6 -> 22.0) and p95 ~6 ms with the classifier on, on every frame.** Cause unconfirmed (thread contention?); to test with `--threads 1`.
7. **Day 3: the AI can be confidently wrong** (cloud -> umbrella at p = 0.98, eyeglasses -> moon at 0.79), and round-based "% of drawing at first correct" is censored by the lock, so early-guess must be measured by replaying frozen drawings (Day 5).
8. **Day 4: the first air test set (27 drawings) was at ceiling and could not measure anything** (92%+ with CIs of about +-10 pp); it was grown to 90 (3 per class) to get any resolution, and even then the gap CI is about +-6 pp. The extra drawings were made after seeing the set was too easy, but not tuned on.
9. **Day 4: the dev set (16 truncated live-round drawings) was too small to select anything.** Differences of 1-2 drawings drove every dev conclusion, and dev disagrees with test on the augmented model (68.8% vs 95.6%). Dev is also biased (the player adapts to live guesses; drawings stop at lock). Filter choice (none) was clear only because stronger filters were clearly worse; the augmentation verdict is not significant either way (McNemar p = 0.25 on test).
10. **Day 5: the GRU collapsed on air drawings (67.8% vs 92.2% for the CNN, +23.5 pp gap).** The rasterizer had been hiding air-specific stroke quirks (extra points, jitter corners, hooks, joined strokes) from the CNN; the point-sequence model reads them directly. Fixed in part by training with the Day 4 augmentation (84.4%, gap +6.7 pp), but it still trails the CNN (p = 0.013). Smoothing "fixed" the clean GRU (+12 pp, report-only) but not the augmented one.
11. **Day 5: the sequence model did not guess earlier,** contrary to the hypothesis (median stable 60% vs 55% even on clean QD). Not a bug (the 100% point reproduces Day 4 exactly), but the GRU loss only looks at full drawings, so early-prefix behaviour was never optimised.
12. **Day 5: accent and short-word STT errors.** One-syllable words (key, mug, car, van, pear, bird) are misheard at all three Whisper sizes. "dog" -> "duck" counts as a wrong guess because duck is a category. Bigger models were slower AND less accurate on this speaker (n=38, one voice).
13. **Day 5: the VAD splits self-corrections.** "dog, no, cat" lost its last word at the pause. A hum also made the primed model hallucinate "the sun, the sun" until a `no_speech_prob > 0.6` rejection was added.
14. **Result-file tag collisions overwrote earlier measurements three times** (Day 1 and Day 4): output names were built from a config tag that did not change between runs. Fixed on Day 6: names now include model, backend and a start timestamp with a collision suffix.
15. **Day 5: the dev set changed size between GRU runs (16 -> 22 drawings, added Day 5 rounds),** so dev rows are not comparable across runs. Test (n=90) is unchanged and is the only basis for the model comparison. The voice-race result (11/13 for the friend) compares different experiments (Day 3 key press vs Day 5 voice), one player.
16. **Day 6: int8 lost ~2 pp on a non-VNNI CPU.** Static QDQ first gave 91.0% on QD test (vs 92.99%): u8s8 saturation on AVX2 without VNNI (Ryzen 7 5800H). `reduce_range=True` (7-bit weights) fixed it (99.4% agreement with torch on QD test, 100% on air).
17. **Day 6: dynamic int8 was 4-20x slower than fp32** (ConvInteger path, 6.5 vs 0.37 ms at 1 thread). Negative result, not used.
18. **Day 6: quantization brings nothing for a tiny CNN.** Static int8 is 3.6x smaller but not faster (0.40 vs 0.37 ms): Q/DQ overhead about equals the int8 savings on a 127k-parameter model.
19. **Day 6: FPS is camera-capped and lighting-dependent (15.6 fps on Day 3, 10.4 fps now),** so FPS cannot show our gains; busy ms per frame is the honest metric.
20. **Day 6: live runs are not paired** (different drawings per run, 272-522 classifications), so the offline replay on identical prefixes is the controlled comparison and the live runs only confirm it.
21. **Two-screen mode: the cost was not where the profile said.** The first guesser view doubled `busy` (~29 -> ~60 ms). The profile blamed a 10 ms numpy background fill and the strokes (cached view: 11.24 -> 0.25 ms), but after that `busy` was still 38 ms because Windows rescales the image on paint when the image size differs from the window client size, and that cost hid inside `cv2.waitKey` (10.7 vs 3.8 ms). Rendering at the window's real client size fixed it (`busy` 30.7). Lesson: measure the whole loop. These numbers are preliminary (no hand in view, dark camera at ~10 fps); the real second monitor was not tested.
22. **AI levels: three designs failed before the model-based one** (reaction delay, accuracy bands at N = 26 / 70, matched per-level thresholds 0.21 / 0.51 / 0.95): weak models are under-confident rather than confidently wrong, and confidence on finished validation drawings does not carry over to partial drawings. Numbers in the AI difficulty levels section.

## 2026-11-10: Rule change
Untimed, first correct guess wins, Humans vs AI team score (per-player counts stay in the logs). Earlier round logs (Day 3-5, 16 rounds + voice rounds) were 20 s timed; reproduce with `--round-seconds 20`. New `--players` rotates the drawer after every round; round CSVs gain `drawer`, `guesser`, `timed`.

## 2026-11-10: Game design: Humans vs AI

Status: implemented and unit-tested; the integration was only smoke-run (short runs on one laptop). Read the **Not verified** list at the end before quoting anything from this section.

### Why
- The old window looked like an engineering dashboard (sliders, latency, top-3 probabilities). For a game with a friend it should look like a game: a versus bar, two sides (humans and AI), a big drawing stage. The dashboard is still there (`--ui classic`, or `--debug` / key `d` in the game UI).
- The AI should behave like a player. Old rule: only a lock on the target (p >= 0.5 for 3 classifications) ended the round, and the AI never said anything wrong. New rule: the AI SAYS a word out loud, any word, so its mistakes are public and the human side can hear them (and use them).

### The rule (`airdraw/game/rounds.py`)
The AI says a label once it is the top-1 guess with p >= threshold for `lock_frames` (3) consecutive classifications, for ANY label. A streak follows the current top-1 label; each label is said at most once per round. Saying the target ends the round with an AI point; a wrong word scores nothing, is shown to everyone (struck through) and the round goes on. Default threshold 0.95 (was 0.5, target only). Public fields: `ai_said` (label, time, correct) and `ai_conf` (a bare top-1 probability, no label). Round CSVs gain `threshold`, `lock_frames`, `ai_said`; run tags gain `_t95` (and `_game`).

### The rule was measured (`scripts/eval/eval_say_rule.py` -> `results/calibration/say_rule.md`, `say_rule.csv`, `say_rule_per_drawing.csv`)
Method: the 90 frozen air test drawings (report only, never tuned on) replayed point by point through the real `Game` (one classification per new raw point, `cnn_28_aug` ONNX; probabilities identical to a fresh `classify()`, max |dp| = 0). Wilson 95% CIs.

Air test, lock_frames = 3 (the live default), by threshold:

| rule | threshold | says target [95% CI] | median % drawn at target (IQR) | wrong words per drawing | drawings with >= 1 wrong word [95% CI] | says nothing |
|---|---|---|---|---|---|---|
| old (target only) | 0.5 | 96.7% [90.7, 98.9] | 50% (35-69) | 0 (never says wrong words) | - | 3.3% |
| new (say any) | 0.5 | 96.7% [90.7, 98.9] | 50% (35-69) | 2.24 | 95.6% [89.1, 98.3] | 0.0% |
| new | 0.7 | 94.4% [87.6, 97.6] | 56% (41-73) | 1.13 | 74.4% [64.6, 82.3] | 0.0% |
| new | 0.9 | 86.7% [78.1, 92.2] | 60% (45-78) | 0.47 | 42.2% [32.5, 52.5] | 8.9% |
| **new** | **0.95 (default)** | **82.2% [73.1, 88.8]** | **63% (49-81)** | **0.27** | **26.7% [18.6, 36.6]** | **15.6%** |
| new | 0.99 | 71.1% [61.0, 79.5] | 67% (52-85) | 0.10 | 10.0% [5.4, 17.9] | 26.7% |

Lock frames at threshold 0.95 (air test):

| lock_frames | says target [95% CI] | median % drawn at target | wrong words per drawing | drawings with >= 1 wrong word |
|---|---|---|---|---|
| 1 | 82.2% [73.1, 88.8] | 62% | 0.42 | 38.9% [29.5, 49.2] |
| 3 (default) | 82.2% [73.1, 88.8] | 63% | 0.27 | 26.7% [18.6, 36.6] |
| 5 | 81.1% [71.8, 87.9] | 64% | 0.23 | 23.3% [15.8, 33.1] |

Reading:
1. Old vs new: the old lock said the target on 96.7% of drawings at a median 50% drawn (4.8 s). The new 0.95 x 3 rule says it on 82.2% at a median 63% drawn (6.1 s), and never on 16 of 90 drawings. That is the price of a quiet AI: it wins less and later.
2. The same say-anything rule at 0.5 x 3 would blurt 2.24 wrong words per drawing (95.6% of drawings get at least one). That is why the old 0.5 lock could not simply be made public. The threshold trades early, frequent wins for fewer false shouts.
3. 0.9 vs 0.95 is not a significant difference at n = 90 (wide, overlapping CIs): 0.95 is a choice for a quieter AI, not a measured optimum.
4. 3 in a row versus 1 removes about a third of the wrong words (0.42 -> 0.27 per drawing) at no loss in wins (82.2% for both). Going to 5 changes little.
5. The typical wrong words are the same confident confusions as before (cloud -> moustache, fish -> moustache, sun -> apple).
- Quick, Draw! test reference (n = 1500, simplified strokes, fraction axis only): at 0.95 x 3 it says the target on 76.2% [74.0, 78.3] with 0.12 wrong words per drawing. Not comparable 1:1 with air (sparser points, one classification covers more ink).
- Sanity check: the replay with L = 1 says the target on every drawing whose finished-drawing classification is correct and confident (0 exceptions, all thresholds, air and QD).
- Caveats (from the file): these are FINISHED drawings replayed with no human racing, so the rates are an upper bound on AI wins and on wrong words heard in a live round; a real drawer can react to a wrong shout; the cadence is one classification per raw point, so live streaks can need slightly more ink (pen-down backfill, 3 points per classification); `data/air_rounds/` is deliberately not mixed in; n = 90, read the CIs.

### What it means for the existing results
- The Day 7 calibration numbers at 0.5 (97.7% selective accuracy, 95.6% coverage on air) describe single classifications of finished drawings and stay valid as such. The game no longer uses 0.5.
- The Day 7 finding "80/90 drawings are confidently wrong at some prefix (p >= 0.5)" is why the say rule needs 3 in a row and a high threshold. This replay is the first measurement of how often the 3-frame rule itself still says a wrong word: at 0.95 x 3, 26.7% of the finished drawings get at least one wrong word (24.4% before the right one). That answers the Day 7 "not measured", for finished drawings only.
- The Day 3-5 live rounds, including the 11/13 voice rounds, used the old rule and a hidden AI (the AI never said anything wrong). They are NOT comparable with new rounds, where wrong AI words are public and help the human side. The 11/13 number stays a plausibility check from a different experiment.
- The two-screen and call-mode sections above talk about a lock at p >= 0.5. With the new default the AI says words at 0.95; `--threshold 0.5` gives the old lock threshold (but the AI then also says wrong words).

### UI design decisions (`airdraw/ui/game_view.py`, `theme.py`, `anim.py`)
- Layout: versus bar with pips to first-to-N, AI panel (robot avatar, certainty meter without a label, said words with wrong ones struck through), human panel (the guesser's video tile in call mode, a speaking ring, guess bubbles, green on correct), big drawing stage. Scenes: title, intro 3-2-1, result splash with confetti, match end.
- One renderer for all modes (local, two-screen, call): the shared window and the laptop window are the same `GameView`, so there is no mode-specific look to keep leak-safe.
- Leak safety by whitelist: `game_view_args` in `play.py` is the only way inputs reach `GameView`: strokes, `Game.public_round_info` (a copy, with the match score instead of the session totals), `Match.public`, the whitelisted voice fields, human guesses (correct ones never while playing), names, countdown, key bar and the threshold as a constant. Never `game.info()`, the target, the deck, classifier guesses or probabilities. Public on purpose: said AI words and a bare top-1 confidence (the certainty meter).
- The drawer's word goes to a private window (`render_word_card`), never to the shared one. Shown in local / two-screen play and in call role draw; closed in call role guess.
- Rendering cost: Pillow renders text and shapes once into cached BGRA sprites, numpy blits them per frame.

### Match structure (`airdraw/game/match.py`, flow in `airdraw/game/session_ui.py`)
First to N points (`--first-to`, default 5, 0 = endless): intro (3-2-1, "Round 4 - Ben draws, Anna guesses"), round, result, intro, ...; match end; the next request starts match 2. The match has its own team score (reset each match); session totals stay in `Game` / `CallSession` and the logs. Pure Python, tested in `tests/test_match.py` and `tests/test_session_ui.py`.

### Sound (`airdraw/ui/sound.py`, `scripts/tools/make_sounds.py`, `assets/sounds/`)
- Synthesised WAVs (no downloads, no licences), played with stdlib `winsound`, one at a time, with priorities so a tick cannot cut a win jingle.
- Problem: in call mode the partner's voice reaches us through WASAPI loopback, which also captures OUR beeps digitally (and the mic hears the speakers), so a jingle could be transcribed as a guess. Fix: `VoiceListener.duck(duration_ms)` mutes the VAD while a sound plays plus a 120 ms tail (`DUCK_TAIL_MS`), capped so a bad duration cannot mute the voice for long.
- Design choice: an utterance already in progress is FROZEN, not cut. The audio keeps being appended but does not extend the speech or the hangover, and a word that spans a beep stays one utterance. Reason: losing a real guess spoken over a beep is worse than a little extra audio. Muted frames outside speech do not start an utterance, update the noise floor or enter the pre-roll.
- Tested in `tests/test_vad.py` and `tests/test_sound.py` with synthetic audio.

### Smoke-run numbers (preliminary: single short runs on one machine, `--max-seconds`)
| run | what | result (median / p95 ms) |
|---|---|---|
| local game UI | render stage | 4.3 median (classic render: 6.1) |
| local game UI | `render_game` | 1.6 / 5.1 |
| call mode game UI | `render_game` | 4.2 / 8.1 |
| both | loop | about 28-29 fps |

Not a controlled comparison (different sessions, hand and camera state); it only says the new window is not more expensive than the old one. The loop fps is the camera period, as before.

### Offline render benchmark (`scripts/bench/bench_game_view.py` -> `results/latency/game_view_bench.md`, `.csv`)
1280x720, `cv2.setNumThreads(1)`, 600 timed renders per case after a 30-frame warm-up, 2 full runs (median ms, run 1 / run 2; p95 in the file). Preliminary: one machine, synthetic inputs, no camera or hand tracker running.

| case | view | median ms (run 1 / run 2) | p95 ms (run 1 / run 2) |
|---|---|---|---|
| old guesser view, cached, canvas, growing strokes | old | 0.713 / 0.646 | 1.331 / 1.144 |
| old guesser view, cached, 640x480 camera | old | 0.746 / 0.860 | 1.073 / 1.042 |
| old `render_guesser_view`, uncached, canvas | old | 7.778 / 8.176 | 13.817 / 14.262 |
| old `render_guesser_view`, uncached, camera | old | 2.746 / 2.528 | 3.434 / 3.186 |
| GameView idle (inputs unchanged) | new | 0.138 / 0.138 | 0.210 / 0.232 |
| GameView playing, canvas, growing strokes | new | 2.727 / 2.482 | 3.920 / 3.218 |
| GameView playing, camera | new | 1.558 / 1.540 | 2.005 / 2.174 |
| GameView camera + guesser tile + `ai_conf` + voice level changing | new | 3.116 / 3.109 | 4.503 / 4.538 |
| GameView 0-400 ms after a new wrong AI word | new | 3.333 / 2.932 | 4.077 / 3.981 |
| GameView result scene, first 2 s (confetti), camera + tile | new | 6.064 / 5.814 | 7.215 / 6.919 |

Reading: an idle frame costs 0.14 ms because unchanged panels are cached. A normal playing frame costs 1.5-3.3 ms and the busiest scene (confetti) about 6 ms, all within one 33 ms camera period. The new view is MORE expensive than the old CACHED guesser view (0.7 ms) per frame, because it draws a richer scene; it is cheaper than the old uncached renderer on a canvas (7.8 ms). Run-to-run spread of the medians is 0-14%, so differences below that are noise. This does not include the laptop-side window, the private word card or the debug dashboard.

### Side fix
`scripts/report/make_charts.py`: the latency globs matched several files once more run tags existed (the assert failed). The pattern now requires the run stamp right after the backend.

### New tests
`test_game_view.py`, `test_match.py`, `test_session_ui.py`, `test_theme.py`, `test_anim.py`, `test_sound.py`, `test_say_rule.py`, plus additions to `test_game.py`, `test_vad.py`, `test_call_mode.py`, `test_two_screen*.py`. pytest runs them (installed in the venv, not in `requirements.txt`).

### Not verified
- A real WhatsApp call with the game window as the shared window.
- A real second monitor (`--two-screen` with the game UI).
- Real speech with the sounds on: whether the 120 ms duck tail is enough for output latency and room echo (tested only with synthetic audio).
- The role-guess webcam tile when WhatsApp holds the camera.
- Nobody has listened to the synthesised sounds (volume, whether they are annoying over a call).
- Live rounds under the new rule (no human-vs-AI numbers yet; the replay above is an upper bound for the AI side).

## 2026-11-11: AI difficulty levels (three models of the same CNN)

### Why
Players found the AI too fast to be fun. The levels should show something real about the model, so a level is a different checkpoint of the same CNN, not a handicap on the game rules. Final design: easy, normal and hard are the same network (same architecture, recipe, augmentation, seed) trained on 100, 300 and 6000 Quick, Draw! images per class. The say rule is the same on every level (top-1 at p >= 0.95 for 3 consecutive classifications, no delay). Three other designs were tried first and dropped (below).

### Levels (`airdraw/game/difficulty.py`, the one table)
| level | model | train images / class | train images | QD test top-1 | air top-1 [95% CI] |
|---|---|---|---|---|---|
| easy | `models/cnn_28_easy.pt` | 100 | 3,000 | 80.3% | 80.0% [70.6, 87.0] |
| normal (default) | `models/cnn_28_normal.pt` | 300 | 9,000 | 86.1% | 85.6% [76.8, 91.4] |
| hard | `models/cnn_28_aug.pt` (the Day 4 model) | 6000 | 180,000 | 93.0% | 95.6% [89.1, 98.3] |

`play.py --difficulty easy|normal|hard`; key `l` cycles easy -> normal -> hard between rounds (refused while a round is playing) and swaps the active classifier and the `Game` level together (`difficulty.LevelSet`). All three classifiers are loaded and warmed up at startup. A level whose model file is missing is unavailable (`l` skips it); a missing STARTING level exits with the commands to create it. `--model` overrides the starting level's model (a GRU checkpoint turns the other levels off). `--threshold`, `--lock-frames` and `--ai-delay` are explicit overrides that stay in force across level changes. Run tag `_d<level>`, capture JSON `ai_level`, round CSVs end with `difficulty`, `say_delay_ms`, `model`.

### Level choice rule (QD validation only)
c(N) = share of validation images (n = 30000) with max p >= 0.95, "sure enough to speak". The air test set is report only and never picks a level. Hard c = 74.7%. Easy = the rung whose c is closest to half of that (37.3%): N = 100, c = 35.5%. Normal = the rung closest to halfway between easy's target and hard (56.0%): N = 300, c = 53.0%. Ties go to the smaller N. Source: `results/training/learning_curve.md`, `.csv` (`scripts/eval/eval_levels.py`).

### Learning curve (why training matters)
Same recipe for every rung; the only change is `train_cnn.py --train-per-class N` (first N TRAIN images per class in cache order). Validation (30000) and QD test (30000) are the FULL splits. Chart: `docs/img/learning_curve.png`.

| level | N / class | train images | QD val share at p >= 0.95 | QD test top-1 | air top-1 [95% CI] |
|---|---|---|---|---|---|
|  | 5 | 150 | 0.0% | 13.2% | 16.7% [10.4, 25.7] |
|  | 10 | 300 | 0.0% | 11.7% | 14.4% [8.6, 23.2] |
|  | 20 | 600 | 0.0% | 42.8% | 41.1% [31.5, 51.4] |
|  | 25 | 750 | 0.0% | 46.8% | 51.1% [41.0, 61.2] |
|  | 26 | 780 | 0.0% | 50.6% | 51.1% [41.0, 61.2] |
|  | 28 | 840 | 1.0% | 60.8% | 58.9% [48.6, 68.5] |
|  | 30 | 900 | 1.6% | 65.1% | 57.8% [47.5, 67.5] |
|  | 40 | 1200 | 9.3% | 70.4% | 68.9% [58.7, 77.5] |
|  | 50 | 1500 | 16.9% | 73.3% | 70.0% [59.9, 78.5] |
|  | 70 | 2100 | 26.0% | 77.3% | 73.3% [63.4, 81.4] |
| **easy** | 100 | 3000 | 35.5% | 80.3% | 80.0% [70.6, 87.0] |
| **normal** | 300 | 9000 | 53.0% | 86.1% | 85.6% [76.8, 91.4] |
|  | 1000 | 30000 | 66.0% | 90.3% | 91.1% [83.4, 95.4] |
| **hard** | 6000 | 180000 | 74.7% | 93.0% | 95.6% [89.1, 98.3] |

Caveats: one seed per rung, no repeats. The batch size is fixed at 256 and the schedule at 10 epochs, so a small N also means few optimizer steps (N = 5: 1 per epoch, N = 26: 4) and validation accuracy there is still climbing at epoch 10. Accuracy at small N tracks the step count as much as the data (N = 10 is not better than N = 5; N = 25 -> 26 adds one step per epoch and about 4 pp), so the small rungs are noisy, not a smooth curve. Air CIs are wide (n = 90): easy and normal overlap, hard and normal overlap slightly.

### Air replay of the three levels (`results/calibration/levels_say_rule.md`)
Each level's model replayed point by point through the real `Game` with 0.95 x 3, no delay, on the frozen air TEST set (n = 90, report only). Easy and normal on ONNX fp32 as live (copies of the rung results, which equal the torch replays); finished drawings, no human racing.

| level | says the target [95% CI] | time to target s, median | fraction drawn at target, median | wrong words / drawing | says nothing [95% CI] |
|---|---|---|---|---|---|
| easy | 43.3% [33.6, 53.6] | 7.1 | 73.4% | 0.09 | 51.1% [41.0, 61.2] |
| normal | 67.8% [57.6, 76.5] | 6.7 | 70.9% | 0.18 | 25.6% [17.7, 35.4] |
| hard | 82.2% [73.1, 88.8] | 6.1 | 63.4% | 0.27 | 15.6% [9.5, 24.4] |

Reading: a less trained model is less sure, so it speaks less often rather than more wrongly. Easy says nothing on about half of the drawings; normal on a quarter. The weaker models do say fewer wrong words, because they say fewer words. These are upper bounds on AI wins (a live human can win first), and they say nothing about how a level feels to play.

### Recreate the level models (`models/` is gitignored)
```
.venv\Scripts\python.exe scripts/train/train_cnn.py --augment --aug-config configs/augment.json --train-per-class 100 --tag _easy --out models/cnn_28_easy.pt
.venv\Scripts\python.exe scripts/train/export_onnx.py --model models/cnn_28_easy.pt
.venv\Scripts\python.exe scripts/train/train_cnn.py --augment --aug-config configs/augment.json --train-per-class 300 --tag _normal --out models/cnn_28_normal.pt
.venv\Scripts\python.exe scripts/train/export_onnx.py --model models/cnn_28_normal.pt
```
(these are the commands `difficulty.missing_model_message` prints; `export_onnx.py` also takes `--tag` for the report name.) The shipped models were made the other way round: the whole ladder trained with `--tag _n<N>` (`models/cnn_28_aug_n<N>.pt`, logs `results/training/train_aug_n<N>.log`), then `scripts/eval/eval_levels.py --copy` picked the rungs on QD validation and copied them to `models/cnn_28_easy.pt` / `cnn_28_normal.pt`. The two routes use the same recipe and seed; I did not train the `--out` route and compare it bit for bit with the copies. `eval_levels.py` rewrites `results/training/learning_curve.*`; the replay tables come from `scripts/eval/eval_say_rule.py --model models/<stem>.pt` (per rung, `say_rule_<stem>.*`) and `--levels-table`; the chart from `scripts/report/make_charts.py`.

### Tried and dropped (negative results, files kept)
1. **Levels as a reaction delay** (`results/calibration/difficulty.md`). The first design: the confidence threshold barely changes WHEN the AI says the target (median 4.8 s at 0.5 vs 6.7 s at 0.99), so the AI decided at 0.95 x 3 and said the word 4 s (easy), 2 s (normal) or 0 s (hard) later, showing a "thinking..." state. Replay on the 90 air drawings with the full model: says the target before the drawing ends 41.1% / 54.4% / 82.2% (easy / normal / hard), but says-or-would-say stays at 81-82%, so the delay mostly gives the human time. Wrong words per drawing 0.02 / 0.09 / 0.27 (a short confident wrong streak is cancelled before it is said). It works mechanically and is still in the code: `--ai-delay SECONDS` (off by default, kept on every level) and the `ai_thinking` state in the game window. Dropped because the levels should reflect model quality, which a delay does not.
2. **Levels by accuracy band** (rows N = 26 and N = 70 in `results/calibration/levels_say_rule.md`). Easy = the rung closest to 50-60% QD validation top-1 (N = 26, 51%), normal = closest to 75-80% (N = 70, 77%), under the same 0.95 x 3 rule. Easy never says a word on any air drawing (100% silent), normal is silent on 60%. Weak models are under-confident, not confidently wrong: their max probability rarely reaches 0.95. That is why the final rule picks rungs by the share of validation images at p >= 0.95 instead.
3. **"Matched eagerness" per-level thresholds** (`results/calibration/level_thresholds.md`, `levels_say_rule_matched.md`). On the N = 26 / 70 models, a per-level threshold of 0.21 / 0.51 / 0.95 so each level covers about as much validation as hard at 0.95 (74.7%). Air replay: easy says 3.73 wrong words per drawing, normal 2.49 (hard 0.27); both are never silent and 95.6% of drawings get at least one wrong word (hard: 26.7%). The first-word time per drawing is not in the result files, so how early they blurt is not stated here. Matching confidence on finished validation drawings does not match it on partial drawings, where the rule runs on every prefix. Per-level thresholds are still supported by the level table (each level has its own `threshold` / `lock_frames`), and all three are set to 0.95 x 3.

### Not verified
- No live rounds at any level, so no human-vs-AI win rates per level and no idea whether the spacing between the levels is fun.
- Nobody has played against easy (silent on about half the air drawings in replay) or normal.
- Key `l` has not been pressed in the real app (unit-tested with fake classifiers: `tests/test_level_switch.py`, `tests/test_difficulty.py`).
- One training seed per rung; the level boundaries are not statistically separated on air at n = 90 (easy vs normal CIs overlap).

## 2026-11-11: Call word routing (two windows, optional deck)

Status: implemented, unit-tested and smoke-run once (no WhatsApp, no live round). Read **Not verified** before quoting anything.

### Why
- The call mode of the game UI showed role guess only as a card number in the shared window and needed `--deck` plus a card sheet sent to her. With the game UI the word can instead be shown to her directly, as long as the host's own screen never shows it.

### Design
- `--call` with the game UI opens TWO windows built from ONE `GameView` frame plus a 64 px bottom word strip (`STRIP_H`, `airdraw/ui/game_view.py::render_word_strip`):
  - shared "air-pictionary - share this window" (WhatsApp shares it): shows the word only when the PARTNER draws (role guess);
  - host "air-pictionary - my view (do NOT share)": shows the word only when the HOST draws (role draw).
  - The other strip says "<drawer> is drawing - word hidden". Strips are neutral outside PLAYING, also during the 3-2-1 intro (the word is dealt at the end of the intro; `call_word_args` passes the target only while PLAYING).
- The secret is routed in one pure place, `compose_call_views` / `CallViews.compose` (`airdraw/game/session_ui.py`, `word_owner(role)`). The non-owner strip is built without target and card number. `GameView.render` and the `game_view_args` whitelist are unchanged and still never get the target.
- The separate private word window is not opened in call mode (still used in local / two-screen).
- `--deck` / the card sheet is optional with the game UI: role guess deals a random target; with a deck the strip adds "CARD N". `--ui classic` role guess still needs `--deck` (`needs_deck`).
- `--share-cover on|off` (default on with `--call`; an error without it or with `--ui classic`): on = the host window is topmost at the same position and size as the shared one, so the host cannot see her word on their own screen; off = side by side / stacked (`call_window_layout`), with a startup warning. The host window leads, the shared one follows its position and size (`sync_call_windows`, every 0.5 s). Both windows are kept off her video region (`warn_overlap`). Closing either window quits.
- Role guess terminal line: "New round: <partner> draws (word hidden[, card N]), you guess". New stage `render_host` inside `render`; `render_game` is the GameView render only in call mode. `--record` records the shared view including its strip.

### Table Q: Cost (preliminary)
| Measurement | Value (median / p95 ms) |
|---|---|
| `CallViews.compose`, 1280x720 (200 calls, 30 warm-up) | 0.26 / 0.32 |
| allocating `compose_call_views`, same input | 1.64 / 1.78 |
| smoke run: `render` | 6.9 / 7.7 |
| smoke run: `render_game` | 0.4 / 0.6 |
| smoke run: `render_host` | 1.4 / 1.7 |
| smoke run: `hand_tracking` | 22.6 / 24.8 |

Smoke run: `play.py --call --max-seconds 25`, role draw, cover on, no WhatsApp running, loop 9.9 fps limited by the camera (10.4 fps delivered in that run). NOT a controlled before/after against the earlier call-mode render of 4.2 / 8.1 ms: different run, camera at 10 fps, and `render` now includes the second window.

Win32 check during that run: both windows had the same outer rect, the host had WS_EX_TOPMOST and was above the shared window in z-order, the shared window was visible and not minimised.

### Tests
- Routing / leak tests in `tests/test_session_ui.py` and `tests/test_call_mode.py`: host image pixel-identical for two targets in role guess, shared image pixel-identical in role draw, `call_word_args`, `needs_deck`, the argparse deck rule, `call_window_layout`; `test_word_strip` in `tests/test_game_view.py`.
- Full suite: 324 passed, 2 failed. The failures are `tests/test_screen_source.py::test_read_frames` and `::test_wait_new_false_and_release_twice`: real screen grabs failing with "BitBlt: Access is denied" on this run (environmental; that file was not touched by this change).

### Not verified
- That WhatsApp's window share really captures the covered shared window (not minimised, covered by the host window).
- Any live round with the strips; role guess, `r` and the auto swap in the real app; the region picker with topmost off; `--share-cover off`; `--record` with the strip; a real call.
- Known limits: with cover on the host can still expose the shared window by moving it or through WhatsApp's own share preview; `--record` files contain the partner's word strip.

## 2026-11-15: The 50-word model on air drawings

### Why
The 50-word model (`models/cnn_28_aug_c50.pt`, `configs/categories_50.txt`: the 30 old words plus 20 new ones; same recipe as `cnn_28_aug`) had only a Quick, Draw! test number (91.88%) and one air number on the 90 old-word drawings. Before it can be offered as a way to play with more words, it needs the same air checks as the 30-word model: the air-vs-screen gap, the say-rule replay, and a paired comparison with the 30-word model on the drawings both can read.

### Protocol
- **Air TEST set** `data/air`: now 150 drawings, 3 per word for all 50 words. The 90 old-word drawings are the Day 4 set (recorded 2026-11-04 and 2026-11-05). The 60 new-word drawings are new: 42 recorded on 2026-11-09 and 18 on 2026-11-15 (dates from the `timestamp` field of each drawing). Frozen, report only, never trained or tuned on. `load_air` skips words that are not model classes, so the 30-word models still see exactly the 90 old drawings.
- **Difference from the Day 4 recording:** the new-word drawings were recorded with the 50-word model's live guesses on screen. The drawer could see what the model thought while drawing, which can bias these drawings towards what the model reads well (Day 4's test drawings were made in plain drawing mode).
- **Air vs screen** (Day 4 protocol): `scripts/eval/eval_air.py --model models/cnn_28_aug_c50.pt --cache data/quickdraw/cache_28_c50.npz --tag cnn_28_aug_c50` -> `results/air_eval/eval_cnn_28_aug_c50.csv`, `summary_cnn_28_aug_c50.{csv,md}`, console log `eval_cnn_28_aug_c50.log`. QD test = the c50 cache test split (n = 50000). Filter `none` is what matters (the live path).
- **Say rule** (2026-11-10 protocol): `scripts/eval/eval_say_rule.py --model models/cnn_28_aug_c50.pt --tag _c50` -> `results/calibration/say_rule_c50.{md,csv}`, `say_rule_per_drawing_c50.csv`, `difficulty_c50.{md,csv}`, log `say_rule_c50.log`. ONNX fp32 as live; replay vs a fresh `classify()` max |dp| = 0; sanity check PASS. The QD reference of this script reads `cache_28.npz`, so it covers the 30 OLD words only (50 per word, n = 1500). I checked that all 30000 test key_ids of `cache_28.npz` are in the test split of `cache_28_c50.npz`, so these QD drawings are not training data for the 50-word model.
- **Old vs new split and paired comparison**: new script `scripts/eval/eval_c50_split.py` -> `results/air_eval/c50_split.{md,csv}`. It reads the per-drawing files above plus `results/air_eval/eval_cnn_28_aug.csv` and `results/calibration/say_rule_per_drawing.csv` (the 30-word model) and checks that both cover the same 90 old-word files. It also re-runs `cnn_28_aug` on the current `data/air` and compares with the stored per-drawing CSV: same files, max |p(true) diff| = 4.8e-06. Paired test = exact McNemar on the discordant pairs, plus the Day 4 paired bootstrap of mean p(true). Wilson 95% CIs throughout.

### Air vs screen (filter none)
| Model | QD test top-1 | Air test top-1 [95% CI] | Gap QD - air |
|---|---|---|---|
| `cnn_28_aug` (30 words) | 93.0% (n = 30000) | 95.6% (86/90) [89.1, 98.3] | -2.6 pp |
| `cnn_28_aug_c50` (50 words) | 91.9% [91.6, 92.1] (n = 50000) | 93.3% (140/150) [88.2, 96.3] | -1.5 pp |

As for the 30-word model, there is no measurable air-vs-screen gap: the air number is at or above the QD number, with a CI that spans it. Top-3 on air: 98.0%. Smoothing (report only on test): mild filters move 1-7 of 150 predictions (oe_display 94.0%, oe_strong 94.7%, ma3 92.7%, gauss64 94.0%); oe_xstrong collapses to 50.0%. One difference from Day 4: the DEV set (`data/air_rounds`, now 76 drawings) selected **gauss64**, not none, by mean p(true) 0.518 vs 0.517. That is a 0.001 margin on a biased dev set, gauss64 changes 2 of 150 test predictions, and smoothing stays display-only; the live path is unchanged.

### Old vs new words (`results/air_eval/c50_split.md`)
Say rule = 0.95 x 3, finished drawings, no human racing (upper bounds). Medians over the drawings where the target was said.

| model | words | n | air top-1 [95% CI] | says target [95% CI] | median % drawn when said | wrong words / drawing | says nothing [95% CI] |
|---|---|---|---|---|---|---|---|
| `cnn_28_aug_c50` | 30 old | 90 | 90.0% (81/90) [82.1, 94.6] | 77.8% (70/90) [68.2, 85.1] | 66.0% | 0.26 | 20.0% [13.0, 29.4] |
| `cnn_28_aug_c50` | 20 new | 60 | 98.3% (59/60) [91.1, 99.7] | 73.3% (44/60) [61.0, 82.9] | 85.0% | 0.28 | 20.0% [11.8, 31.8] |
| `cnn_28_aug_c50` | all 50 | 150 | 93.3% (140/150) [88.2, 96.3] | 76.0% (114/150) [68.6, 82.1] | 73.5% | 0.27 | 20.0% [14.4, 27.1] |
| `cnn_28_aug` (reference) | 30 old | 90 | 95.6% (86/90) [89.1, 98.3] | 82.2% (74/90) [73.1, 88.8] | 63.4% | 0.27 | 15.6% [9.5, 24.4] |

New words by recording date: 2026-11-09 top-1 41/42, says target 30/42, 0.14 wrong words per drawing; 2026-11-15 top-1 18/18, says target 14/18, 0.61 wrong words per drawing.

Quick, Draw! test, same 50-word model, mean of per-class test accuracies (1000 test images per class, `cnn_metrics_aug_c50.json`): 30 old words 91.2% (weakest cup 68.0%), 20 new words 92.8% (weakest compass 83.2%). QD say-rule reference on the 30 old words only (n = 1500, 0.95 x 3): the 50-word model says the target on 70.8% [68.4, 73.0] with 0.10 wrong words per drawing, the 30-word model on the same drawings 76.2% [74.0, 78.3] with 0.12.

### Paired: 30-word vs 50-word model on the 90 old-word drawings (top-1, filter none)
| | 50-word correct | 50-word wrong |
|---|---|---|
| 30-word correct | 81 | 5 |
| 30-word wrong | 0 | 4 |

- 5 discordant, all in favour of the 30-word model; exact McNemar p = 0.0625 (5-0 is the most extreme split 5 discordant pairs allow, and it does not reach p < 0.05). Mean p(true) difference -0.033 for the 50-word model, paired bootstrap 95% CI [-0.060, -0.009].
- The 5 losses are new-word or old-pair confusions: car -> van, cup -> candle, eye -> donut (p 1.00), mug -> cup, tree -> flower. Three of them (candle, donut, flower) are new words taking drawings from old ones.
- Say rule on the same 90: 5 drawings said only by the 30-word model, 1 only by the 50-word model; exact McNemar p = 0.219.

### Per new word (n = 3 each, top-1)
19 of 20 new words are 3/3 top-1; banana is 2/3 (one -> moon). The say rule is weaker than top-1 on some words: beard 0/3 said (top-1 3/3, but "diamond" is said on all three first), banana 0/3, compass 1/3, ear 1/3, spoon 1/3. The full per-word table (wrong predictions, runner-up, wrong words said) is in `results/air_eval/c50_split.md`.

### Interpretation (honest)
- **Old words: adding 20 words costs a little on the old ones, but it is not significant at n = 90.** 81 vs 86 of 90 (90.0% vs 95.6%), p = 0.0625, with all 5 discordant drawings going the same way and a mean p(true) drop whose bootstrap CI excludes 0. The QD test shows the same direction: on the old words the 50-word model averages 91.2% per class vs 93.0% top-1 for the 30-word model. These are the same 30000 QD test drawings (the 30-word test key_ids are all in the 50-word test split, 1000 per class in both), but I did not run a paired test on them. More words means more neighbours to confuse with, and some of the new words (candle, donut, flower) take drawings from old ones.
- **New words: 59/60 top-1, but read it with two caveats.** n = 60 gives a CI of [91.1, 99.7]. And these drawings were recorded with the 50-word model's live guesses on screen, so the drawer may have drawn towards what the model reads; the old-word drawings were not. The 98.3% vs 90.0% difference between new and old words should not be read as "new words are easier".
- **Say rule: the 50-word AI speaks a little less and later.** On the old words it says the target on 77.8% vs 82.2% for the 30-word model (paired p = 0.219, not significant) and is silent on 20.0% vs 15.6%. Wrong words per drawing are about the same (0.26-0.28 vs 0.27). On the new words it waits longer: median 85.0% drawn vs 66.0% on the old words, and five words (beard, banana, compass, ear, spoon) are said on at most 1 of 3. A likely reason (not tested): with 50 classes a partial drawing has more plausible neighbours, so reaching 0.95 three times in a row takes more ink. The QD reference on the old words points the same way (70.8% vs 76.2% said).
- The 2026-11-15 drawings got more wrong words (0.61 per drawing, n = 18) than the 2026-11-09 ones (0.14, n = 42), mostly beard -> diamond x3 and clock -> moon x2; n = 18 is too small to call this a trend.

### Not verified
- No live rounds with the 50-word model yet: no human-vs-AI win rates, no voice rounds with the 50-word Whisper prompt.
- One training seed; the paired difference could change with another seed.
- All 150 drawings are by one person; the new-word drawings were made with the model's guesses visible.
- n = 3 per word: per-word rates are anecdotes.
