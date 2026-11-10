# Air Pictionary: human vs. AI, drawn in the air, running on a laptop CPU

Draw in the air with your index finger in front of a webcam. A friend guesses out loud (local Whisper speech-to-text) while a small doodle classifier guesses from the strokes. It is a team game, humans vs AI: one human draws, the other human and the AI race to guess, and the first correct guess wins the point. Rounds are untimed by default (`--round-seconds 20` brings back the 20 s timer). Everything runs locally on a laptop CPU, with no GPU and no cloud calls. It can also be played with a remote friend over a [WhatsApp video call](#play-over-a-whatsapp-call), or with two screens in the same room.

> **Rules and measured rounds.** The default game is untimed "Humans vs AI" (first correct guess wins the point; a stuck round ends with `x` skip and nobody scores) and is played first to 5 points. The AI now behaves like a player: it says a word out loud once it is at least 95% sure for 3 classifications in a row, wrong words included. All live rounds reported below (the 16 key-press rounds and the 13 voice rounds) were played with the earlier 20 s timed mode, a hidden AI and the old target-only lock at 0.5, so they are not comparable with rounds under the new rule; reproduce them with `--round-seconds 20 --threshold 0.5 --ui classic` (the AI then also says wrong words, which the old rule never did).

![The game window](docs/img/game_ui.png)

<!-- DEMO GIF: docs/img/demo.gif -->

Demo video: TODO

This is a one-week edge-AI project by Duru Gencay. The game is the vehicle; the engineering questions are the point: how much accuracy is lost when a model trained on mouse/touch doodles sees shaky air drawings, image model versus stroke-sequence model, how well calibrated the confidence is, and where the milliseconds go.

## Results at a glance

All numbers are for the live default model `cnn_28_aug` (a 127k-parameter CNN trained on 30 Quick, Draw! categories with air-style augmentation) unless stated. Air numbers come from a frozen test set of 90 of my own drawings (3 per class) that was never trained or tuned on, so the confidence intervals are wide.

| Question | Result |
|---|---|
| Air-vs-screen gap (CNN) | Quick, Draw! test 93.0% vs air test 95.6% (86/90). Gap -2.6 pp, 95% CI about -5 to +4: no measurable gap at n = 90 |
| Image CNN vs stroke GRU on air | 95.6% vs 84.4% (86 vs 76 of 90), exact McNemar p = 0.013. Clean GRU: 67.8% |
| Does the stroke model guess earlier? | No. Median "stably correct" at 55% (CNN) vs 60% (GRU) of the drawing; CNN ahead at every checkpoint from 50% on |
| Calibration | ECE 0.002 on Quick, Draw! test, 0.029 on air (5 bins; 0.042 with 10 bins). Single classification of the finished drawing at p >= 0.5, on air: 97.7% selective accuracy, 95.6% coverage |
| AI "say" rule (game default, 0.95 x 3, replayed point by point on the 90 air drawings) | Says the target on 82.2% [73.1, 88.8] at a median 63% drawn, 0.27 wrong words per drawing (26.7% of drawings get at least one). The old target-only 0.5 lock: 96.7% at 50% drawn, but the same say-anything rule at 0.5 would blurt 2.24 wrong words per drawing. Finished drawings, no human racing: an upper bound on AI wins |
| Latency per classification (preprocess + forward) | 4.04 / 7.51 ms -> 2.20 / 3.26 ms median / p95 (1.8x median, 2.3x p95) |
| ONNX | fp32 forward 4.6x faster than torch (1.68 -> 0.37 ms, 1 thread); static int8 3.6x smaller but not faster; dynamic int8 17.6x slower |
| Voice | `tiny.en` best of three Whisper sizes: 76.3% match accuracy, 872 ms median per utterance. Friend won 11 of 13 voice rounds |

![Air vs screen accuracy](docs/img/air_vs_screen.png)

## Problem

Doodle recognition on Quick, Draw! is a solved-looking problem (about 93% top-1 on 30 classes here). The interesting part starts when the input is not a mouse drawing:

- **Domain gap.** Air drawings come from a fingertip tracked at camera frame rate. Compared with Quick, Draw! they have about 1.5x the jitter, about 2x the points per stroke, fewer strokes (the pen is often never "lifted") and many more hooked stroke ends from pen-up/pen-down lag (35-49% of stroke ends turn more than 45 degrees, versus 8%). See `results/air_eval/air_stats.md`.
- **Edge constraints.** Hand tracking, classification and speech recognition share one CPU, and the camera itself limits the frame rate.
- **A real-time race.** The AI guesses while the drawing is still being made, so what matters is not only accuracy at the end but how early a guess is right, and whether the AI knows when not to guess.

## How it works

```
camera thread (newest frame only)
  -> MediaPipe HandLandmarker (21 landmarks, VIDEO mode)
  -> gesture classifier (finger extension + hysteresis) -> debouncer (k = 3 frames)
       DRAW = index only (pen down), HOVER = index + middle, PALM = clear
  -> strokes, saved RAW as [[x],[y],[t_ms]]  (One Euro smoothing is display-only)
  -> shared preprocess: align, scale to 0-255, 1 px resample, RDP (eps 2)
  -> rasterize to 28x28
  -> CNN (ONNX Runtime, 1 thread) -> top-3 guesses
  -> say rule: the AI SAYS a label once it is top-1 with p >= 0.95 for 3 consecutive classifications
     (any label, each once per round); saying the target wins the point, a wrong word is shown to everyone

microphone
  -> energy VAD (cuts an utterance at a pause)
  -> faster-whisper tiny.en (int8, CPU)
  -> word matcher (plurals, synonyms, n-grams, restricted fuzzy match)
  -> race logic: first correct guess wins the point (a human match, or the AI saying the target); untimed by default, optional --round-seconds 20
```

Key design decisions:

- **One shared rasterizer and preprocess** for Quick, Draw! stroke data and air drawings. Air drawings go through the same simplification as Quick, Draw! "simplified" data, so air-vs-screen and CNN-vs-GRU comparisons are fair. (Test: an air-format drawing and the same shape pre-simplified rasterize to IoU 0.919.)
- **Raw strokes are saved**, so the same drawings can be replayed through different filters, models and prefix lengths without re-recording.
- **The air drawings are a frozen test set**, never used for training or tuning. Filter selection used a separate, small dev set (see Limitations).
- **Augmentation simulates air artefacts at stroke level**, before simplification: affine jitter, end hooks, pen-up connector segments, frame-rate resampling, low-frequency wobble and point jitter. Magnitudes were set from dev-set statistics only.
- **The GRU sees the same preprocessed input** as the CNN, encoded per point as `[dx, dy, new_stroke, x, y]`, so the comparison is about the representation, not the data.

## Results

### Air vs. screen

The CNN trained on Quick, Draw! only (`cnn_28`) gets 92.8% on the Quick, Draw! test split (n = 30000) and 92.2% on my air test set (83/90, Wilson 95% CI 84.8-96.2). The augmented CNN gets 93.0% and 95.6% (86/90, CI 89.1-98.3). The honest claim is "no measurable gap at n = 90": the gap confidence intervals span zero (roughly -5 to +8 pp), so a gap of a few points cannot be ruled out.

Smoothing the strokes did not help. Mild filters (display One Euro, moving average 3/5, Gaussian 64) changed 0-4 of 90 predictions with mixed sign, and strong ones erased real corners (the strongest collapses to 43%). Fingertip points are already sparse and RDP removes most jitter, so smoothing stays display-only.

Augmentation moved the air test from 83 to 86 correct (+3.3 pp) with three marginal flips and no regressions, but exact McNemar p = 0.25, so this is not significant. Quick, Draw! accuracy is unchanged (93.0 vs 92.8%). I kept it as the default because it costs nothing at inference and its training distribution matches the measured air statistics; the dev set (16 truncated live-round drawings) points the other way by two drawings, which is noise at that size.

### Image CNN vs. stroke-sequence model

The stroke model is a causal Conv1d + 2-layer GRU (199,646 parameters vs 127,486). On Quick, Draw! it is close to the CNN (91.3% vs 92.8%), but on air drawings the clean GRU collapses to 67.8% (CI 57.6-76.5), a 23.5 pp gap. The 28x28 raster acts as a noise filter that hides air-specific quirks (extra points, jitter corners, hooks, joined strokes); a point-sequence model reads each one directly. Air-style augmentation recovers it to 84.4% (p = 0.0026 vs the clean GRU), but it stays behind the augmented CNN (76 vs 86 of 90, p = 0.013) and is about 5x slower at typical length (9.1 vs 1.8 ms forward at 16 threads). For air drawings the input representation mattered more than the architecture.

![Early guess curves](docs/img/early_guess.png)

The hypothesis that a model reading strokes in order would guess sooner did not hold. Each drawing was replayed as growing prefixes (5% steps, full re-preprocessing like the live app).

| Model (air, n = 90) | Top-1 at 25 / 50 / 75 / 100% drawn | Median f_stable | Stably correct by 50% |
|---|---|---|---|
| `cnn_28_aug` | 16.7 / 51.1 / 81.1 / 95.6% | 55% | 47 |
| `rnn_seq_aug` | 11.1 / 43.3 / 66.7 / 84.4% | 60% | 38 |

The same holds on clean Quick, Draw! (median 55% vs 60%). Both need about half the drawing. A possible reason, not tested: the GRU was trained on full drawings only, and a partial raster looks like a plausible smaller drawing to the CNN. Median f_stable is over the drawings that end up stably correct, so read it together with the last column.

### Confidence calibration

![Reliability diagram](docs/img/reliability.png)

On the Quick, Draw! test split the CNN is well calibrated (ECE 0.002, n = 30000), so temperature scaling was skipped. On air (n = 90) ECE is 0.042 with 10 bins and 0.029 with 5 bins, and the model is slightly under-confident rather than over-confident; with 5-10 drawings in each mid-confidence bin the intervals are wide. The single-shot analysis (the finished drawing classified once) says: at p >= 0.5, 95.6% of air drawings are covered and 97.7% of those guesses are right (2 confidently wrong); at p >= 0.7 and 0.9 there are 0 confidently wrong on air, and on Quick, Draw! selective accuracy rises from 94.3% (0.5) to 99.1% (0.9).

The mid-drawing picture is different. Replaying prefixes, 80 of 90 air drawings are at some point confidently wrong (top-1 wrong with p >= 0.5), typically at a median of 10% drawn, when a single stroke looks like a moon, a lightning bolt or a moustache. This is why the AI's rule needs three consecutive classifications above the threshold rather than a single one, and why a confidence threshold alone is not a safe stopping rule for an AI that guesses while the drawing is still being made.

**The game rule, measured.** The AI now says any label that is top-1 at p >= 0.95 for 3 classifications in a row (each label once per round); saying the target wins the point, a wrong word is public. I replayed the 90 frozen air drawings point by point through the real game logic (`scripts/eval/eval_say_rule.py`, full tables in `results/calibration/say_rule.md`):

| Rule (air test, n = 90) | Says the target [95% CI] | Median % drawn at target | Wrong words per drawing | Drawings with >= 1 wrong word |
|---|---|---|---|---|
| old: target only, 0.5 x 3 | 96.7% [90.7, 98.9] | 50% | 0 (never says wrong words) | - |
| say any, 0.5 x 3 | 96.7% [90.7, 98.9] | 50% | 2.24 | 95.6% |
| say any, 0.9 x 3 | 86.7% [78.1, 92.2] | 60% | 0.47 | 42.2% |
| **say any, 0.95 x 3 (default)** | **82.2% [73.1, 88.8]** | **63%** | **0.27** | **26.7% [18.6, 36.6]** |
| say any, 0.99 x 3 | 71.1% [61.0, 79.5] | 67% | 0.10 | 10.0% |

A quiet AI wins less and later: 82% instead of 97%, and at 63% of the drawing instead of 50%. Requiring 3 in a row instead of 1 removes about a third of the wrong words (0.42 -> 0.27 per drawing) at no loss in wins. 0.9 vs 0.95 is not a significant difference at n = 90, so 0.95 is a design choice, not an optimum. These are finished drawings with no human racing and a drawer who cannot react to a wrong shout, so they are an upper bound on AI wins and on wrong words heard in a live round. I have not played rounds under the new rule at scale.

### Latency and ONNX

![Latency](docs/img/latency.png)

Where the time went: preprocessing, not the CNN, was the cost of the classifier. Resampling to 1 px inflates the points 5-16x and the original RDP issued one batch of numpy calls per split. A breadth-first batched RDP with batched align/round/dedupe produces **bit-identical** output (checked on 2240 air prefixes, 2010 Quick, Draw! drawings with 10,050 prefixes, and synthetic cases), so training is untouched, and makes the per-point cost about 3x flatter. Each change was measured in isolation on identical offline prefixes:

| Config (offline replay, 1 thread) | classify() median / p95 (ms) |
|---|---|
| torch + reference preprocess (Day 3 baseline) | 4.04 / 7.51 |
| torch + optimized preprocess | 3.53 / 4.69 |
| ONNX fp32 + reference preprocess | 2.70 / 6.09 |
| ONNX fp32 + optimized preprocess (final) | 2.20 / 3.26 |

Live, with the full app running, per-frame busy time (frame received to end of loop, so it includes rendering and the dashboard) went from 30.1 / 45.0 ms to 28.0 / 30.9 ms median / p95.[^p95] Most of the win is the p95: long drawings no longer spike. Giving torch its default thread pool made MediaPipe about 3 ms slower (22.2 vs 19.2 ms median hand tracking); `--threads 1` removes that contention. Hand tracking (about 19 ms) and rendering (about 6.6 ms) now dominate.

FPS is not a useful metric here: the webcam's auto-exposure caps it at 10-16 fps depending on room light (a fixed exposure gave 30 fps at a darker image), so busy ms per frame is the honest measure. The 28 ms busy time fits a 30 fps camera period of 33 ms.

[^p95]: The live p95 values are derived from the result CSVs by `scripts/report/make_charts.py` (busy p95 45.0 -> 30.9 ms). `NOTES.md` Table L quotes the in-app quit summary (44.8 / 30.8 ms); the two computations differ by 0.1-0.2 ms at p95. Medians are 30.1 -> 28.0 ms in both.

![ONNX](docs/img/onnx.png)

ONNX Runtime fp32 runs the forward pass 4.6x faster than torch at one thread (1.68 -> 0.37 ms) with identical predictions (max logit difference 1e-5; 86/90 on air for torch and ONNX). Static int8 (QDQ, per-channel weights, `reduce_range`) is 3.6x smaller (140 vs 500 KB) but not faster (0.40 ms): for a 127k-parameter CNN the quantize/dequantize nodes cost about what the int8 convolutions save. Dynamic int8 is 17.6x slower. The first static export lost about 2 pp on Quick, Draw! test (91.0%) from u8s8 saturation on a CPU without VNNI; 7-bit weights fixed it (99.4% agreement with torch).

### Voice guessing

The friend's speech goes through an energy VAD, faster-whisper (int8, CPU, a category list as the initial prompt) and a matcher that maps a transcript to a category. I recorded 38 utterances in my own voice and compared Whisper sizes with `scripts/bench/bench_stt.py` (2 CPU threads, no camera running):

| Model | Match accuracy | Raw accuracy | STT median / p95 (ms) |
|---|---|---|---|
| `tiny.en` | 76.3% | 73.7% | 872 / 1096 |
| `base.en` | 68.4% | 65.8% | 1837 / 2253 |
| `small.en` | 65.8% | 63.2% | 7107 / 7613 |

`tiny.en` was both the most accurate and the fastest on this speaker, so it is the default; bigger models second-guess short words ("tree" -> "Three."). The differences between sizes are not statistically solid (n = 38, one voice), but the 8x latency of `small.en` alone rules it out for a 20 s round. In 13 live voice rounds the friend won 11 and the AI 2, with a median of 6.8 s to the friend's correct word. This is not comparable to the earlier 16 rounds where the friend only pressed a key (13 AI wins), because the drawings and the friend's task differ; it is a plausibility check, not a statistic.

## What went wrong

The full list (20 items) is in [NOTES.md](NOTES.md#what-went-wrong). The most instructive:

1. **The camera set the frame rate, not my code.** Day 1 looked like a capture bottleneck (10 fps). It was auto-exposure in dim light; the driver also ignores the MJPG request and its property readback cannot be trusted. Only measuring delivered fps and image brightness gave the answer.
2. **The GRU collapsed on air drawings** (67.8% vs 92.2% for the CNN) while looking fine on Quick, Draw!. The rasterizer had been hiding the air quirks from the CNN. Augmentation recovered most but not all of it.
3. **The sequence model did not guess earlier,** contrary to my hypothesis. It was not a bug (the 100% point reproduces the full-drawing results exactly), but the loss only looked at full drawings.
4. **The AI is confidently wrong early.** 80 of 90 drawings pass through a confident wrong guess at some prefix, and live rounds showed cloud -> umbrella at p = 0.98. A threshold alone does not protect against this. When I made the AI say its guesses out loud, the 0.5 threshold would have blurted 2.24 wrong words per drawing; at 0.95 x 3 it is 0.27, at the price of winning only 82% of drawings instead of 97%.
5. **int8 did not pay off.** The first static export lost about 2 pp from saturation on a CPU without VNNI, and once fixed it was smaller but not faster. Dynamic int8 was 4-20x slower.
6. **Result files were overwritten three times** because output names were built from a config tag that did not change between runs. Names now carry model, backend and a start timestamp.
7. **My dev set was too small to select anything.** 16 truncated, player-biased drawings: one or two drawings decided every dev conclusion, and dev disagreed with test on the augmented model. The first 27-drawing test set was also at ceiling and could not measure anything, so I grew it to 90.
8. **Whisper mishears short words.** One-syllable words (key, mug, car, van, pear) fail at all sizes, and "dog" -> "Duck." is a wrong guess because duck is a category. The VAD also splits self-corrections ("dog, no, cat").

## Limitations

- **One drawer, one voice, one laptop.** The air test set, the STT benchmark and all live runs are me. Nothing here says how another person's drawings or accent would score.
- **90 air test drawings** (3 per class). The gap confidence intervals are roughly -5 to +8 pp, so small gaps and the augmentation effect (p = 0.25) cannot be resolved. Test drawings were made deliberately and are cleaner than hurried live drawings. The first 27 existed before the augmentation magnitudes were set; the magnitudes come from dev statistics only.
- **30 categories**, chosen to include five confusable pairs and four AR-sticker classes. Quick, Draw! has 345.
- **Quick, Draw! subset bias:** the first 8000 recognized drawings per class in file order, which favours finished, cleaner drawings.
- **Live runs are not paired.** Each run is a different drawing session (272-522 classifications), so the offline replay on identical prefixes is the controlled comparison and live numbers only confirm it. Live rounds are biased because the player adapts to the guesses; they are not the test set.
- **Two-player mode: the drawer must stay silent,** because the speech matcher cannot tell the drawer's voice from the guesser's. The second-monitor path and a fair race with the AI hidden are not yet verified.
- **The new AI rule was only replayed, not played.** The 82.2% / 0.27 numbers come from finished drawings with no human racing (an upper bound), and the 16 + 13 live rounds above used the old rule and a hidden AI, so they say nothing about the new game. The game UI, sounds and match flow were unit-tested and smoke-run only; not yet verified: a real WhatsApp call with the game window, a real second monitor, real speech with the sound effects on (the voice detector is muted while they play, plus a 120 ms tail; tested with synthetic audio only), and nobody has listened to the synthesised sounds yet.
- **FPS could not be measured cleanly** because the camera's auto exposure caps it. Whether the classifier would cost frames at a 30 fps camera was not tested.

## Related work

- **iNNk** ([project page](https://real.itu.dk/project/innk/), paper: [arXiv 2007.09177](https://arxiv.org/abs/2007.09177), "iNNk: A Multi-Player Game to Deceive a Neural Network"). A web-based multiplayer drawing game where players try to get a secret word across to each other through drawings without a neural network guessing it. It is adversarial (humans against the network) and uses mouse drawing; mine is a race with the AI as one of two guessers, with air input and everything on-device.
- **Outdraw.AI** ([Google AI competition page](https://ai.google.dev/competition/projects/outdrawai)). A party game by Tomo Kihara and Playfool for 2-6 people in which players draw so that humans can read the drawing but the AI cannot; per Google's page the AI guesser is built on Gemini. It is also adversarial and relies on a cloud model; mine is cooperative-competitive with a small local classifier.
- **Pictionary Vs. AI** (Mattel, 2023; [coverage](https://itsnicethat.com/news/pictionary-vs-ai-mattel-creative-industry-290923)). A board-game edition in which an AI guesses what players draw, using Google's Quick, Draw! dataset. Players draw on paper and a phone app does the guessing; there is no hand tracking or speech recognition, and there is no published evaluation that I know of.
- **Quick, Draw!** ([dataset](https://github.com/googlecreativelab/quickdraw-dataset), CC BY 4.0, about 50 million drawings in 345 categories). The training data for the classifier. Both the "raw" and "simplified" stroke formats and the 28x28 bitmaps exist; I use the simplified strokes through my own rasterizer.
- **Sketch-RNN** ([Ha and Eck, "A Neural Representation of Sketch Drawings", arXiv 1704.03477](https://arxiv.org/abs/1704.03477), 2017). An RNN that generates stroke-based drawings, trained on the same kind of data. It motivated the stroke-sequence baseline here, but my GRU is a classifier, not a generative model, and is not Sketch-RNN's architecture.
- **MediaPipe Hand Landmarker** ([docs](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker)). Detects hands and returns 21 landmarks per hand; used here through the Tasks API.
- **Whisper** ([Radford et al., "Robust Speech Recognition via Large-Scale Weak Supervision", arXiv 2212.04356](https://arxiv.org/abs/2212.04356)) and **faster-whisper** ([repository](https://github.com/SYSTRAN/faster-whisper)), a reimplementation of Whisper on the CTranslate2 engine that I run with int8 weights on the CPU.

## Reproduce

Python 3.13 on Windows 11 (developed and tested there only). From the repo root:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
# requirements.txt notes a CPU torch wheel: pip install torch --index-url https://download.pytorch.org/whl/cpu
```

**`data/` and `models/` are not in the repo.** That means the Quick, Draw! subset, the trained checkpoints and ONNX exports, the Whisper models and, importantly, **my 90-drawing air test set (`data/air/`) and the STT recordings are not included**. You can rebuild the Quick, Draw! data and retrain all models, but the air-vs-screen numbers, early-guess curves, calibration on air and the STT benchmark need your own air drawings and recordings (record air drawings with `play.py --label <category>` and `s`, keeping them as a frozen test set). The Quick, Draw! results (about 93% top-1) should reproduce; the air numbers are specific to my drawings. The MediaPipe hand model downloads to `models/` on first run.

```powershell
# 1. Data: 30 categories from configs/categories.txt (about 100 MB), then rasters + stroke caches
.venv\Scripts\python.exe scripts\data\download_quickdraw.py
.venv\Scripts\python.exe scripts\data\build_dataset.py
.venv\Scripts\python.exe scripts\data\build_dataset.py --stroke-cache --stroke-splits train val test   # val/test stroke caches, needed by scripts/train/train_rnn.py (train_cnn.py builds its own train cache)

# 2. Models
.venv\Scripts\python.exe scripts\train\train_cnn.py                    # baseline -> models/cnn_28.pt
.venv\Scripts\python.exe scripts\train\train_cnn.py --augment          # air-style augmentation -> models/cnn_28_aug.pt (live default)
.venv\Scripts\python.exe scripts\train\train_rnn.py [--augment]        # GRU comparison -> models/rnn_seq[_aug].pt
.venv\Scripts\python.exe scripts\train\export_onnx.py                  # models/cnn_28_aug{.onnx,.int8.onnx,.int8dyn.onnx}

# 3. Evaluation (needs data/air)
.venv\Scripts\python.exe scripts\eval\eval_air.py --model models/cnn_28_aug.pt
.venv\Scripts\python.exe scripts\eval\eval_early.py
.venv\Scripts\python.exe scripts\eval\calibration.py
.venv\Scripts\python.exe scripts\eval\eval_say_rule.py          # AI say rule replay -> results/calibration/say_rule.*
.venv\Scripts\python.exe scripts\bench\bench_latency.py [--quick]
.venv\Scripts\python.exe scripts\bench\bench_stt.py [--from-wavs]
.venv\Scripts\python.exe scripts\report\make_charts.py          # rewrites docs/img/*.png from results/

# 4. Play (untimed Humans vs AI, first to 5: first correct guess wins the point; the drawer rotates after every round)
.venv\Scripts\python.exe play.py                    # game window; n = new round, y = friend guessed, x = skip, d = engineering dashboard, q = quit
.venv\Scripts\python.exe play.py --first-to 3 --sound off   # shorter match, no sound effects
.venv\Scripts\python.exe play.py --ui classic       # the Day 1-7 dashboard window (also: --debug adds it to the game window)
.venv\Scripts\python.exe play.py --threshold 0.9 --lock-frames 3   # how sure the AI must be before it says a word (default 0.95 x 3)
.venv\Scripts\python.exe play.py --players "Anna,Ben"   # names on screen: "Anna draws - Ben guesses"
.venv\Scripts\python.exe play.py --round-seconds 20   # the old 20 s timed mode (all measured live rounds used it)
.venv\Scripts\python.exe play.py --voice            # friend guesses by voice (tiny.en)
.venv\Scripts\python.exe play.py --record           # also record the window to recordings/*.mp4
.venv\Scripts\python.exe scripts\report\make_gif.py recordings\<run>.mp4 --start 5 --end 15 --width 640 --fps 10
```

Tests live in `tests/` (for example `tests/test_strokes_equiv.py` for the bit-identical preprocess and `tests/test_onnx.py` for ONNX vs torch agreement) and several need the local data or models. They are run with pytest, which is not in `requirements.txt`: `.venv\Scripts\python.exe -m pip install pytest`, then `.venv\Scripts\python.exe -m pytest tests`. `python play.py --help` lists the live options (`--model`, `--backend`, `--threads`, `--round-seconds`, `--players`, `--ui`, `--debug`, `--first-to`, `--intro-seconds`, `--sound`, `--threshold`, `--lock-frames`, `--max-seconds`, `--reference-preprocess`, `--whisper-size`, `--record-path`, `--record-fps`).

## Two-player mode (two screens)

One laptop, two screens. The drawer looks at the laptop (camera, word, timer); the guesser looks at a second screen showing only the drawing, the elapsed clock (the timer with `--round-seconds`), the Humans vs AI score and the voice transcript, and guesses out loud with the same local speech-to-text.

Setup: Windows Settings -> System -> Display -> Multiple displays -> Extend, then

```powershell
.venv\Scripts\python.exe play.py --two-screen --voice
# --guesser-screen N picks the monitor (0 = primary; default: the first non-primary), --guesser-size WxH forces a size
```

The AI runs on the laptop as before. It is hidden from both players except for the words it says out loud (p >= 0.95 for 3 classifications in a row; the old rule showed nothing until a lock at 0.5) and a bare certainty meter. Its top-3 is a near-perfect hint for the guesser (95.6% top-1 on air drawings), and the drawer would adapt the drawing to it, the same bias as in my earlier live rounds. After a round both players see a timeline of how the AI's guess changed. The guesser window is built only from the round's public information, and tests check that the target and the AI's labels never reach it while a round is running.

The drawer has to stay silent: the matcher cannot tell whose voice it hears. The extra cost is small, about 2 ms of per-frame busy time (preliminary: measured offline and in short runs without a hand in view). I have not yet tested the fullscreen second-monitor path on a real second monitor or measured a fair friend-vs-AI race with the AI hidden (the 11/13 above was with the AI's top-3 visible).

## Play over a WhatsApp call

Play with a friend who is not in the room, through a normal WhatsApp video call. WhatsApp has no API, so the game does not plug into WhatsApp: it uses WhatsApp Desktop's window screen share, plus two things the laptop can already do (capture its own audio output, capture a screen region). Your friend installs nothing and can be on a Mac or a phone. Virtual cameras and virtual audio devices are generally not accepted by WhatsApp Desktop, so none are used. On Windows 11 24H2 or later the game and WhatsApp can share the webcam.

Two roles that alternate by themselves, with a session scoreboard (you / partner / AI):

- **You draw:** you draw in the air with the webcam. The shared window shows the drawing, timer and scores, but not the word or the AI's guesses; you see the word on your own dashboard. She guesses out loud and the game hears her through the call audio (WASAPI loopback).
- **She draws:** her WhatsApp video tile is screen-captured and run through the same MediaPipe pipeline (mirrored by default). The shared window shows only a card number; she looks up the word on a card sheet. You guess into your microphone. Nothing on your screen shows the word or the AI's guesses while a round is playing.

Setup:

```powershell
# 1. Once: make the secret card sheet and send it to her. Do not open it yourself.
.venv\Scripts\python.exe scripts\tools\make_cards.py --seed MYSEED
# 2. Start a WhatsApp video call on WhatsApp Desktop.
# 3. Start the game (add --role guess to start with her drawing, --select-region the first time, see below)
.venv\Scripts\python.exe play.py --call --deck MYSEED --partner-name Anna
# 4. In the call, share the window titled "air-pictionary - share this window".
# 5. Put WhatsApp and the game side by side so the game does not cover her video.
# 6. Once sharing has started, turn your WhatsApp camera off.
```

Step 6 matters: while WhatsApp and the game both use the webcam, each gets about 1 fps, and on this laptop the game's capture stays at about 1 fps even after WhatsApp lets go of the camera. In `--call` mode the game watches the webcam and reopens it by itself when it delivers fewer than 3 usable frames per second (black frames do not count) over 2 s. It retries at most every 5 s, backing off to 30 s while the camera stays bad. You can also press `w` to reopen it straight away. A reopen freezes the game for a few seconds (2.4 to 3.6 s measured while the camera was held elsewhere); scores and the screen share are kept. Use `--camera-reopen off` to disable the automatic reopen, or `--camera-reopen auto` to use it outside `--call`. Reopens are logged under `camera_reopen` in `results/live/capture_*.json`.

The first time she draws, run with `--select-region` to drag a box around her video tile; it is saved and reused. `r` swaps roles (the speech model is not reloaded; switching the audio source took 70-470 ms).

Rounds alternate by themselves. Press `n` once to start the first round. After every round the result stays up for 5 s with "Next round in 5 - Anna draws"; then the roles swap and the next round starts. During that countdown:

- `n` starts the next round straight away;
- `r` swaps the roles by hand, and the next round starts in the role you picked;
- `p` pauses the countdown. While paused, `n` and `r` work by hand; press `p` again to resume (the countdown starts over).

If the swap cannot happen (for example no `--deck` for her turn, or no screen region yet), the game keeps the current role and pauses instead of trying again. `--auto-next SECONDS` changes the countdown, and `--auto-next 0` turns the auto-flow off (manual `n` / `r`, as before).

A key bar at the bottom of the shared window lists the keys for the current role (`u` undo, `c` clear and `w` camera only while you draw). `h` hides or shows it. It is the only game window on your screen while she draws, and she sees it too, which is harmless. The round CSVs get an `auto` column (true = started by the countdown), and the `call` block of `results/live/capture_*.json` counts automatic rounds and swaps, pauses and fallbacks. Checked so far with unit tests and one scripted run (2 s countdown, 4 s rounds: automatic swaps into her turn and back, pause, resume, hidden key bar, `x` and `n` during the countdown); not yet in a real call.

Tips: she should draw slowly, in good light, with her hand large in the frame; turn the call volume up, because the speech detector uses an absolute volume threshold and quiet call audio may not trigger it; use `--remote-mirror off` if her drawings come out reversed.

Status: tracking her screen-captured video works (real call, one 60 s run: hand detected in 83.7% of frames including frames with the hand out of view, hand tracking 19.1 / 22.4 ms median / p95, see `results/remote/`). Not yet verified: complete rounds over a real call, the mirror orientation with her actual drawing, and voice detection on real call audio. Details in [NOTES.md](NOTES.md#whatsapp-call-mode).

## Repo layout

```
play.py                main app: camera, gestures, drawing, game window / dashboard, live guesses, rounds, matches, voice, sound, --record, --two-screen, --call
airdraw/
  paths.py, stats.py   repo paths (incl. results sub-folders), Wilson / binomial helpers
  categories.py        reads configs/categories.txt
  metrics.py           per-stage latency timer
  tracking/            camera thread, screen-region capture (call mode), MediaPipe hand tracker, gestures, One Euro filters, stroke storage
  ml/                  shared rasterizer (strokes), augmentation, CNN + GRU models, live classifier,
                       dataset/cache helpers, prefix replay
  game/                round logic + AI say rule (rounds.py), first-to-N matches (match.py), match flow (session_ui.py), call mode (call.py),
                       card deck, faster-whisper speech (mic or loopback, with sound ducking), transcript matcher
  ui/                  game window (game_view.py, theme.py, anim.py), sound effects, OpenCV dashboard + guesser view
                       (classic UI / --debug), second-screen placement, window recorder
scripts/
  data/                Quick, Draw! download, dataset build, air-vs-QD stroke stats
  train/               train_cnn, train_rnn, export_onnx
  eval/                eval_air, eval_early, calibration, eval_say_rule, paired_compare, gesture analysis
  bench/               camera, latency, STT, remote-tracking benchmarks, preprocess profile
  tools/               make_cards (secret card sheet for call mode), make_sounds (synthesises assets/sounds)
  report/              make_charts (docs/img), make_gif
tests/                 equivalence and unit tests
configs/               categories, augmentation magnitudes, synonym table
results/               raw measurements by topic: air_eval, calibration, camera, early_guess, gestures,
                       latency, live, stt, training
assets/sounds/         synthesised sound effects (WAV)
docs/img/              charts and the game screenshot used above
NOTES.md               detailed engineering log (day by day)
```

## Hardware

AMD Ryzen 7 5800H (8 cores / 16 threads, no VNNI), Windows 11, built-in laptop webcam at 640x480, CPU only. Python 3.13, torch 2.15 (CPU), onnxruntime 1.31, MediaPipe 1.2.2, faster-whisper 1.2.1.

## License

MIT, see [LICENSE](LICENSE). The Quick, Draw! dataset is licensed separately under CC BY 4.0.
