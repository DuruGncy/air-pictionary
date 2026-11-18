# Air Pictionary

**Draw a word in the air with your finger. A friend and a small AI race to guess it. Everything runs locally on a Mac, on the CPU.**

![The game window](docs/img/game_ui.png)

<!-- DEMO GIF: docs/img/demo.gif -->

By Duru Gencay. I built this project to learn how to train my own AI model and how to make it better, and I turned that model into a game you play with your camera. Below you can read why I made it, how the game works, and what I found out on the way: how much accuracy is lost when a model trained on mouse and touch doodles sees shaky air drawings, whether an image model or a stroke-sequence model works better, and how well the AI knows when it is right. You can play it with a friend in the room, with two screens, or over a [WhatsApp video call](#playing-over-a-whatsapp-call).


## Results at a glance

All numbers are for the live default model `cnn_28_aug` (a 127k-parameter CNN trained on 30 Quick, Draw! categories with air-style augmentation) unless stated. Air numbers come from a frozen test set of 90 of my own drawings (3 per class) that was never trained or tuned on, so the confidence intervals are wide.

| Question | Result |
|---|---|
| Air-vs-screen gap (CNN) | Quick, Draw! test 93.0% vs air test 95.6% (86/90). Gap -2.6 pp, 95% CI about -5 to +4: no measurable gap at n = 90 |
| Image CNN vs stroke GRU on air | 95.6% vs 84.4% (86 vs 76 of 90), exact McNemar p = 0.013. Clean GRU: 67.8% |
| Does the stroke model guess earlier? | No. Median "stably correct" at 55% (CNN) vs 60% (GRU) of the drawing; CNN ahead at every checkpoint from 50% on |
| Calibration | ECE 0.002 on Quick, Draw! test, 0.029 on air (5 bins; 0.042 with 10 bins). Single classification of the finished drawing at p >= 0.5, on air: 97.7% selective accuracy, 95.6% coverage |
| AI "say" rule (game default, 0.95 x 3, replayed point by point on the 90 air drawings) | Says the target on 82.2% [73.1, 88.8] at a median 63% drawn, 0.27 wrong words per drawing (26.7% of drawings get at least one). The old target-only 0.5 lock: 96.7% at 50% drawn, but the same say-anything rule at 0.5 would blurt 2.24 wrong words per drawing. Finished drawings, no human racing: an upper bound on AI wins |
| ONNX | fp32 export gives the same predictions as torch (86/90 on air, max logit difference 1e-5); static int8 is 3.6x smaller |
| Voice | `tiny.en` best of three Whisper sizes: 76.3% match accuracy. Friend won 11 of 13 voice rounds |

## The game

One person draws in the air with their index finger in front of the Mac's camera. The other person guesses out loud. The AI guesses too, from the strokes. They race, and the first correct guess wins the point. It is a team game, **Humans vs AI**: the score reads "Humans x : y AI", a match is first to 5 (`--first-to`), and the drawer rotates after every round.

- **Gestures:** index finger up = draw (pen down); index and middle finger = hover (pen up); an open palm held for a moment = clear the drawing.
- **Voice guessing:** the guesser just says the word. Speech goes through local Whisper (`faster-whisper`, `tiny.en`) and a matcher that handles plurals, synonyms and similar-sounding words.
- **The AI plays like a person:** it says a word only when it is sure, that is, when the word is its top guess at p >= 0.95 for 3 classifications in a row. Saying the target wins the point for the AI. A wrong word is shown to everyone and the round goes on. Each word is said at most once per round.
- **Rounds are untimed** by default. A stuck round ends with `x` (skip) and nobody scores. `--round-seconds 20` brings back a 20 s timer.
- **Everything is local:** the Mac's CPU, no GPU, no cloud calls.

> **Rules and measured rounds.** All live rounds reported below (the 16 key-press rounds and the 13 voice rounds) were played with the earlier 20 s timed mode, a hidden AI and the old target-only lock at 0.5. They are not comparable with rounds under the current rule. Reproduce them with `--round-seconds 20 --threshold 0.5 --ui classic` (the AI then also says wrong words, which the old rule never did).

### How it works

```
camera thread (newest frame only)
  -> MediaPipe HandLandmarker (21 landmarks, VIDEO mode)
  -> gesture classifier (finger extension + hysteresis) -> debouncer (k = 3 frames)
       DRAW = index only (pen down), HOVER = index + middle, PALM = clear
  -> strokes, saved RAW as [[x],[y],[t_ms]]  (One Euro smoothing is display-only)
  -> shared preprocess: align, scale to 0-255, 1 px resample, RDP (eps 2)
  -> rasterize to 28x28   (the same input a Quick, Draw! drawing gets)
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

To play (details in [Reproduce](#reproduce)): `.venv/bin/python play.py`. Keys: `n` new round, `y` friend guessed, `x` skip, `d` engineering dashboard, `l` AI level, `q` quit.

## The process: what I tried and what I measured

Doodle recognition on Quick, Draw! looks like a solved problem (about 93% top-1 on 30 classes here). The interesting part starts when the input is not a mouse drawing:

- **Domain gap.** Air drawings come from a fingertip tracked at camera frame rate. Compared with Quick, Draw! they have about 1.5x the jitter, about 2x the points per stroke, fewer strokes (the pen is often never "lifted") and many more hooked stroke ends from pen-up/pen-down lag (35-49% of stroke ends turn more than 45 degrees, versus 8%). See `results/air_eval/air_stats.md`.
- **Edge constraints.** Hand tracking, classification and speech recognition share one CPU, and the camera itself limits the frame rate.
- **A real-time race.** The AI guesses while the drawing is still being made, so what matters is not only accuracy at the end but how early a guess is right, and whether the AI knows when not to guess.

Each part below is framed as: question, what I did, result, what I learned. The full tables are in [docs/ENGINEERING_LOG.md](docs/ENGINEERING_LOG.md).

![Air vs screen accuracy](docs/img/air_vs_screen.png)

### Air vs. screen

*Question:* does a model trained on screen doodles lose accuracy on shaky air drawings? *What I did:* trained a CNN on Quick, Draw! only (`cnn_28`) and an augmented one, and tested both on my 90 frozen air drawings. I also tried smoothing the strokes.

*Result:* the CNN trained on Quick, Draw! only gets 92.8% on the Quick, Draw! test split (n = 30000) and 92.2% on my air test set (83/90, Wilson 95% CI 84.8-96.2). The augmented CNN gets 93.0% and 95.6% (86/90, CI 89.1-98.3). The honest claim is "no measurable gap at n = 90": the gap confidence intervals span zero (roughly -5 to +8 pp), so a gap of a few points cannot be ruled out.

Smoothing the strokes did not help. Mild filters (display One Euro, moving average 3/5, Gaussian 64) changed 0-4 of 90 predictions with mixed sign, and strong ones erased real corners (the strongest collapses to 43%). Fingertip points are already sparse and RDP removes most jitter, so smoothing stays display-only.

Augmentation moved the air test from 83 to 86 correct (+3.3 pp) with three marginal flips and no regressions, but exact McNemar p = 0.25, so this is not significant. Quick, Draw! accuracy is unchanged (93.0 vs 92.8%). I kept it as the default because it costs nothing at inference and its training distribution matches the measured air statistics; the dev set (16 truncated live-round drawings) points the other way by two drawings, which is noise at that size.

*What I learned:* the gap is small or absent at this sample size, and the easy trick (smoothing) did nothing. The expected gain from augmentation could not be confirmed either.

### Image CNN vs. stroke-sequence model

*Question:* would a model that reads the strokes in order do better on air drawings, and guess sooner? *What I did:* trained a causal Conv1d + 2-layer GRU (199,646 parameters vs 127,486 for the CNN) on the same preprocessed input, then replayed every drawing as growing prefixes.

*Result:* on Quick, Draw! the GRU is close to the CNN (91.3% vs 92.8%), but on air drawings the clean GRU collapses to 67.8% (CI 57.6-76.5), a 23.5 pp gap. The 28x28 raster acts as a noise filter that hides air-specific quirks (extra points, jitter corners, hooks, joined strokes); a point-sequence model reads each one directly. Air-style augmentation recovers it to 84.4% (p = 0.0026 vs the clean GRU), but it stays behind the augmented CNN (76 vs 86 of 90, p = 0.013), with more parameters to run. For air drawings the input representation mattered more than the architecture.

![Early guess curves](docs/img/early_guess.png)

The hypothesis that a model reading strokes in order would guess sooner did not hold. Each drawing was replayed as growing prefixes (5% steps, full re-preprocessing like the live app).

| Model (air, n = 90) | Top-1 at 25 / 50 / 75 / 100% drawn | Median f_stable | Stably correct by 50% |
|---|---|---|---|
| `cnn_28_aug` | 16.7 / 51.1 / 81.1 / 95.6% | 55% | 47 |
| `rnn_seq_aug` | 11.1 / 43.3 / 66.7 / 84.4% | 60% | 38 |

The same holds on clean Quick, Draw! (median 55% vs 60%). Both need about half the drawing. A possible reason, not tested: the GRU was trained on full drawings only, and a partial raster looks like a plausible smaller drawing to the CNN. Median f_stable is over the drawings that end up stably correct, so read it together with the last column.

*What I learned:* a more "natural" model for the data was worse, because the rasterizer was quietly doing useful work. My hypothesis about early guessing was wrong.

### Confidence calibration

*Question:* can the AI tell when it is sure, so it only speaks when it should? *What I did:* measured reliability and expected calibration error (ECE) on Quick, Draw! test and on air, then replayed prefixes to see what happens mid-drawing.

![Reliability diagram](docs/img/reliability.png)

*Result:* on the Quick, Draw! test split the CNN is well calibrated (ECE 0.002, n = 30000), so temperature scaling was skipped. On air (n = 90) ECE is 0.042 with 10 bins and 0.029 with 5 bins, and the model is slightly under-confident rather than over-confident; with 5-10 drawings in each mid-confidence bin the intervals are wide. The single-shot analysis (the finished drawing classified once) says: at p >= 0.5, 95.6% of air drawings are covered and 97.7% of those guesses are right (2 confidently wrong); at p >= 0.7 and 0.9 there are 0 confidently wrong on air, and on Quick, Draw! selective accuracy rises from 94.3% (0.5) to 99.1% (0.9).

The mid-drawing picture is different. Replaying prefixes, 80 of 90 air drawings are at some point confidently wrong (top-1 wrong with p >= 0.5), typically at a median of 10% drawn, when a single stroke looks like a moon, a lightning bolt or a moustache. This is why the AI's rule needs three consecutive classifications above the threshold rather than a single one, and why a confidence threshold alone is not a safe stopping rule for an AI that guesses while the drawing is still being made.

**The game rule, measured.** The AI says any label that is top-1 at p >= 0.95 for 3 classifications in a row (each label once per round); saying the target wins the point, a wrong word is public. I replayed the 90 frozen air drawings point by point through the real game logic (`scripts/eval/eval_say_rule.py`, full tables in `results/calibration/say_rule.md`):

| Rule (air test, n = 90) | Says the target [95% CI] | Median % drawn at target | Wrong words per drawing | Drawings with >= 1 wrong word |
|---|---|---|---|---|
| old: target only, 0.5 x 3 | 96.7% [90.7, 98.9] | 50% | 0 (never says wrong words) | - |
| say any, 0.5 x 3 | 96.7% [90.7, 98.9] | 50% | 2.24 | 95.6% |
| say any, 0.9 x 3 | 86.7% [78.1, 92.2] | 60% | 0.47 | 42.2% |
| **say any, 0.95 x 3 (default)** | **82.2% [73.1, 88.8]** | **63%** | **0.27** | **26.7% [18.6, 36.6]** |
| say any, 0.99 x 3 | 71.1% [61.0, 79.5] | 67% | 0.10 | 10.0% |

A quiet AI wins less and later: 82% instead of 97%, and at 63% of the drawing instead of 50%. Requiring 3 in a row instead of 1 removes about a third of the wrong words (0.42 -> 0.27 per drawing) at no loss in wins. 0.9 vs 0.95 is not a significant difference at n = 90, so 0.95 is a design choice, not an optimum. These are finished drawings with no human racing and a drawer who cannot react to a wrong shout, so they are an upper bound on AI wins and on wrong words heard in a live round. I have not played rounds under the new rule at scale.

*What I learned:* good calibration on finished drawings does not protect an AI that speaks mid-drawing. The rule (a high threshold plus three in a row) matters more than the calibration curve.

### Speed and ONNX

*Question:* where does the time go, and can I make it faster without changing any result? *What I did:* profiled the live loop, then changed one thing at a time and measured each change in isolation on identical offline prefixes.

*Result:* the CNN forward pass was not the expensive part of a classification; the preprocessing was. Resampling to 1 px inflates the points 5-16x, and the original RDP issued one batch of numpy calls per split. A breadth-first batched RDP with batched align/round/dedupe produces **bit-identical** output (checked on 2240 air prefixes, 2010 Quick, Draw! drawings with 10,050 prefixes, and synthetic cases), so training is untouched, and the cost per point grows much more slowly. Long drawings no longer cause slow frames.

The live classifier runs on ONNX Runtime fp32 with one thread (`--threads 1`), so it does not compete with MediaPipe hand tracking for CPU cores. The ONNX export gives identical predictions to torch (max logit difference 1e-5; 86/90 on air for both). Static int8 (QDQ, per-channel weights, `reduce_range`) makes the model 3.6x smaller (140 vs 500 KB), but it is not the default: for a 127k-parameter CNN the quantize/dequantize nodes eat up most of what the int8 convolutions could save.

Timings depend on the machine, so they are not listed here. `scripts/bench/bench_latency.py` measures the classifier and `scripts/bench/bench_stt.py` the speech recognition on your own Mac.

*What I learned:* measure before optimizing. The model was never the slow part, and quantization is not automatically a win for a tiny network.

### Voice guessing

*Question:* which Whisper size is best for short spoken guesses on a CPU? *What I did:* the guesser's speech goes through an energy VAD, faster-whisper (int8, CPU, a category list as the initial prompt) and a matcher that maps a transcript to a category. I recorded 38 utterances in my own voice and compared Whisper sizes with `scripts/bench/bench_stt.py`.

| Model | Match accuracy | Raw accuracy |
|---|---|---|
| `tiny.en` | 76.3% | 73.7% |
| `base.en` | 68.4% | 65.8% |
| `small.en` | 65.8% | 63.2% |

*Result:* `tiny.en` was the most accurate on this speaker, and as the smallest model it is also the fastest, so it is the default; bigger models second-guess short words ("tree" -> "Three."). The differences between sizes are not statistically solid (n = 38, one voice), but a bigger model brings no accuracy gain here and only adds waiting time. In 13 live voice rounds the friend won 11 and the AI 2, with a median of 6.8 s to the friend's correct word. This is not comparable to the earlier 16 rounds where the friend only pressed a key (13 AI wins), because the drawings and the friend's task differ; it is a plausibility check, not a statistic.

*What I learned:* the smallest model wins when the words are short and the guess has to come back within a few seconds.

### What went wrong

The full list is in [docs/ENGINEERING_LOG.md](docs/ENGINEERING_LOG.md#what-went-wrong). The most instructive:

1. **The GRU collapsed on air drawings** (67.8% vs 92.2% for the CNN) while looking fine on Quick, Draw!. The rasterizer had been hiding the air quirks from the CNN. Augmentation recovered most but not all of it.
2. **The sequence model did not guess earlier,** contrary to my hypothesis. It was not a bug (the 100% point reproduces the full-drawing results exactly), but the loss only looked at full drawings.
3. **The AI is confidently wrong early.** 80 of 90 drawings pass through a confident wrong guess at some prefix, and live rounds showed cloud -> umbrella at p = 0.98. A threshold alone does not protect against this. When I made the AI say its guesses out loud, the 0.5 threshold would have blurted 2.24 wrong words per drawing; at 0.95 x 3 it is 0.27, at the price of winning only 82% of drawings instead of 97%.
4. **Result files were overwritten three times** because output names were built from a config tag that did not change between runs. Names now carry model, backend and a start timestamp.
5. **My dev set was too small to select anything.** 16 truncated, player-biased drawings: one or two drawings decided every dev conclusion, and dev disagreed with test on the augmented model. The first 27-drawing test set was also at ceiling and could not measure anything, so I grew it to 90.
6. **Whisper mishears short words.** One-syllable words (key, mug, car, van, pear) fail at all sizes, and "dog" -> "Duck." is a wrong guess because duck is a category. The VAD also splits self-corrections ("dog, no, cat").
7. **Three designs for the AI levels failed before the current one.** See the next section.

## Difficulty levels: making it more fun

**Why.** Players found the AI too fast to be fun. The full model is strong: on my air drawings it is right on 95.6% of finished drawings, and under the say rule it says the target on 82.2%. A game needs an opponent a human can beat. So the AI has three levels, and each level shows something real about the model: it is a different checkpoint of the same CNN, not a handicap on the game rules.

**How.** The three levels are three models of the same CNN (same architecture, augmentation and seed), differing only in how many Quick, Draw! images per class they were trained on. The say rule is the same on every level (0.95 x 3, no delay). Levels were chosen on Quick, Draw! validation only (the share of validation images the model is at least 0.95 sure about: hard 74.7%, easy about half of that, normal halfway between); the air test set is report only.

![Learning curve](docs/img/learning_curve.png)

| level | train images / class | QD test top-1 | air top-1 [95% CI] | says the target (air replay) | wrong words / drawing | says nothing |
|---|---|---|---|---|---|---|
| easy | 100 | 80.3% | 80.0% [70.6, 87.0] | 43.3% [33.6, 53.6] | 0.09 | 51.1% |
| normal (default) | 300 | 86.1% | 85.6% [76.8, 91.4] | 67.8% [57.6, 76.5] | 0.18 | 25.6% |
| hard | 6000 | 93.0% | 95.6% [89.1, 98.3] | 82.2% [73.1, 88.8] | 0.27 | 15.6% |

A less trained model is less sure, so it mostly speaks less often: easy says nothing at all on about half of the 90 air drawings, and it says the target at a median 7.1 s against 6.1 s for hard. Accuracy climbs steadily with data: about 12-13% on the QD test at 5-10 images per class, 80% at 100, 86% at 300, 90% at 1000, 93% at 6000. The replay uses finished drawings with no human racing, so it is an upper bound on AI wins. Caveats: one training seed per rung, the smallest rungs are also limited by the number of optimizer steps (fixed 10 epochs, batch 256) and are noisy, and I have not played a live round at any level.

**The designs that failed first.** A reaction delay (4 / 2 / 0 s) worked mechanically but hid nothing about the model, so it stays only as the optional `--ai-delay`. Levels by accuracy band (51% and 77% QD validation accuracy) under the 0.95 x 3 rule left easy silent on every air drawing and normal silent on 60%: weak models are under-confident, not confidently wrong. Per-level thresholds chosen to match eagerness on validation (0.21 / 0.51 / 0.95) made easy say 3.73 wrong words per drawing, because confidence on finished validation drawings does not match confidence on partial ones. The final levels pick models by how often they are sure enough to speak, measured on validation.

**Using it.** Choose a level with `--difficulty easy|normal|hard`, or press `l` between rounds. The easy and normal models are not in the repo (`models/` is gitignored): the commands to recreate them are in [Reproduce](#reproduce), and the full table and the rejected designs are in [docs/ENGINEERING_LOG.md](docs/ENGINEERING_LOG.md#2026-11-11-ai-difficulty-levels-three-models-of-the-same-cnn). Measured by replay only: nobody has played a live round against easy or normal.

## Playing over a WhatsApp call

This is the game I wanted from the start: play with someone who is not in the room, through a normal WhatsApp video call. WhatsApp has no API, so the game does not plug into WhatsApp. It uses WhatsApp Desktop's window screen share, plus two things macOS can already do (capture the system audio, capture a screen region). Your partner installs nothing and can be on a Mac, a PC or a phone. No virtual cameras or virtual audio devices are used.

**macOS permissions.** The first time you run the game, macOS asks for **Camera** and **Microphone** access for the app you start it from (Terminal, iTerm or your IDE). Call mode also needs **Screen & System Audio Recording** for that app, so the game can capture your partner's video tile and the call audio, and WhatsApp needs the same permission to share a window. Grant them in System Settings -> Privacy & Security, then quit and reopen the terminal.

Two roles that alternate by themselves, with a session scoreboard (you / partner / AI):

- **You draw:** you draw in the air with the camera. You see the word in the strip under your own window; the shared window shows the drawing, timer and scores and a strip saying you are drawing, but not the word or the AI's guesses. Your partner guesses out loud and the game hears them through the call audio (macOS system audio capture).
- **Your partner draws:** their WhatsApp video tile is screen-captured and run through the same MediaPipe pipeline (mirrored by default). The word is shown to them in the strip under the shared window; your own window shows "<name> is drawing - word hidden". You guess into your microphone. Nothing on your screen shows the word or the AI's guesses while a round is playing.

The game opens two windows with the same picture: "air-pictionary - share this window" (share this one in WhatsApp) and "air-pictionary - my view (do NOT share)" (yours). With `--share-cover on` (default) your view sits exactly on top of the shared window and stays on top, so you cannot see your partner's word; do not minimise either window. `--share-cover off` places them side by side (for debugging: you can then see the word). Closing either window quits.

Setup:

```bash
# 1. Start a WhatsApp video call in WhatsApp for Mac.
# 2. Start the game (add --role guess to start with your partner drawing, --select-region the first time, see below)
.venv/bin/python play.py --call --partner-name Anna
# 3. In the call, share the window titled "air-pictionary - share this window" (never "my view").
# 4. Put WhatsApp and the game side by side so the game does not cover your partner's video.
# 5. Once sharing has started, turn your WhatsApp camera off.
```

`--deck SEED` and `scripts/tools/make_cards.py` are optional with the game UI: with a deck the word comes from a card sheet you sent your partner and the strip also shows "CARD N". `--ui classic` role guess still needs `--deck` (one shared window with only a card number).

Step 5 matters: your partner should see the game window, not your face, and the game and WhatsApp should not both be pulling frames from the camera. In `--call` mode the game watches the camera and reopens it by itself when it delivers fewer than 3 usable frames per second (black frames do not count) over 2 s. It retries at most every 5 s, backing off to 30 s while the camera stays bad. You can also press `w` to reopen it straight away. A reopen freezes the game for a few seconds; scores and the screen share are kept. Use `--camera-reopen off` to disable the automatic reopen, or `--camera-reopen auto` to use it outside `--call`. Reopens are logged under `camera_reopen` in `results/live/capture_*.json`.

The first time your partner draws, run with `--select-region` to drag a box around their video tile; it is saved and reused. `r` swaps roles (the speech model is not reloaded, only the audio source changes).

Rounds alternate by themselves. Press `n` once to start the first round. After every round the result stays up for 5 s with "Next round in 5 - Anna draws"; then the roles swap and the next round starts. During that countdown:

- `n` starts the next round straight away;
- `r` swaps the roles by hand, and the next round starts in the role you picked;
- `p` pauses the countdown. While paused, `n` and `r` work by hand; press `p` again to resume (the countdown starts over).

If the swap cannot happen (for example no `--deck` for your partner's turn with `--ui classic`, or no screen region yet), the game keeps the current role and pauses instead of trying again. `--auto-next SECONDS` changes the countdown, and `--auto-next 0` turns the auto-flow off (manual `n` / `r`, as before).

A key bar in the game picture lists the keys for the current role (`u` undo, `c` clear and `w` camera only while you draw). `h` hides or shows it. Your partner sees it too, which is harmless. The round CSVs get an `auto` column (true = started by the countdown), and the `call` block of `results/live/capture_*.json` counts automatic rounds and swaps, pauses and fallbacks. Checked so far with unit tests and one scripted run (2 s countdown, 4 s rounds: automatic swaps into your partner's turn and back, pause, resume, hidden key bar, `x` and `n` during the countdown); not yet in a real call.

Tips: your partner should draw slowly, in good light, with their hand large in the frame; turn the call volume up, because the speech detector uses an absolute volume threshold and quiet call audio may not trigger it; use `--remote-mirror off` if their drawings come out reversed.

Status: tracking the partner's screen-captured video works (real call, one 60 s run: hand detected in 83.7% of frames including frames with the hand out of view, see `results/remote/`). The two-window word routing is unit-tested and smoke-run once (no WhatsApp). Not yet verified: that WhatsApp's share captures the covered shared window, complete rounds over a real call (with the word strips), the mirror orientation with a partner's actual drawing, and voice detection on real call audio. With the cover on you can still expose the partner's word by moving your window or through WhatsApp's own share preview, and `--record` files contain the partner's word strip. Details in [docs/ENGINEERING_LOG.md](docs/ENGINEERING_LOG.md#whatsapp-call-mode).

## Two-screen mode

One Mac, two screens, same room. The drawer looks at the Mac (camera, word, timer); the guesser looks at a second screen showing only the drawing, the elapsed clock (the timer with `--round-seconds`), the Humans vs AI score and the voice transcript, and guesses out loud with the same local speech-to-text.

Setup: connect the second display, open System Settings -> Displays and make sure it extends your desktop (not mirrored), then

```bash
.venv/bin/python play.py --two-screen --voice
# --guesser-screen N picks the display (0 = main display; default: the first other display), --guesser-size WxH forces a size
```

The AI runs on the Mac as before. It is hidden from both players except for the words it says out loud (p >= 0.95 for 3 classifications in a row; the old rule showed nothing until a lock at 0.5) and a bare certainty meter. Its top-3 is a near-perfect hint for the guesser (95.6% top-1 on air drawings), and the drawer would adapt the drawing to it, the same bias as in my earlier live rounds. After a round both players see a timeline of how the AI's guess changed. The guesser window is built only from the round's public information, and tests check that the target and the AI's labels never reach it while a round is running.

The drawer has to stay silent: the matcher cannot tell whose voice it hears. I have not yet tested the fullscreen second-display path on a real second display or measured a fair friend-vs-AI race with the AI hidden (the 11/13 above was with the AI's top-3 visible).

## Train it on more words

The game plays with the 30 words in `configs/categories.txt`:

> sun, house, tree, fish, star, moon, cloud, lightning, umbrella, smiley face, eye, key, ladder, envelope, snowman, ice cream, cat, dog, cup, mug, apple, pear, car, van, bird, duck, hat, eyeglasses, moustache, crown

I also trained a **50-word model** (`configs/categories_50.txt`: the 30 above plus airplane, banana, snail, butterfly, flower, scissors, candle, diamond, compass, ear, hand, spoon, fork, donut, cookie, pizza, clock, hamburger, bowtie, beard). Its Quick, Draw! test top-1 is 91.88% (n = 50000; val 92.02%, test top-3 98.44%; 150,546 parameters; 10 epochs with augmentation, 6000 training images per class). That is a little below the 93.0% of the 30-word model with the same recipe: more words, more confusion. The weakest words are cup (68.0%), bird (68.2%) and moon (80.1%), and cup / mug is the most confused pair. On my air test set it gets 93.3% top-1 (140/150, 95% CI [88.2, 96.3]): 90.0% (81/90) [82.1, 94.6] on the 30 old words and 98.3% (59/60) [91.1, 99.7] on the 20 new words, which I drew with the 50-word model's guesses on screen, so read that number with care. On the same 90 old-word drawings the 30-word model gets 86/90; all 5 discordant drawings favour it, but the exact McNemar p = 0.0625 is not significant. With the say rule (0.95 x 3, finished drawings) it says the target on 76.0% of the 150 drawings, vs 82.2% for the 30-word model on its 90. Details: [engineering log](docs/ENGINEERING_LOG.md#2026-11-15-the-50-word-model-on-air-drawings). The model files are not in the repo, and I have not played live rounds with it. Raw files: `results/air_eval/c50_split.md`, `results/training/cnn_metrics_aug_c50.json`, `results/training/train_aug_c50.log`, `results/latency/onnx_export_c50.md`.

To train on your own list (the 50-word run is the template; each step is a normal script; training runs on the CPU and takes a while):

1. Write a word file like `configs/categories_50.txt`: one word per line, `#` starts a comment. Each word must be a Quick, Draw! category name (345 exist, see the [dataset](https://github.com/googlecreativelab/quickdraw-dataset)).
2. Download, build the dataset and train. Keep the same order of words everywhere:

```bash
.venv/bin/python scripts/data/download_quickdraw.py --categories configs/categories_50.txt
.venv/bin/python scripts/data/build_dataset.py --categories configs/categories_50.txt --out data/quickdraw/cache_28_c50.npz
.venv/bin/python scripts/train/train_cnn.py --augment --aug-config configs/augment.json --cache data/quickdraw/cache_28_c50.npz --tag _c50
.venv/bin/python scripts/train/export_onnx.py --model models/cnn_28_aug_c50.pt --cache data/quickdraw/cache_28_c50.npz --tag _c50
```

3. Play with it:

```bash
.venv/bin/python play.py --model models/cnn_28_aug_c50.pt
```

The game, the voice matcher and the Whisper prompt take their words from the loaded model's classes, so nothing else needs to change. `configs/synonyms.json` already has entries for the 50 words; a new word still matches itself and its plural, and you can add synonyms there. For a call with a card deck, make the sheet from the model: `.venv/bin/python scripts/tools/make_cards.py --seed <SEED> --model models/cnn_28_aug_c50.pt`.

**What happens to the AI levels with `--model`.** `--model` replaces the model of the starting level. The other two levels use the 30-word easy / normal / hard models, which have other class names than a 50-word model, so the game turns them off and keeps the 50-word model (`play.py`, `load_levels`, lines 542-546: "keep it, turn this level off"). Key `l` then answers "AI level stays ..., no other level available" and does nothing. The say rule stays the same (0.95 x 3, the same on every level). To get levels for your own word list, train three models on the same list (full, `--train-per-class 300`, `--train-per-class 100`, as in [Reproduce](#reproduce)) and point the table `LEVELS` in `airdraw/game/difficulty.py` at them; I have not tried this.

## Limitations

- **One drawer, one voice, one Mac.** The air test set, the STT benchmark and all live runs are me. Nothing here says how another person's drawings or accent would score.
- **90 air test drawings** (3 per class). The gap confidence intervals are roughly -5 to +8 pp, so small gaps and the augmentation effect (p = 0.25) cannot be resolved. Test drawings were made deliberately and are cleaner than hurried live drawings. The first 27 existed before the augmentation magnitudes were set; the magnitudes come from dev statistics only.
- **30 categories** in the default model, chosen to include five confusable pairs and four AR-sticker classes. Quick, Draw! has 345. A 50-word model exists and was tested on air drawings (see [Train it on more words](#train-it-on-more-words)), but it has no live rounds yet and no easy / normal levels.
- **Quick, Draw! subset bias:** the first 8000 recognized drawings per class in file order, which favours finished, cleaner drawings.
- **Live runs are not paired.** Each run is a different drawing session (272-522 classifications), so the offline replay on identical prefixes is the controlled comparison and live numbers only confirm it. Live rounds are biased because the player adapts to the guesses; they are not the test set.
- **Two-player mode: the drawer must stay silent,** because the speech matcher cannot tell the drawer's voice from the guesser's. The second-display path and a fair race with the AI hidden are not yet verified.
- **The new AI rule was only replayed, not played.** The 82.2% / 0.27 numbers come from finished drawings with no human racing (an upper bound), and the 16 + 13 live rounds above used the old rule and a hidden AI, so they say nothing about the new game. The game UI, sounds and match flow were unit-tested and smoke-run only; not yet verified: a real WhatsApp call with the game window, a real second display, real speech with the sound effects on (the voice detector is muted while they play, plus a 120 ms tail; tested with synthetic audio only), and nobody has listened to the synthesised sounds yet.
- **No timing numbers in this README.** Speed depends on the Mac and on room light (the camera's auto exposure changes its frame rate). Use the scripts in `scripts/bench/` to measure on your own machine.

## Related work

- **iNNk** ([project page](https://real.itu.dk/project/innk/), paper: [arXiv 2007.09177](https://arxiv.org/abs/2007.09177), "iNNk: A Multi-Player Game to Deceive a Neural Network"). A web-based multiplayer drawing game where players try to get a secret word across to each other through drawings without a neural network guessing it. It is adversarial (humans against the network) and uses mouse drawing; mine is a race with the AI as one of two guessers, with air input and everything on-device.
- **Outdraw.AI** ([Google AI competition page](https://ai.google.dev/competition/projects/outdrawai)). A party game by Tomo Kihara and Playfool for 2-6 people in which players draw so that humans can read the drawing but the AI cannot; per Google's page the AI guesser is built on Gemini. It is also adversarial and relies on a cloud model; mine is cooperative-competitive with a small local classifier.
- **Pictionary Vs. AI** (Mattel, 2023; [coverage](https://itsnicethat.com/news/pictionary-vs-ai-mattel-creative-industry-290923)). A board-game edition in which an AI guesses what players draw, using Google's Quick, Draw! dataset. Players draw on paper and a phone app does the guessing; there is no hand tracking or speech recognition, and there is no published evaluation that I know of.
- **Quick, Draw!** ([dataset](https://github.com/googlecreativelab/quickdraw-dataset), CC BY 4.0, about 50 million drawings in 345 categories). The training data for the classifier. Both the "raw" and "simplified" stroke formats and the 28x28 bitmaps exist; I use the simplified strokes through my own rasterizer.
- **Sketch-RNN** ([Ha and Eck, "A Neural Representation of Sketch Drawings", arXiv 1704.03477](https://arxiv.org/abs/1704.03477), 2017). An RNN that generates stroke-based drawings, trained on the same kind of data. It motivated the stroke-sequence baseline here, but my GRU is a classifier, not a generative model, and is not Sketch-RNN's architecture.
- **MediaPipe Hand Landmarker** ([docs](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker)). Detects hands and returns 21 landmarks per hand; used here through the Tasks API.
- **Whisper** ([Radford et al., "Robust Speech Recognition via Large-Scale Weak Supervision", arXiv 2212.04356](https://arxiv.org/abs/2212.04356)) and **faster-whisper** ([repository](https://github.com/SYSTRAN/faster-whisper)), a reimplementation of Whisper on the CTranslate2 engine that I run with int8 weights on the CPU.

## Reproduce

Python 3.13 on macOS (developed and tested there only). From the repo root, in Terminal:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
# on macOS the standard torch wheel from PyPI is fine; the game only uses the CPU
# tests and development (adds pytest): .venv/bin/python -m pip install -r requirements-dev.txt
```

The first run asks for Camera and Microphone access for your terminal app (see [macOS permissions](#playing-over-a-whatsapp-call)). If you click "Don't Allow" by mistake, turn it on in System Settings -> Privacy & Security and restart the terminal.

**`data/` and `models/` are not in the repo.** That means the Quick, Draw! subset, the trained checkpoints and ONNX exports, the Whisper models and, importantly, **my 90-drawing air test set (`data/air/`) and the STT recordings are not included**. You can rebuild the Quick, Draw! data and retrain all models, but the air-vs-screen numbers, early-guess curves, calibration on air and the STT benchmark need your own air drawings and recordings (record air drawings with `play.py --label <category>` and `s`, keeping them as a frozen test set). The Quick, Draw! results (about 93% top-1) should reproduce; the air numbers are specific to my drawings. The MediaPipe hand model downloads to `models/` on first run.

```bash
# 1. Data: 30 categories from configs/categories.txt (about 100 MB), then rasters + stroke caches
.venv/bin/python scripts/data/download_quickdraw.py
.venv/bin/python scripts/data/build_dataset.py
.venv/bin/python scripts/data/build_dataset.py --stroke-cache --stroke-splits train val test   # val/test stroke caches, needed by scripts/train/train_rnn.py (train_cnn.py builds its own train cache)

# 2. Models
.venv/bin/python scripts/train/train_cnn.py                    # baseline -> models/cnn_28.pt
.venv/bin/python scripts/train/train_cnn.py --augment          # air-style augmentation -> models/cnn_28_aug.pt (live default)
.venv/bin/python scripts/train/train_rnn.py [--augment]        # GRU comparison -> models/rnn_seq[_aug].pt
.venv/bin/python scripts/train/export_onnx.py                  # models/cnn_28_aug{.onnx,.int8.onnx,.int8dyn.onnx}
# AI levels easy / normal: same recipe on fewer images per class (play.py exits with these commands if a level model is missing)
.venv/bin/python scripts/train/train_cnn.py --augment --aug-config configs/augment.json --train-per-class 100 --tag _easy --out models/cnn_28_easy.pt
.venv/bin/python scripts/train/export_onnx.py --model models/cnn_28_easy.pt
.venv/bin/python scripts/train/train_cnn.py --augment --aug-config configs/augment.json --train-per-class 300 --tag _normal --out models/cnn_28_normal.pt
.venv/bin/python scripts/train/export_onnx.py --model models/cnn_28_normal.pt

# 3. Evaluation (needs data/air)
.venv/bin/python scripts/eval/eval_air.py --model models/cnn_28_aug.pt
.venv/bin/python scripts/eval/eval_early.py
.venv/bin/python scripts/eval/calibration.py
.venv/bin/python scripts/eval/eval_say_rule.py          # AI say rule replay -> results/calibration/say_rule.*
.venv/bin/python scripts/bench/bench_latency.py [--quick]
.venv/bin/python scripts/bench/bench_stt.py [--from-wavs]
.venv/bin/python scripts/report/make_charts.py          # rewrites docs/img/*.png from results/

# 4. Play (untimed Humans vs AI, first to 5: first correct guess wins the point; the drawer rotates after every round)
.venv/bin/python play.py                    # game window; n = new round, y = friend guessed, x = skip, d = engineering dashboard, q = quit
.venv/bin/python play.py --first-to 3 --sound off   # shorter match, no sound effects
.venv/bin/python play.py --ui classic       # the Day 1-7 dashboard window (also: --debug adds it to the game window)
.venv/bin/python play.py --difficulty easy   # weaker AI model (trained on less data; normal = default, hard = full model); l cycles the level between rounds
.venv/bin/python play.py --threshold 0.9 --lock-frames 3   # how sure the AI must be before it decides on a word (default 0.95 x 3 on every level; --ai-delay SECONDS adds an optional reaction delay, off by default)
.venv/bin/python play.py --players "Anna,Ben"   # names on screen: "Anna draws - Ben guesses"
.venv/bin/python play.py --round-seconds 20   # the old 20 s timed mode (all measured live rounds used it)
.venv/bin/python play.py --voice            # friend guesses by voice (tiny.en)
.venv/bin/python play.py --record           # also record the window to recordings/*.mp4
.venv/bin/python scripts/report/make_gif.py recordings/<run>.mp4 --start 5 --end 15 --width 640 --fps 10
```

Tests live in `tests/` (for example `tests/test_strokes_equiv.py` for the bit-identical preprocess and `tests/test_onnx.py` for ONNX vs torch agreement) and several need the local data or models. They are run with pytest, which is in `requirements-dev.txt` (`.venv/bin/python -m pip install -r requirements-dev.txt`), then `.venv/bin/python -m pytest tests`. `.venv/bin/python play.py --help` lists the live options (`--model`, `--backend`, `--threads`, `--round-seconds`, `--players`, `--ui`, `--debug`, `--first-to`, `--intro-seconds`, `--sound`, `--difficulty`, `--threshold`, `--lock-frames`, `--ai-delay`, `--max-seconds`, `--reference-preprocess`, `--whisper-size`, `--record-path`, `--record-fps`).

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
                       card deck, faster-whisper speech (mic or system audio, with sound ducking), transcript matcher
  ui/                  game window (game_view.py, theme.py, anim.py), sound effects, OpenCV dashboard + guesser view
                       (classic UI / --debug), second-screen placement, window recorder
scripts/
  data/                Quick, Draw! download, dataset build, air-vs-QD stroke stats
  train/               train_cnn, train_rnn, export_onnx
  eval/                eval_air, eval_early, calibration, eval_say_rule, eval_levels (learning curve, AI levels), paired_compare, gesture analysis
  bench/               camera, latency, STT, remote-tracking benchmarks, preprocess profile
  tools/               make_cards (optional secret card sheet for call mode), make_sounds (synthesises assets/sounds)
  report/              make_charts (docs/img), make_gif
tests/                 equivalence and unit tests
configs/               categories, augmentation magnitudes, synonym table
results/               raw measurements by topic: air_eval, calibration, camera, early_guess, gestures,
                       latency, live, stt, training
assets/sounds/         synthesised sound effects (WAV)
docs/img/              charts and the game screenshot used above
docs/ENGINEERING_LOG.md detailed engineering log (day by day)
```

## Platform

macOS, the Mac's built-in camera at 640x480, CPU only (no GPU). Python 3.13, torch 2.15, onnxruntime 1.31, MediaPipe 1.2.2, faster-whisper 1.2.1.

## License

MIT, see [LICENSE](LICENSE). The Quick, Draw! dataset is licensed separately under CC BY 4.0.