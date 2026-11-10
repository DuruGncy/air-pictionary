# CLAUDE.md: air-pictionary

## Project
One-week edge AI project for AI master's applications (incl. the Distributed AI major, University of Antwerp).
An air-drawing guessing game, human vs AI. The user draws in the air with their index finger in front of the
laptop webcam. A friend guesses out loud (local speech-to-text) and a doodle classifier also guesses.
First correct guess wins the round. Everything runs locally on the laptop CPU.

## Core features
1. MediaPipe fingertip tracking + gestures pen down/up/clear (done Day 1).
2. One Euro path smoothing.
3. Doodle classifier trained on Quick, Draw! (20-50 categories).
4. Live top-3 AI guesses while drawing. Rounds are UNTIMED by default (elapsed clock); the old 20 s timer is opt-in (`--round-seconds 20`).
5. Friend guesses by voice with local Whisper (likely faster-whisper) and smart word matching (synonyms, plurals, similar-sounding words).
6. Race logic "Humans vs AI": one human draws, the other human and the AI race, first correct guess wins the point; team score Humans x : y AI; drawer rotates after every round.

## Engineering goals (most important)
- **Air-vs-screen accuracy gap**: accuracy drop Quick, Draw! vs the user's air drawings, reduced with smoothing + augmentation (simulated shakiness). Air drawings are a small FROZEN TEST set, never used for training.
- **Image CNN vs stroke-sequence model**, including how early each guesses correctly (% of drawing needed).
- **Confidence calibration**: the AI only guesses when reasonably sure.
- **Latency per stage** (hand tracking, classifier, STT) + total FPS, then optimize with ONNX + quantization.
- Priority if time runs short: protect the air-vs-screen gap and latency/ONNX first, then early-guess; calibration can shrink to one reliability diagram.

## Optional extras (in order)
1. Round replay with a graph of AI guesses per stroke.
2. Doodles as AR stickers with face tracking (classifier decides placement, e.g. "hat" on head).
3. Few-shot custom categories (frites, Atomium).
4. Two players at once.

## Deliverables
Clean GitHub repo, strong README (problem, approach, results tables/charts, what went wrong, related work: iNNk, Outdraw.AI, Pictionary vs. AI), short demo video.

## 7-day plan
- Day 1: tracking, gestures, drawing. DONE (1b capture investigation and 1c gesture tuning also done).
- Day 2: Quick, Draw! subset + shared rasterizer + first CNN. DONE (92.8% test top-1).
- Day 3: live guesses + 20 s rounds. DONE (CNN live, round logic, 16 rounds logged; STT is Day 5).
- Day 4: smoothing, augmentation, air-vs-screen tests. DONE (air-vs-screen gap ~0 pp on 90 test drawings, CI about -5 to +8; smoothing does not help; augmentation 95.6% vs 92.2% air test, McNemar p = 0.25, kept as default).
- Day 5: stroke model, early-guess comparison, STT race. DONE (clean GRU collapses on air, 67.8% vs CNN 92.2%; augmentation recovers it to 84.4% but cnn_28_aug stays ahead, p = 0.013, 5x faster, and the sequence model does NOT guess earlier; voice rounds with tiny.en: friend won 11/13).
- Day 6: latency, ONNX, quantization. DONE (end-to-end classify 4.04/7.51 -> 2.20/3.26 ms, 1.8x median, 2.3x p95; preprocess was the cost, bit-identical batched RDP; ONNX fp32 4-5x faster forward; int8 3.6x smaller but not faster; `--threads 1` fixes the MediaPipe contention; live default onnx + threads 1).
- Day 7: README, charts, calibration DONE (ECE 0.002 QD / 0.029 air, 97.7% selective accuracy at the 0.5 lock on air; 80/90 air drawings confidently wrong at some prefix, median 10% drawn). Demo video pending (record with `play.py --voice --record`, cut a GIF with `scripts/report/make_gif.py`).
- Extra: two-screen two-player mode DONE (drawer on the laptop, guesser on a second screen via `--two-screen`; AI hidden from both until it locks; leak-safe via `Game.public_round_info()`; guesser-view render 11.2 -> 0.25 ms cached, two-screen costs ~2 ms of busy, preliminary; real second monitor and live rounds not verified). Fair-race rounds pending (~10 voice rounds vs Day 5's 11/13).
- Extra: WhatsApp call mode DONE, partly verified (`play.py --call`: WhatsApp Desktop screen-shares the window "air-pictionary - share this window"; partner's voice via WASAPI loopback; her video tile screen-captured with `mss` and tracked by the same pipeline; numbered card sheet for the secret word; `r` swaps roles; real 60 s call run: hand in 83.7% of frames, tracker 29.8 fps, hand_tracking 19.1/22.4 ms median/p95; full rounds over a real call, mirror orientation with her drawing and VAD on call audio NOT verified).

## Environment
- Windows 11, PowerShell, Python 3.13, venv `.venv` (run with `.venv\Scripts\python.exe`).
- opencv 5.0, mediapipe 1.2.2, numpy 2.5, matplotlib, Pillow (GIF), onnx + onnxruntime (Day 6), soundcard (WASAPI loopback, optional) and mss (screen-region capture) for call mode, both pure Python with cp313 wheels.
- MediaPipe: Tasks API only (HandLandmarker, VIDEO running mode). The legacy `mp.solutions` module does not exist.
- Before adding any dependency (torch, onnxruntime, faster-whisper...) check it has Python 3.13 Windows wheels.

## Design decisions
- **Strokes saved RAW** in Quick, Draw! raw format `[[x],[y],[t_ms]]` in ndjson with `frame_size`: Day 4 can replay identical drawings through different filters.
- **Smoothing is display-only for now** (`airdraw/tracking/filters.py`, One Euro): keeps the saved data unbiased.
- **ONE shared rasterizer** for both Quick, Draw! stroke data (not the 28x28 bitmaps) and air drawings. Air drawings are first converted with the same simplification as Quick, Draw! simplified data (align, scale to 0-255, 1 px resample, RDP eps 2), so CNN-vs-stroke and air-vs-screen comparisons are fair.
- **Air drawings never used for training**: they are the frozen test set.
- **Distance-based finger extension** (tip vs PIP distance from wrist): robust to hand rotation.
- **Hysteresis** on extension (on 1.15 / off 1.0): stops flicker near the threshold.
- **Gestures**: DRAW = index only, HOVER = index+middle, PALM = 4 fingers held (clear), NONE, OTHER.
- **Debouncer k=3 frames**, with pen-down backfill and pen-up tail drop: no broken strokes, no stray tail points.
- **VIDEO mode needs strictly increasing timestamps**: the tracker input must guarantee this.
- **`HandTracker` returns numpy (21,3) pixel coords**: backends can be swapped on Day 6 without touching game logic.

## Repo map
### Entry point
- `play.py`: main app: threaded camera loop, gestures, drawing, dashboard, label-key gesture logging, live CNN/GRU guesses, round mode (untimed by default; `--round-seconds N` default 0 = untimed, 20 = the old timed mode used for all Day 3-5 logs; `--players "Anna,Ben"` local / `--two-screen`, default "Player 1,Player 2": drawer rotates after every round, skips included; `--call` uses CallSession role swaps instead; `--model`, `--backend` default auto: onnx for CNN, torch for GRU or if the .onnx is missing, `--threads` default 1, `--reference-preprocess` for before/after), voice guessing (`--voice`, `--whisper-size`, default `tiny.en`), demo recording of the window (`--record`, `--record-path`, `--record-fps` default 30; mp4 to `recordings/`, cost shows as stage `record` inside `busy`), save to ndjson. Call mode: `--call` (WhatsApp video call on one laptop; tag `_call`), `--role draw|guess` (starting role; `r` swaps between rounds), `--deck SEED` (card sheet seed, required for role guess), `--partner-name`, `--my-name`, `--remote-mirror on|off` (default on), `--select-region` (pick her video tile, saved to `results/remote/region.json`, gitignored); `--camera-reopen auto|off` (default auto with `--call`, off otherwise: reopens the webcam when < 3 usable fps, black frames not counted, over 2 s, backoff 5 -> 30 s; `FpsWatchdog` in camera.py; webcam only, the window restarts on a swap back to role draw; events under `camera_reopen` in `capture_*.json`), key `w` = reopen the webcam by hand; `--auto-next SECONDS` (default 5 with `--call`, 0 = off: after each round a countdown, then the roles swap via `swap_roles()` and the round starts via `start_round()`; logic in `CallSession.round_ended/due/run_auto`; `n` = start now, `r` = manual swap cancels the automatic one, `p` = pause/resume, a failed auto swap pauses; round CSV column `auto`, counters in the capture JSON `call` block), `h` = hide/show the role-dependent key bar of the shared window (built from `KEY_BAR` next to `KEY_ACTIONS`; countdown/keys reach `GuesserView` only as the whitelisted `countdown=` / `keys=` fields); exclusive with `--two-screen`; non-call `--voice-source mic|loopback`. Two-player mode: `--two-screen` (drawer on the laptop, guesser window on a second screen showing the drawer's camera frame with the strokes, AI hidden until it locks; `--no-guesser-camera` = white canvas), `--guesser-screen N` (monitor index, 0 = primary, default first non-primary), `--guesser-size WxH` (default: the window's real client size); stage `render_guesser` inside `busy`; with `--record` both views are written side by side.
### airdraw/ (library)
- `airdraw/paths.py`: all repo paths incl. the `results/` sub-folders. `airdraw/stats.py`: `wilson`, `binom_two_sided`. `airdraw/categories.py`: reads `configs/categories.txt` (30 Quick, Draw! categories), shared by download, dataset build and the live app. `airdraw/metrics.py`: `StageTimer` (per-stage latency, summary, markdown, CSV).
- `airdraw/tracking/screen_source.py`: `mss` screen-region capture in its own thread (newest frame only, same interface as the camera reader), optional mirror, per-monitor DPI awareness in call mode only.
- `airdraw/tracking/camera.py`: threaded camera reader, newest frame only; `FpsWatchdog` (pure low-fps / black-frame reopen trigger with backoff), `is_black`, `CameraOpenError` (SystemExit subclass, caught by a reopen).
- `airdraw/tracking/hand_tracker.py`: MediaPipe HandLandmarker wrapper (Tasks API), downloads model to `models/` if missing.
- `airdraw/tracking/gestures.py`: finger extension, gesture classification, hysteresis `GestureClassifier`, `Debouncer`.
- `airdraw/tracking/drawing.py`: `Drawing` stroke storage (raw + display strokes), ndjson saving, Catmull-Rom rendering.
- `airdraw/tracking/filters.py`: `OneEuroFilter`, `PointFilter` (display smoothing), plus offline `smooth_strokes` (none/one-euro/moving-average/gaussian on saved raw strokes, used by `scripts/eval/eval_air.py`).
- `airdraw/ml/strokes.py`: the ONE shared rasterizer / simplification (`prepare()`, RDP, align, scale), used by Quick, Draw! data and air drawings.
- `airdraw/ml/augment.py`: stroke-level air-style augmentation (affine, hooks, connectors, wobble, jitter, frame-rate resampling) applied before `simplify_like_quickdraw`; config in `configs/augment.json`; used by `scripts/train/train_cnn.py`.
- `airdraw/ml/models.py`: CNN definition. `airdraw/ml/seq.py`: stroke-sequence encoding `[dx,dy,new_stroke,x,y]` (cap 100 points) from the shared `prepare()` output, plus the `DoodleGRU` model (causal 2x Conv1d + 2-layer GRU).
- `airdraw/ml/classifier.py`: `LiveClassifier` (preprocess = simplify+RDP+rasterize, model forward, top-3), training-identical input path; `load_classifier` loads either a CNN or a GRU checkpoint; stages `preprocess` and `cnn` timed; `backend` (torch/onnx) and `reference_preprocess` options (optimized batched-RDP preprocess is bit-identical to the reference).
- `airdraw/ml/dataset.py`: `stroke_cache_path`, `build_stroke_cache`, `ndjson_path`, `load_air`, `predict`. `airdraw/ml/prefix.py`: `n_points`, `k_for_fraction`, `prefix_strokes` (early-guess prefixes).
- `airdraw/game/rounds.py`: round state machine (untimed by default; timed opt-in via `duration_ms`; first correct guess wins: AI locks at p >= 0.5 for 3 consecutive classifications, or a human guess by key `y` / voice; outcomes ai/friend/time_up/skipped, a stuck round ends only with `x` skip, nobody scores; team score Humans vs AI). `info()` / `public_round_info()` carry `timed`, `elapsed`, `score_humans`; `time_left` / `duration` / `timer_frac` are None when untimed. Round CSVs gain `drawer`, `guesser`, `timed`. New `airdraw/game/turns.py`: `Turns` (drawer rotation for local / two-screen, `drawer` / `guesser` / `advance()`). `public_round_info()` is the only data the guesser window may use; `ai_history` (label changes with timestamps, `format_ai_history` -> `house@1.2s>cat@3.4s`) is a column in the round CSVs, the list is kept in ndjson meta.
- `airdraw/game/speech.py`: mic thread or WASAPI loopback thread (`source="loopback"`, `soundcard`), energy VAD, faster-whisper (int8 CPU, category initial_prompt, no_speech rejection); `set_source("mic"|"loopback")` switches at runtime without reloading Whisper (70-470 ms).
- `airdraw/game/call.py`: call-mode logic (roles draw/guess, session scoreboard Humans x : y AI (per-player counts host / partner / AI kept in `scores` in the logs), shared-window view; role guess shows only the card number). `airdraw/game/deck.py`: seeded secret card deck (`Deck`, `make_deck`, `card_target`; sha256-seeded, card numbers keep increasing across cycles of N categories, sheet covers cycles x 30 cards, default 90).
- `airdraw/game/matching.py`: transcript -> category matcher (plurals, synonyms, n-grams, last mention, restricted fuzzy); `configs/synonyms.json` is its synonym table.
- `airdraw/ui/dashboard.py`: OpenCV dashboard (sliders, toggles, buttons, status, latency; elapsed clock "m:ss" instead of the countdown bar when untimed, banner "Humans got it!", "Anna draws - Ben guesses"). `GuesserView` / `render_guesser_view`: cached, pixel-identical guesser-screen renderer (drawing, timer, scores, voice transcript only; optional `camera=` frame with strokes already drawn is resized into the canvas every call, INTER_LINEAR); Dashboard `ai_hidden` hides the AI panel until the lock.
- `airdraw/ui/screens.py`: monitor enumeration / placement of the guesser window (Windows Extend). `airdraw/ui/recorder.py`: `Recorder` (background-thread mp4 writer for `--record`).
### scripts/ (run as `python scripts/<stage>/<name>.py`, works from any cwd)
- `scripts/data/`: `download_quickdraw.py`, `build_dataset.py` (rasters + stroke caches), `air_stats.py` (air vs Quick, Draw! stroke statistics: jitter, hooks, spacing, used to size augmentation -> `results/air_eval/air_stats.*`).
- `scripts/train/`: `train_cnn.py` (`--augment` -> `models/cnn_28_aug.pt`, outputs in `results/training/`), `train_rnn.py` (GRU on the verified Day 2 split, optional augmentation -> `models/rnn_seq*.pt`, `results/training/rnn_*`), `export_onnx.py` (`cnn_28_aug` -> ONNX fp32 + static int8 QDQ (reduce_range) + dynamic int8 -> `models/*.onnx`, `results/latency/onnx_export.*`).
- `scripts/eval/`: `eval_air.py` (air-vs-screen: QD test vs air test/dev, filters, Wilson CIs, model selection on dev only -> `results/air_eval/`), `eval_early.py` (early-guess replay: raw prefixes at 5% steps, full re-preprocessing, air + QD reference, paired tests -> `results/early_guess/`), `calibration.py` (reliability / ECE / game-rule view of `cnn_28_aug` on QD test and air test -> `results/calibration/`, `docs/img/reliability.png`), `paired_compare.py` (paired McNemar + bootstrap between model eval CSVs -> `results/air_eval/paired_gru.md`), `analyze_gestures.py` (gesture reliability from a labelled CSV: per-gesture accuracy + flicker/min, 500 ms grace), `eval_gestures_offline.py` (replays saved landmarks through gesture variants).
- `scripts/bench/`: `bench_camera.py` (camera alone, no processing -> `results/camera/`), `bench_latency.py` (offline latency bench: preprocess old/new, forward per backend x threads, end-to-end -> `results/latency/latency_bench.*`), `bench_stt.py` (STT over recorded WAVs in `data/stt_bench/` -> `results/stt/stt_bench.*`), `profile_preprocess.py` (preprocess profile/breakdown), `bench_remote_tracking.py` (screen-captured call video through the tracker: capture/grab/hand-tracking latency, detection rate, flicker, mirror check -> `results/remote/`).
- `scripts/tools/`: `make_cards.py` (secret card sheet PNG + PDF from a seed -> `recordings/cards/`, prints only the path; the drawer-side player never opens it).
- `scripts/report/`: `make_charts.py` (README charts from `results/**/*.csv` only; no argparse: any run rewrites `docs/img/*.png`), `make_gif.py` (cuts a README GIF from a `--record` video, Pillow).
### Tests, docs, data
- `tests/`: `test_strokes_equiv.py`, `test_onnx.py` (equivalence), `test_record.py` (recorder), `test_two_screen.py`, `test_two_screen_app.py`, `test_call_mode.py`, `test_deck.py`, `test_turns.py` (drawer rotation), `test_loopback.py`, `test_screen_source.py`, `test_camera_reopen.py` (FpsWatchdog trigger / backoff / role-swap reset, released reader fails fast, key `w`), `test_guesser_view.py` (leak-safety: no target / AI labels in the guesser view while PLAYING; cached-vs-fresh render equivalence), plus unit tests for augment, classifier, early, filters, game, matching, seq, strokes, vad.
- `README.md`, `LICENSE` (MIT), `docs/img/`: the deliverable and its charts (`demo.gif` still to come). `NOTES.md`: engineering notes and tables that feed the README.
- `results/<topic>/`: raw measurement CSVs by topic: `air_eval/`, `calibration/`, `camera/`, `early_guess/` (caches `cache_*.npz` gitignored), `gestures/`, `latency/`, `live/` (latency, capture, round and voice-round logs; names include model, backend and a start timestamp, no more overwrites), `remote/` (call-mode tracking benches; `region.json` gitignored), `stt/`, `training/`.
- `data/air/`: the frozen air-drawing TEST set (never trained on). `data/air_rounds/`: drawings from live rounds, BIASED (the player adapts to the live guesses), NOT the test set; used only for round stats and preprocess-cost replay.
- `recordings/`: `--record` videos, gitignored.
- `models/`, `data/`: local only, gitignored. `models/cnn_28.pt` = Day 2 baseline; `models/cnn_28_aug.pt` = trained with air-style augmentation, live default (Day 4). `models/rnn_seq.pt` / `models/rnn_seq_aug.pt` = Day 5 GRU, clean / augmented (comparison only). `models/cnn_28_aug.onnx` (fp32, live default), `.int8.onnx`, `.int8dyn.onnx` = Day 6 exports. `models/whisper/` = cached faster-whisper models. `data/stt_bench/` = recorded WAVs for the STT benchmark.

## Conventions
- Raw measurements go to `results/<topic>/*.csv` (topics: air_eval, calibration, camera, early_guess, gestures, latency, live, remote, stt, training); findings and tables go to `NOTES.md` (feeds the README).
- Measure every optimization in isolation: each change gets its own before/after row.
- Report median + p95 with a 30-frame warm-up skip (`StageTimer.summary`).
- Never commit `data/` or `models/`.

## Workflow (user's explicit rule)
Claude acts as **mentor + orchestrator**:
- Goes one day at a time. Briefly explains the why, gives runnable code, and says what to measure for the README. Does not jump ahead unless asked.
- Claude does NOT write code itself: subagents write all code and project files. Claude briefs them, reviews diffs and verifies.
- Model per task: **opus** for subtle or correctness-critical code (threading, rasterizer, training/eval); **sonnet** for docs, routine scripts, running benchmarks; **haiku** only for trivial edits.
- Run agents on disjoint files in parallel.
- Agents never commit. Commit only on the user's say-so.
