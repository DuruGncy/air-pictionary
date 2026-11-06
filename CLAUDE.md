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
4. Live top-3 AI guesses while drawing, 20 s round timer.
5. Friend guesses by voice with local Whisper (likely faster-whisper) and smart word matching (synonyms, plurals, similar-sounding words).
6. Race logic friend vs AI with scores.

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
- Day 7: README, charts, calibration DONE (ECE 0.002 QD / 0.029 air, 97.7% selective accuracy at the 0.5 lock on air; 80/90 air drawings confidently wrong at some prefix, median 10% drawn). Demo video pending (record with `day1_draw.py --voice --record`, cut a GIF with `scripts/make_gif.py`).
- Extra: two-screen two-player mode DONE (drawer on the laptop, guesser on a second screen via `--two-screen`; AI hidden from both until it locks; leak-safe via `Game.public_round_info()`; guesser-view render 11.2 -> 0.25 ms cached, two-screen costs ~2 ms of busy, preliminary; real second monitor and live rounds not verified). Fair-race rounds pending (~10 voice rounds vs Day 5's 11/13).

## Environment
- Windows 11, PowerShell, Python 3.13, venv `.venv` (run with `.venv\Scripts\python.exe`).
- opencv 5.0, mediapipe 1.2.2, numpy 2.5, matplotlib, Pillow (GIF), onnx + onnxruntime (Day 6).
- MediaPipe: Tasks API only (HandLandmarker, VIDEO running mode). The legacy `mp.solutions` module does not exist.
- Before adding any dependency (torch, onnxruntime, faster-whisper...) check it has Python 3.13 Windows wheels.

## Design decisions
- **Strokes saved RAW** in Quick, Draw! raw format `[[x],[y],[t_ms]]` in ndjson with `frame_size`: Day 4 can replay identical drawings through different filters.
- **Smoothing is display-only for now** (`airdraw/filters.py`, One Euro): keeps the saved data unbiased.
- **ONE shared rasterizer** for both Quick, Draw! stroke data (not the 28x28 bitmaps) and air drawings. Air drawings are first converted with the same simplification as Quick, Draw! simplified data (align, scale to 0-255, 1 px resample, RDP eps 2), so CNN-vs-stroke and air-vs-screen comparisons are fair.
- **Air drawings never used for training**: they are the frozen test set.
- **Distance-based finger extension** (tip vs PIP distance from wrist): robust to hand rotation.
- **Hysteresis** on extension (on 1.15 / off 1.0): stops flicker near the threshold.
- **Gestures**: DRAW = index only, HOVER = index+middle, PALM = 4 fingers held (clear), NONE, OTHER.
- **Debouncer k=3 frames**, with pen-down backfill and pen-up tail drop: no broken strokes, no stray tail points.
- **VIDEO mode needs strictly increasing timestamps**: the tracker input must guarantee this.
- **`HandTracker` returns numpy (21,3) pixel coords**: backends can be swapped on Day 6 without touching game logic.

## Repo map
- `day1_draw.py`: main app: threaded camera loop, gestures, drawing, dashboard, label-key gesture logging, live CNN/GRU guesses, 20 s round mode (`--model`, `--backend` default auto: onnx for CNN, torch for GRU or if the .onnx is missing, `--threads` default 1, `--reference-preprocess` for before/after), voice guessing (`--voice`, `--whisper-size`, default `tiny.en`), demo recording of the window (`--record`, `--record-path`, `--record-fps` default 30; mp4 to `recordings/`, cost shows as stage `record` inside `busy`), save to ndjson. Two-player mode: `--two-screen` (drawer on the laptop, guesser window on a second screen, AI hidden until it locks), `--guesser-screen N` (monitor index, 0 = primary, default first non-primary), `--guesser-size WxH` (default: the window's real client size); stage `render_guesser` inside `busy`; with `--record` both views are written side by side.
- `analyze_day1.py`: gesture reliability from a labelled CSV (per-gesture accuracy + flicker/min, 500 ms grace).
- `airdraw/hand_tracker.py`: MediaPipe HandLandmarker wrapper (Tasks API), downloads model to `models/` if missing.
- `airdraw/gestures.py`: finger extension, gesture classification, hysteresis `GestureClassifier`, `Debouncer`.
- `airdraw/drawing.py`: `Drawing` stroke storage (raw + display strokes), ndjson saving, Catmull-Rom rendering.
- `airdraw/filters.py`: `OneEuroFilter`, `PointFilter` (display smoothing), plus offline `smooth_strokes` (none/one-euro/moving-average/gaussian on saved raw strokes, used by `eval_air.py`).
- `airdraw/augment.py`: stroke-level air-style augmentation (affine, hooks, connectors, wobble, jitter, frame-rate resampling) applied before `simplify_like_quickdraw`; config in `configs/augment.json`; used by `train_cnn.py`.
- `eval_air.py`: air-vs-screen evaluation (QD test vs air test/dev, filters, Wilson CIs, model selection on dev only) -> `results/day4_air_*`.
- `scripts/air_stats.py`: air vs Quick, Draw! stroke statistics (jitter, hooks, spacing) used to size augmentation -> `results/day4_air_stats.*`.
- `airdraw/metrics.py`: `StageTimer` (per-stage latency, summary, markdown, CSV).
- `airdraw/ui.py`: OpenCV dashboard (sliders, toggles, buttons, status, latency). `GuesserView` / `render_guesser_view`: cached, pixel-identical guesser-screen renderer (drawing, timer, scores, voice transcript only); Dashboard `ai_hidden` hides the AI panel until the lock.
- `airdraw/screens.py`: monitor enumeration / placement of the guesser window (Windows Extend).
- `tests/test_two_screen.py`, `tests/test_two_screen_app.py`, `tests/test_guesser_view.py`: leak-safety (no target / AI labels in the guesser view while PLAYING) and cached-vs-fresh render equivalence.
- `airdraw/camera.py`: threaded camera reader, newest frame only.
- `airdraw/classifier.py`: `LiveClassifier` (preprocess = simplify+RDP+rasterize, model forward, top-3), training-identical input path; `load_classifier` loads either a CNN or a GRU checkpoint; stages `preprocess` and `cnn` timed; `backend` (torch/onnx) and `reference_preprocess` options (optimized batched-RDP preprocess is bit-identical to the reference).
- `export_onnx.py`: exports `cnn_28_aug` to ONNX fp32 + static int8 QDQ (reduce_range) + dynamic int8 -> `models/*.onnx`, `results/day6_onnx_export.*`.
- `scripts/profile_preprocess.py`: preprocess profile/breakdown. `scripts/bench_latency.py`: offline latency bench (preprocess old/new, forward per backend x threads, end-to-end) -> `results/day6_latency_bench.*`. `tests/test_strokes_equiv.py`, `tests/test_onnx.py`: equivalence tests.
- `airdraw/seq.py`: stroke-sequence encoding `[dx,dy,new_stroke,x,y]` (cap 100 points) from the shared `prepare()` output, plus the `DoodleGRU` model (causal 2x Conv1d + 2-layer GRU).
- `train_rnn.py`: trains the GRU on the verified Day 2 split, optional air-style augmentation -> `models/rnn_seq*.pt`, `results/day5_rnn_*`.
- `eval_early.py`: early-guess replay (raw prefixes at 5% steps, full re-preprocessing, air + QD reference, paired tests) -> `results/day5_early_*`.
- `airdraw/speech.py`: mic thread, energy VAD, faster-whisper (int8 CPU, category initial_prompt, no_speech rejection).
- `airdraw/matching.py`: transcript -> category matcher (plurals, synonyms, n-grams, last mention, restricted fuzzy); `configs/synonyms.json` is its synonym table.
- `scripts/bench_stt.py`: STT benchmark over recorded WAVs (`data/stt_bench/`) -> `results/day5_stt_bench.*`.
- `scripts/paired_compare.py`: paired McNemar + bootstrap between model eval CSVs -> `results/day5_gru_paired.md`.
- `airdraw/game.py`: round state machine (20 s, AI locks at p >= 0.5 for 3 consecutive classifications, friend key, outcomes ai/friend/time_up/skipped). `public_round_info()` is the only data the guesser window may use; `ai_history` (label changes with timestamps, `format_ai_history` -> `house@1.2s>cat@3.4s`) is a column in the round CSVs, the list is kept in ndjson meta.
- `airdraw/categories.py`: reads `configs/categories.txt` (30 Quick, Draw! categories), shared by download, dataset build and the live app.
- `scripts/calibration.py`: Day 7 reliability / ECE / game-rule view of `cnn_28_aug` on QD test and air test -> `results/day7_calibration*`, `docs/img/reliability.png`.
- `scripts/make_charts.py`: README charts from `results/*.csv` only (no argparse: any run rewrites `docs/img/*.png`).
- `scripts/make_gif.py`: cuts a README GIF from a `--record` video (Pillow). `tests/test_record.py`: recorder test.
- `README.md`, `LICENSE` (MIT), `docs/img/`: the deliverable and its charts (`demo.gif` still to come).
- `bench_camera.py`: camera-alone benchmark, no processing.
- `results/`: raw measurement CSVs (latency, gesture logs); live result names include model, backend and a start timestamp (no more overwrites).
- `NOTES.md`: engineering notes and tables that feed the README.
- `data/air/`: the frozen air-drawing TEST set (never trained on). `data/air_rounds/`: drawings from live rounds, BIASED (the player adapts to the live guesses), NOT the test set; used only for round stats and preprocess-cost replay.
- `recordings/`: `--record` videos, gitignored.
- `models/`, `data/`: local only, gitignored. `models/cnn_28.pt` = Day 2 baseline; `models/cnn_28_aug.pt` = trained with air-style augmentation, live default (Day 4). `models/rnn_seq.pt` / `models/rnn_seq_aug.pt` = Day 5 GRU, clean / augmented (comparison only). `models/cnn_28_aug.onnx` (fp32, live default), `.int8.onnx`, `.int8dyn.onnx` = Day 6 exports. `models/whisper/` = cached faster-whisper models. `data/stt_bench/` = recorded WAVs for the STT benchmark.

## Conventions
- Raw measurements go to `results/*.csv`; findings and tables go to `NOTES.md` (feeds the README).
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
