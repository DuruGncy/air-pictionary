"""Air Pictionary: draw in the air with your index finger, the Day 2 CNN guesses live (Day 3).

Gestures:  index only = draw | index+middle = move without drawing | open palm (hold) = clear
Keys:      s = save drawing (needs a label that is in configs/categories.txt)
           u = undo stroke   c = clear   q/Esc = quit
           [ / ] = thinner / thicker brush    b = next colour   (display only, saved data is raw)
Rounds:    n = new round (random target, clears the drawing)   y = friend guessed it   x = skip
           With --voice (Day 5) the mic listens during a round only; the friend's spoken guesses
           are transcribed locally (faster-whisper) and matched to a category (airdraw/matching.py).
           The target wins the round for the friend; a wrong category is shown in orange.
           `y` stays as a manual fallback.
           The AI wins when the target is its top-1 guess with p >= --threshold for
           --lock-frames consecutive classifications; otherwise time runs out after
           --round-seconds. Finished rounds (not skipped) are saved to --rounds-out, never to
           data/air (the frozen test set).
Gesture eval (ground truth while you hold a pose):
           1 = draw  2 = hover  3 = palm  4 = no hand  0 = stop labelling

The window is a dashboard (airdraw/ui.py): gesture state and fingers on the left,
live settings on the right (debounce, hysteresis, One Euro, brush), latency at the
bottom. The CLI flags only set starting values; everything can be changed live,
including the save label.

Examples:
  python day1_draw.py
  python day1_draw.py --label cat          # save air drawings to data/air/cat.ndjson
  python day1_draw.py --debounce 1         # no debouncing (for the comparison)
  python day1_draw.py --no-smooth          # show the raw, unfiltered line
  python day1_draw.py --no-hysteresis      # Day 1 single-threshold finger detection
  python day1_draw.py --no-classifier      # without the CNN (results tag _nocls)
  python day1_draw.py --threads 1          # CNN with one torch thread (tag _cls_threads1)
  python day1_draw.py --voice              # friend guesses by voice, whisper base.en (tag _voice_base.en)
  python day1_draw.py --voice --whisper-size tiny.en --stt-threads 1

Capture before/after (each change measurable on its own; results are tagged per config):
  1) python day1_draw.py --fourcc none --fps 0 --capture sync   # Day 1 baseline
  2) python day1_draw.py --capture sync                         # MJPG + 30 fps
  3) python day1_draw.py                                        # MJPG + 30 fps + threaded capture

Tracking / finger-test variants (tag gets a suffix only for non-default values):
  python day1_draw.py --min-det 0.3 --min-presence 0.3 --min-track 0.3   # _det0.3_pres0.3_track0.3
  python day1_draw.py --finger-method angle3d                            # _angle3d
  python day1_draw.py --hold-frames 4    # bridge hand dropouts of <= 4 frames  -> _hold4

While gesture labelling is on, every frame's landmarks (image + world) are also kept
and written to results/day1_landmarks_<tag>.npz at quit, so finger tests, hold-N and
debouncing can be compared offline with eval_gestures_offline.py (no re-recording).
"""
import argparse
import csv
import json
import random
import time
from datetime import datetime
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from airdraw.camera import SyncCamera, ThreadedCamera, format_reported, open_camera
from airdraw.categories import read_categories
from airdraw.drawing import Drawing, append_ndjson, render_strokes
from airdraw.filters import PointFilter
from airdraw.game import PLAYING, Game
from airdraw.gestures import INDEX_TIP, METHODS, Debouncer, Gesture, GestureClassifier
from airdraw.hand_tracker import HandTracker
from airdraw.metrics import StageTimer
from airdraw.ui import STATE_COLORS, Dashboard

WINDOW = "Air Pictionary"
CLEAR_HOLD_MS = 1000
BRUSH_COLORS = [(0, 0, 255), (255, 80, 0), (0, 170, 0), (20, 20, 20), (0, 140, 255)]  # BGR
# Keys map to the same action names the dashboard buttons send.
KEY_ACTIONS = {
    ord("q"): "quit", 27: "quit", ord("c"): "clear", ord("u"): "undo", ord("s"): "save",
    ord("["): "thinner", ord("]"): "thicker", ord("b"): "colour", ord("0"): "gt:off",
    ord("1"): "gt:draw", ord("2"): "gt:hover", ord("3"): "gt:palm", ord("4"): "gt:none",
    ord("n"): "round:new", ord("y"): "round:friend", ord("x"): "round:skip",
}
MESSAGE_MS = 3000  # how long a status message stays on screen
ROUND_CSV_COLS = ["target", "outcome", "duration_ms", "t_first_correct_ms", "t_lock_ms",
                  "frac_points_first_correct", "n_points", "top1_final", "p_top1_final"]
# Day 5 (voice): the Day 3 columns plus the friend's side. Times are on the round clock (ms).
# t_friend_correct_ms = end of the correct utterance (when the friend finished saying it);
# t_friend_recognized_ms = when STT + matching delivered it (when the game could react).
VOICE_CSV_COLS = ROUND_CSV_COLS + ["friend_via", "t_friend_correct_ms", "t_friend_recognized_ms",
                                   "n_utterances", "n_wrong_guesses", "n_late_utterances",
                                   "stt_ms_median", "transcripts"]


WARMUP_FRAMES = 30  # same as StageTimer.summary(skip_first): model init, auto exposure
FPS_WINDOW = 30     # loop FPS shown live = frames over the last N iterations' wall-clock time


def write_voice_rounds(path, rounds):
    """results/day5_rounds_<tag>.csv: Day 3 round columns + the friend's voice columns."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(VOICE_CSV_COLS)
        for r in rounds:
            utts = r.get("voice_utterances") or []
            in_round = [u for u in utts if not u.get("late")]
            stt = [u["stt_ms"] for u in utts]
            row = {**r, **dict(
                n_utterances=len(in_round),
                n_wrong_guesses=sum(1 for u in in_round if u["category"] and not u["correct"]),
                n_late_utterances=len(utts) - len(in_round),
                stt_ms_median=float(np.median(stt)) if stt else None,
                transcripts=" | ".join(
                    f"{u['t_speech_end_ms'] / 1000:.1f}s{' late' if u.get('late') else ''}: "
                    f"{u['text']} -> {u['category'] or '-'}" for u in utts))}
            wr.writerow(["" if row.get(c) is None else
                         (f"{row[c]:.4f}" if isinstance(row[c], float) else row[c]) for c in VOICE_CSV_COLS])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--debounce", type=int, default=3, help="frames; 1 = off")
    ap.add_argument("--label", type=str, default=None, help="category name for saved drawings")
    ap.add_argument("--out", type=Path, default=Path("data/air"))
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--no-smooth", action="store_true", help="draw raw points (no One Euro filter)")
    ap.add_argument("--min-cutoff", type=float, default=1, help="One Euro: lower = smoother when slow")
    ap.add_argument("--beta", type=float, default=0.05, help="One Euro: higher = less lag when fast")
    ap.add_argument("--no-hysteresis", action="store_true", help="single finger threshold (Day 1)")
    ap.add_argument("--fourcc", default="MJPG", help='camera pixel format; "none" = driver default')
    ap.add_argument("--fps", type=float, default=30, help="requested camera fps; 0 = don't set")
    ap.add_argument("--capture", choices=["sync", "threaded"], default="threaded",
                    help="sync = cap.read() in the loop (Day 1); threaded = background reader")
    ap.add_argument("--manual-exposure", type=float, default=None,
                    help="fixed exposure value (DSHOW scale, e.g. -6); default = auto exposure")
    ap.add_argument("--min-det", type=float, default=0.5, help="MediaPipe min hand detection confidence")
    ap.add_argument("--min-presence", type=float, default=0.5, help="MediaPipe min hand presence confidence")
    ap.add_argument("--min-track", type=float, default=0.5, help="MediaPipe min tracking confidence")
    ap.add_argument("--finger-method", choices=METHODS, default="distance",
                    help="distance = 2D tip/PIP distance ratio (Day 1); angle3d = PIP joint angle "
                         "from 3D world landmarks")
    ap.add_argument("--hold-frames", type=int, default=0,
                    help="bridge hand dropouts of up to N frames by reusing the last gesture "
                         "(no stroke points are added for held frames); 0 = off")
    ap.add_argument("--model", type=Path, default=Path("models/cnn_28_aug.pt"),
                    help="CNN checkpoint (default: Day 4 augmented model; Day 2 baseline is models/cnn_28.pt)")
    ap.add_argument("--no-classifier", action="store_true", help="no live guesses and no rounds")
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="AI wins when the target is its top-1 guess with p >= this ...")
    ap.add_argument("--lock-frames", type=int, default=3,
                    help="... for this many consecutive classifications")
    ap.add_argument("--round-seconds", type=float, default=20, help="round length")
    ap.add_argument("--threads", type=int, default=1,
                    help="torch intra-op threads for the CNN (default: 1, Day 6: more torch/ORT threads slow MediaPipe hand tracking by ~3 ms)")
    ap.add_argument("--backend", choices=["torch", "onnx", "onnx-int8", "onnx-int8dyn"], default=None,
                    help="classifier inference backend (ONNX = CNN only) (default: onnx for CNN checkpoints, torch for GRU; "
                         "if the .onnx file is missing or the model is a GRU, falls back to torch with a message; "
                         "an explicit value never falls back. Day 6: onnx 4-5x faster forward, identical predictions)")
    ap.add_argument("--reference-preprocess", action="store_true",
                    help="use the old (pre-optimization) slower preprocessing, for the before/after comparison")
    ap.add_argument("--rounds-out", type=Path, default=Path("data/air_rounds"),
                    help="where finished round drawings go (never data/air: that is the frozen test set)")
    ap.add_argument("--voice", action="store_true",
                    help="friend guesses out loud: local STT (faster-whisper) + word matching")
    ap.add_argument("--whisper-size", default="tiny.en",
                    help="faster-whisper model (tiny.en, base.en, small.en); default tiny.en: best on the real-voice bench (results/day5_stt_bench.md); downloaded to models/whisper")
    ap.add_argument("--stt-threads", type=int, default=2,
                    help="CTranslate2 threads for STT (leave cores for MediaPipe and torch)")
    ap.add_argument("--mic", type=int, default=None,
                    help="sounddevice input device index (default: system default mic)")
    args = ap.parse_args()
    run_stamp = datetime.now().strftime("%Y%m%d-%H%M%S")  # taken at program start; ends every result file name
    if args.voice and args.no_classifier:
        ap.error("--voice needs rounds, which need the classifier (drop --no-classifier)")
    if not args.no_classifier and not args.model.exists():
        ap.error(f"model {args.model} not found (train it with train_cnn.py, or use --no-classifier)")
    if args.rounds_out.resolve() == args.out.resolve():
        ap.error("--rounds-out must differ from --out: round drawings must not enter the frozen test set")
    fourcc = None if args.fourcc.lower() == "none" else args.fourcc
    fps_req = args.fps or None

    cap, reported = open_camera(args.camera, args.width, args.height, fourcc=fourcc, fps=fps_req,
                                manual_exposure=args.manual_exposure)
    print(f"requested: fourcc={fourcc or 'default'} fps={fps_req or 'default'} capture={args.capture}")
    print(format_reported(reported))
    timer = StageTimer()
    categories = read_categories()
    cnn, game = None, None  # live doodle classifier + round logic (None with --no-classifier)
    if not args.no_classifier:
        from airdraw.classifier import load_classifier  # imports torch: only when needed
        load_kw = dict(k=3, threads=args.threads, timer=timer, reference_preprocess=args.reference_preprocess)
        if args.backend is None:
            # Default: ONNX for CNN checkpoints; GRU (ValueError) or missing .onnx (FileNotFoundError) -> torch.
            try:
                cnn = load_classifier(args.model, backend="onnx", **load_kw)
                args.backend = "onnx"
            except ValueError as e:
                print(f"backend: onnx not available for {args.model} ({e}); using torch")
                args.backend = "torch"
            except FileNotFoundError as e:
                print(f"backend: {e}\n  -> falling back to torch (run export_onnx.py to enable onnx)")
                args.backend = "torch"
            if args.backend == "torch":
                cnn = load_classifier(args.model, backend="torch", **load_kw)
        else:
            cnn = load_classifier(args.model, backend=args.backend, **load_kw)
        game = Game(cnn.class_names, duration_ms=args.round_seconds * 1000, threshold=args.threshold,
                    lock_frames=args.lock_frames)
        shape = f"{cnn.size}x{cnn.size}" if cnn.size else f"{cnn.arch}, max_len {cnn.max_len}"
        print(f"classifier: {args.model} ({len(cnn.class_names)} classes, {shape}) | backend {args.backend} "
              f"| preprocess {'reference (old)' if args.reference_preprocess else 'optimized'}")
    voice, matcher = None, None  # Day 5: spoken guesses (None without --voice)
    if args.voice:
        from airdraw.matching import GuessMatcher
        from airdraw.speech import VoiceListener  # imports sounddevice; the model loads in the background
        matcher = GuessMatcher.from_config(cnn.class_names)
        voice = VoiceListener(args.whisper_size, cnn.class_names, cpu_threads=args.stt_threads,
                              device=args.mic)
        if voice.start(listening=False):
            print(f"voice: mic open ({args.mic if args.mic is not None else 'default'} device), "
                  f"loading whisper {args.whisper_size}...")
    voice_ui = None if voice is None else dict(enabled=voice.mic_ok, status=voice.state, listening=False,
                                               level=0.0, speaking=False, last_text=None, last_match=None,
                                               last_correct=False, stt_ms=None)
    round_utts = []  # utterances heard during the current round (dicts, round clock)
    last_round = None  # record of the last finished round (late STT results are attached to it)
    rng = random.Random()
    classifier = GestureClassifier(hysteresis=not args.no_hysteresis, method=args.finger_method)
    debouncer = Debouncer(args.debounce)
    drawing = Drawing()
    filter_params = dict(enabled=not args.no_smooth, min_cutoff=args.min_cutoff, beta=args.beta)
    pen_filter = PointFilter(**filter_params)     # smooths the stroke, reset at every pen-down
    cursor_filter = PointFilter(**filter_params)  # smooths the cursor dot while hovering
    dash = Dashboard(WINDOW, dict(
        debounce=debouncer.k, hysteresis=classifier.hysteresis, on=classifier.on, off=classifier.off,
        clear_hold_ms=CLEAR_HOLD_MS, smooth=not args.no_smooth, min_cutoff=args.min_cutoff,
        beta=args.beta, brush=0, thickness=4,
    ), BRUSH_COLORS, label=args.label, voice=voice is not None)
    s = dash.values  # live settings, edited by the dashboard
    pending = []  # points seen while pen-down was waiting for debounce
    tail = []  # points seen while pen-up was waiting for debounce (dropped unless drawing resumes)
    palm_since, cleared_this_hold = None, False
    gt, gesture_rows = None, []
    # Per-frame landmarks while labelling, for eval_gestures_offline.py.
    lm_log = dict(t_ms=[], gt=[], image=[], world=[], detected=[], score=[], raw=[], hand=[])
    nan21 = np.full((21, 3), np.nan, dtype=np.float32)
    # Dropout bridging (--hold-frames): last real gesture and frames held since the last detection.
    last_raw, last_cursor, missed = Gesture.NONE, None, None
    saved, fps_loop = 0, 0.0
    guesses = [] if cnn else None  # latest top-3 [(name, prob)]; None = classifier disabled
    cls_version = drawing.version  # Drawing.version at the last classification
    n_classified, rounds_saved = 0, 0
    message, message_until = None, 0.0
    t_ends = deque(maxlen=FPS_WINDOW + 1)  # wall-clock end of recent iterations
    cam_fps, t_cam_fps = None, 0.0
    n_frames, n_warm, t_warm = 0, 0, None
    # t_start before the reader exists, so every frame's arrival time is >= t_start.
    t_start = time.perf_counter()
    cam = ThreadedCamera(cap) if args.capture == "threaded" else SyncCamera(cap)

    def add_point(x, y, t):
        drawing.add_point(x, y, t, display=pen_filter(x, y, t))

    def show_message(msg, now):
        nonlocal message, message_until
        message, message_until = msg, now + MESSAGE_MS
        print(msg)

    def save(w, h, now):
        nonlocal saved
        if not dash.label:
            print("Type a label in the dashboard (or start with --label <category>) to save drawings.")
        elif dash.label not in categories:  # a typo would silently create a new class file
            show_message(f"label '{dash.label}' not in categories", now)
        elif drawing.is_empty():
            print("Nothing to save.")
        else:
            drawing.pen_up()
            rec = drawing.to_record(dash.label, (w, h), debounce=debouncer.k,
                                    hysteresis=classifier.hysteresis,
                                    finger_method=classifier.method, hold_frames=args.hold_frames)
            append_ndjson(rec, args.out / f"{dash.label}.ndjson")
            saved += 1
            print(f"Saved {dash.label} #{saved} ({len(rec['drawing'])} strokes)")
            drawing.clear()

    def flush_rounds(w, h):
        """Save the drawing of every round that just ended (skipped rounds and empty drawings are not saved).

        Round drawings go to --rounds-out, never to data/air: they stop when the AI locks or time
        runs out (truncated, and biased towards what the CNN already recognizes).
        """
        nonlocal rounds_saved, round_utts, last_round
        for r in game.pop_finished():
            if voice is not None:  # attach the friend's side before the record is written
                friend_voice = [u for u in round_utts if u["correct"] and u["used"]]
                r.update(friend_via=("voice" if friend_voice else "key") if r["outcome"] == "friend" else None,
                         t_friend_correct_ms=friend_voice[0]["t_speech_end_ms"] if friend_voice else None,
                         t_friend_recognized_ms=friend_voice[0]["t_recognized_ms"] if friend_voice else None,
                         voice_utterances=round_utts, whisper_size=args.whisper_size)
                round_utts, last_round = [], r
            print(f"Round over: target={r['target']!r} outcome={r['outcome']} "
                  f"t_lock_ms={r['t_lock_ms']} top1={r['top1_final']}")
            if r["outcome"] == "skipped" or drawing.n_points() == 0:
                continue
            meta = {k: v for k, v in r.items() if k not in ("target", "outcome")}
            # Stroke t values count from the first point; guess_history / t_lock_ms from round start.
            t_draw_start = round(drawing._t0 - game.t_start, 1) if drawing._t0 is not None else None
            rec = drawing.to_record(r["target"], (w, h), mode="round", round_outcome=r["outcome"],
                                    t_draw_start_ms=t_draw_start, model=str(args.model), **meta,
                                    debounce=debouncer.k, hysteresis=classifier.hysteresis,
                                    finger_method=classifier.method, hold_frames=args.hold_frames)
            append_ndjson(rec, args.rounds_out / f"{r['target']}.ndjson")
            rounds_saved += 1

    def handle_voice(now_ms):
        """Listen only while PLAYING; turn finished transcriptions into friend guesses."""
        playing = game.state == PLAYING
        if playing and not voice.listening:
            voice.resume()
        elif not playing and voice.listening:
            voice.pause()
        for r in voice.poll():
            with timer.time("match"):
                j = matcher.judge(r["text"], game.target)
            timer.add("stt", r["stt_ms"])
            current = r["gen"] == voice.gen and game.state == PLAYING
            # perf_counter seconds -> frame clock ms -> round clock ms
            u = dict(text=r["text"], category=j["category"], how=j["how"], correct=j["correct"],
                     t_speech_end_ms=round((r["t_speech_end"] - t_start) * 1000.0 - game.t_start, 1),
                     t_recognized_ms=round(now_ms - game.t_start, 1), stt_ms=round(r["stt_ms"], 1),
                     audio_ms=round(r["audio_ms"]), used=False)
            if current:
                round_utts.append(u)
                if j["correct"]:
                    u["used"] = game.friend_guessed(now_ms)
            elif last_round is not None and r["gen"] == voice.gen:
                # spoken during the round that just ended, recognised after it ended (e.g. the AI
                # locked while the friend's answer was still being transcribed): logged, no score
                u["late"] = True
                last_round.setdefault("voice_utterances", []).append(u)
            verdict = ("CORRECT" if j["correct"] else f"wrong ({j['category']})" if j["wrong"]
                       else "no category")
            print(f"voice: {r['text']!r} -> {verdict} [{j['how'] or '-'}] stt {r['stt_ms']:.0f} ms"
                  + ("" if current else " (not in a round)"))
            if r["gen"] == voice.gen:  # results of an older round do not overwrite the display
                voice_ui.update(last_text=r["text"], last_match=j["category"], last_correct=j["correct"],
                                stt_ms=r["stt_ms"])
        voice_ui.update(enabled=voice.mic_ok and voice.state != "error",
                        status=voice.error if voice.state == "error" else voice.state,
                        listening=voice.listening and voice.state == "ready", level=voice.level,
                        speaking=voice.in_speech)

    with HandTracker(num_hands=1, min_det=args.min_det, min_presence=args.min_presence,
                     min_track=args.min_track) as tracker:
        while True:
            t_frame = time.perf_counter()

            # sync: the read itself; threaded: waiting for a frame we haven't processed yet.
            ok, frame, cinfo = cam.read()
            t_got = time.perf_counter()  # frame in hand: everything after this is work, not waiting
            if not ok:
                print("Camera read failed (no new frame).")
                break
            timer.add("capture", cinfo["wait_ms"])
            # How old the frame is when processing starts (threaded: it may have waited).
            timer.add("frame_age", cinfo["age_ms"])
            frame = cv2.flip(frame, 1)  # mirror: moving right draws right
            h, w = frame.shape[:2]
            # Time of the frame, not of processing: MediaPipe tracking, the One Euro dt
            # and the saved stroke t values all describe when the hand was seen.
            now_ms = (cinfo["t_arrival"] - t_start) * 1000.0

            with timer.time("hand_tracking"):
                hands = tracker.process(frame, now_ms)

            with timer.time("logic"):
                debouncer.k = s["debounce"]
                classifier.hysteresis, classifier.on, classifier.off = s["hysteresis"], s["on"], s["off"]
                for f in (pen_filter, cursor_filter):
                    f.enabled = s["smooth"]
                    f.set_params(min_cutoff=s["min_cutoff"], beta=s["beta"])

                lm = hands[0] if hands else None
                world = tracker.last_world[0] if tracker.last_world else None
                if lm is not None:
                    hand = "detected"
                    raw = classifier(lm, world)
                    last_raw, missed = raw, 0
                elif missed is not None and missed < args.hold_frames:
                    # Short dropout (often motion blur): keep the last gesture, so the
                    # stroke pauses instead of breaking. The classifier keeps its
                    # hysteresis state; no landmarks -> no tip -> no stroke points.
                    hand = "held"
                    raw = last_raw
                    missed += 1
                else:
                    hand = "none"
                    raw = classifier(None)
                    missed = None
                state = debouncer.update(raw)
                tip = (float(lm[INDEX_TIP, 0]), float(lm[INDEX_TIP, 1])) if lm is not None else None

                # Pen logic. Debouncing delays both transitions by k-1 frames:
                # - pen-down: backfill those frames so the start isn't cut off;
                # - pen-up: hold them in `tail` and drop them, because the hand is
                #   already changing pose (otherwise every stroke ends in a hook).
                if raw == Gesture.DRAW and state != Gesture.DRAW and tip:
                    pending.append((*tip, now_ms))
                elif raw != Gesture.DRAW:
                    pending.clear()

                if state == Gesture.DRAW:
                    if tip is not None:  # brief tracking dropouts: just skip the point
                        if not drawing.is_drawing:
                            drawing.pen_down((BRUSH_COLORS[s["brush"]], s["thickness"]))
                            pen_filter.reset()
                            tail.clear()
                            for p in pending:
                                add_point(*p)
                            pending.clear()
                        if raw == Gesture.DRAW:
                            for p in tail:  # it was only a glitch: keep those points
                                add_point(*p)
                            tail.clear()
                            add_point(*tip, now_ms)
                        else:
                            tail.append((*tip, now_ms))
                elif drawing.is_drawing:
                    tail.clear()
                    drawing.pen_up()

                if tip is None and hand == "held":
                    cursor = last_cursor  # freeze the dot during a bridged dropout
                elif tip is None:
                    cursor = None
                    cursor_filter.reset()
                else:
                    cursor = cursor_filter(*tip, now_ms)
                    if drawing.is_drawing and drawing.display_strokes()[-1][0]:
                        xs, ys, _ = drawing.display_strokes()[-1]
                        cursor = (xs[-1], ys[-1])  # keep the dot on the end of the line

                # Clear: palm must be held, so a passing open hand doesn't wipe the drawing.
                if state == Gesture.PALM:
                    palm_since = palm_since or now_ms
                    if not cleared_this_hold and now_ms - palm_since > s["clear_hold_ms"]:
                        drawing.clear()
                        cleared_this_hold = True
                else:
                    palm_since, cleared_this_hold = None, False

                last_cursor = cursor

                if gt is not None:
                    gesture_rows.append([f"{now_ms:.1f}", gt.value, raw.value, state.value, hand])
                    lm_log["t_ms"].append(now_ms)
                    lm_log["gt"].append(gt.value)
                    lm_log["image"].append(lm if lm is not None else nan21)
                    lm_log["world"].append(world if (lm is not None and world is not None) else nan21)
                    lm_log["detected"].append(lm is not None)
                    lm_log["score"].append(tracker.last_scores[0] if (lm is not None and tracker.last_scores)
                                           else np.nan)
                    lm_log["raw"].append(raw.value)
                    lm_log["hand"].append(hand)

            # Live guesses: outside the "logic" timer so preprocess / cnn are their own stages, and
            # only when the drawing changed since the last classification (Drawing.version).
            if cnn is not None:
                if drawing.version != cls_version:
                    cls_version = drawing.version
                    n_pts = drawing.n_points()
                    guesses = cnn.classify(drawing.all_strokes()) if n_pts else []
                    n_classified += 1 if n_pts else 0
                    if game.state == PLAYING:
                        game.update(now_ms, guesses, n_pts)
                game.tick(now_ms)
                flush_rounds(w, h)
            if voice is not None:
                handle_voice(now_ms)
                flush_rounds(w, h)  # a correct spoken guess just ended the round
            if message is not None and now_ms > message_until:
                message = None

            with timer.time("render"):
                render_strokes(frame, drawing.display_strokes())
                if cursor:
                    cv2.circle(frame, (int(cursor[0]), int(cursor[1])), 8, STATE_COLORS[state], -1)
                palm_frac = None
                if palm_since and not cleared_this_hold:
                    palm_frac = min(1.0, (now_ms - palm_since) / s["clear_hold_ms"])
                canvas = dash.render(frame, dict(
                    state=state, raw=raw, ext=classifier.last_ext, palm_frac=palm_frac, gt=gt,
                    saved=saved, strokes=len(drawing.display_strokes()), fps=fps_loop,
                    cam_fps=cam_fps, latency={st: timer.recent(st) for st in timer.samples},
                    guesses=guesses, round=game.info(now_ms) if game else None, message=message,
                    voice=voice_ui,
                ))
                cv2.imshow(WINDOW, canvas)
                key = cv2.waitKey(1) & 0xFF

            t_end = time.perf_counter()
            timer.add("frame_total", (t_end - t_frame) * 1000.0)
            # busy = time from "frame in hand" (just after cam.read() returns) to the end of the
            # iteration, i.e. frame_total minus the camera wait, measured directly with two
            # timestamps (exact; includes untimed bookkeeping and cv2.waitKey).
            timer.add("busy", (t_end - t_got) * 1000.0)
            # With threaded capture, 1/frame_ms is not the FPS (capture overlaps
            # processing), so count frames over wall-clock time instead.
            t_ends.append(t_end)
            if len(t_ends) > 1:
                fps_loop = (len(t_ends) - 1) / (t_ends[-1] - t_ends[0])
            if t_end - t_cam_fps > 0.5:  # median over up to 10k intervals: not every frame
                cam_fps, t_cam_fps = cam.stats()["camera_fps"], t_end
            n_frames += 1
            if n_frames == WARMUP_FRAMES:
                cam.reset_stats()
                t_warm, n_warm = time.perf_counter(), n_frames

            actions = dash.pop_actions()
            if not dash.handle_key(key) and key in KEY_ACTIONS:
                actions.append(KEY_ACTIONS[key])
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:  # closed with the X button
                actions.append("quit")
            if "quit" in actions:
                break
            for action in actions:
                if action == "clear":
                    drawing.clear()
                elif action == "undo":
                    drawing.undo()
                elif action == "thinner":
                    dash.nudge("thickness", -1)
                elif action == "thicker":
                    dash.nudge("thickness", +1)
                elif action == "colour":
                    s["brush"] = (s["brush"] + 1) % len(BRUSH_COLORS)
                elif action == "save":
                    save(w, h, now_ms)
                elif action.startswith("round:") and game is None:
                    show_message("rounds need the classifier (started with --no-classifier)", now_ms)
                elif action == "round:new":
                    game.start(now_ms, rng)  # a round still playing ends as "skipped" (not saved)
                    flush_rounds(w, h)
                    round_utts, last_round = [], None
                    if voice_ui is not None:
                        voice_ui.update(last_text=None, last_match=None, last_correct=False)
                    # Cleared at the START of a round, not at the end, so the result banner still
                    # shows the finished drawing.
                    drawing.clear()
                    pending.clear()
                    tail.clear()
                    print(f"New round: draw '{game.target}'")
                elif action == "round:friend":
                    game.friend_guessed(now_ms)
                elif action == "round:skip":
                    game.skip(now_ms)
                elif action == "gt:off":
                    gt = None
                elif action.startswith("gt:"):
                    gt = Gesture(action[3:])
            if game is not None:
                flush_rounds(w, h)  # save before the next frame can change the drawing

    t_stop = time.perf_counter()
    if voice is not None:
        voice.stop()
    cstats = cam.stats()
    cam.release()
    cv2.destroyAllWindows()

    args.results.mkdir(parents=True, exist_ok=True)
    # Tag with the settings at quit time (they can be changed live) plus the capture
    # config, so before/after runs don't overwrite each other.
    tag = (f"debounce{args.debounce}" + ("_hyst" if classifier.hysteresis else "")
           + f"_{fourcc or 'default'}" + (f"_fps{fps_req:g}" if fps_req else "")
           + f"_{args.capture}"
           + (f"_det{args.min_det:g}" if args.min_det != 0.5 else "")
           + (f"_pres{args.min_presence:g}" if args.min_presence != 0.5 else "")
           + (f"_track{args.min_track:g}" if args.min_track != 0.5 else "")
           + (f"_{args.finger_method}" if args.finger_method != "distance" else "")
           + (f"_hold{args.hold_frames}" if args.hold_frames > 0 else "")
           + (("_cls" + (f"_threads{args.threads}" if args.threads else "")
               + f"_{args.model.stem}_{args.backend}" + ("_refprep" if args.reference_preprocess else ""))
              if cnn else "_nocls")
           + (f"_voice_{args.whisper_size}" + (f"_stt{args.stt_threads}" if args.stt_threads != 2 else "")
              if voice is not None else "")).lower() + f"_{run_stamp}"
    # Never overwrite: if any file of this run's tag exists, suffix _2, _3, ... (same tag everywhere).
    _pats = ["day1_latency_{}.csv", "day1_capture_{}.json", "day3_rounds_{}.csv", "day5_rounds_{}.csv",
             "day1_gestures_{}.csv", "day1_landmarks_{}.npz"]
    base_tag, n_dup = tag, 1
    while any((args.results / p.format(tag)).exists() for p in _pats):
        n_dup += 1
        tag = f"{base_tag}_{n_dup}"
    timer.save_csv(args.results / f"day1_latency_{tag}.csv")
    print("\n" + timer.to_markdown())
    _sm = timer.summary()
    _part = lambda st: (f"{st} {_sm[st]['median']:.1f}/{_sm[st]['p95']:.1f}" if st in _sm else f"{st} n/a")
    _fps = f"{(n_frames - n_warm) / (t_stop - t_warm):.1f}" if t_warm and t_stop > t_warm else "n/a"
    print("Summary (median/p95 ms): " + " | ".join(_part(st) for st in
          ("hand_tracking", "preprocess", "cnn", "busy")) + f" | loop FPS {_fps}")
    if cnn is not None:
        print(f"\nClassifications: {n_classified} over {n_frames} frames (only when the drawing changed)")
    if game is not None and game.rounds:
        rpath = args.results / f"day3_rounds_{tag}.csv"
        with open(rpath, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(ROUND_CSV_COLS)
            for r in game.rounds:
                wr.writerow(["" if r[c] is None else (f"{r[c]:.4f}" if isinstance(r[c], float) else r[c])
                             for c in ROUND_CSV_COLS])
        outc = [r["outcome"] for r in game.rounds]
        locks = [r["t_lock_ms"] for r in game.rounds if r["t_lock_ms"] is not None]
        med_lock = f"{np.median(locks) / 1000:.1f} s" if locks else "n/a"
        print(f"Rounds: {len(outc)} | AI wins {outc.count('ai')} | friend wins {outc.count('friend')} "
              f"| time up {outc.count('time_up')} | skipped {outc.count('skipped')} "
              f"| median t_lock {med_lock}")
        print(f"Round log: {rpath}  ({rounds_saved} round drawings saved to {args.rounds_out})")
        if voice is not None:
            vpath = args.results / f"day5_rounds_{tag}.csv"
            write_voice_rounds(vpath, game.rounds)
            fv = sum(1 for r in game.rounds if r.get("friend_via") == "voice")
            print(f"Voice round log: {vpath}  (friend wins by voice: {fv}; mic overflows "
                  f"{voice.n_overflows}, dropped utterances {voice.n_dropped_utts})")

    # Capture summary (steady state: counters were reset after the warm-up frames).
    loop_fps = (n_frames - n_warm) / (t_stop - t_warm) if t_warm and t_stop > t_warm else None
    consumed_plus_dropped = cstats["consumed"] + cstats["dropped"]
    summary = dict(
        tag=tag, capture=args.capture,
        requested=dict(fourcc=fourcc, fps=fps_req, manual_exposure=args.manual_exposure),
        reported=reported, warmup_frames=WARMUP_FRAMES,
        loop_fps=loop_fps, camera_fps=cstats["camera_fps"],
        delivered=cstats["delivered"], consumed=cstats["consumed"], dropped=cstats["dropped"],
        dropped_pct=100.0 * cstats["dropped"] / consumed_plus_dropped if consumed_plus_dropped else 0.0,
        duplicates=cstats["duplicates"],
    )
    fmt = lambda v: "n/a" if v is None else f"{v:.1f}"
    print(f"\nCapture: {args.capture} | fourcc {fourcc or 'default'} -> {reported['fourcc']} "
          f"| fps {fps_req or 'default'} -> {reported['fps']:g}"
          f"\n  loop fps {fmt(loop_fps)} | camera delivery fps {fmt(cstats['camera_fps'])}"
          f"\n  delivered {summary['delivered']} | consumed {summary['consumed']} "
          f"| dropped {summary['dropped']} ({summary['dropped_pct']:.1f}%) "
          f"| duplicates {summary['duplicates']}")
    cap_path = args.results / f"day1_capture_{tag}.json"
    cap_path.write_text(json.dumps(summary, indent=2))
    print(f"Capture summary: {cap_path}")
    if gesture_rows:
        path = args.results / f"day1_gestures_{tag}.csv"
        with open(path, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["t_ms", "gt", "raw", "debounced", "hand"])
            wr.writerows(gesture_rows)
        print(f"\nGesture log: {path}  ->  python analyze_day1.py {path}")
    if lm_log["t_ms"]:
        lm_path = args.results / f"day1_landmarks_{tag}.npz"
        np.savez_compressed(
            lm_path,
            t_ms=np.asarray(lm_log["t_ms"], dtype=np.float64),
            gt=np.asarray(lm_log["gt"], dtype="U8"),
            image=np.stack(lm_log["image"]).astype(np.float32),   # (N, 21, 3) pixel x, y + relative z
            world=np.stack(lm_log["world"]).astype(np.float32),   # (N, 21, 3) metres
            detected=np.asarray(lm_log["detected"], dtype=bool),
            score=np.asarray(lm_log["score"], dtype=np.float32),  # handedness score (NaN = no hand)
            raw_live=np.asarray(lm_log["raw"], dtype="U8"),       # live raw gesture (incl. held frames)
            hand_live=np.asarray(lm_log["hand"], dtype="U8"),     # detected / held / none
            frame_size=np.asarray([w, h], dtype=np.int32),
            meta=np.asarray(json.dumps(dict(
                tag=tag, finger_method=classifier.method, hysteresis=classifier.hysteresis,
                on=classifier.on, off=classifier.off, angle_on=classifier.angle_on,
                angle_off=classifier.angle_off, debounce=debouncer.k, hold_frames=args.hold_frames,
                min_det=args.min_det, min_presence=args.min_presence, min_track=args.min_track))),
        )
        print(f"Landmarks:   {lm_path}  ->  python eval_gestures_offline.py {lm_path}")


if __name__ == "__main__":
    main()
