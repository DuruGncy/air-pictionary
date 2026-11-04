"""Day 1: draw in the air with your index finger.

Gestures:  index only = draw | index+middle = move without drawing | open palm (hold) = clear
Keys:      s = save drawing (needs a label)   u = undo stroke   c = clear   q/Esc = quit
           [ / ] = thinner / thicker brush    b = next colour   (display only, saved data is raw)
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
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from airdraw.camera import SyncCamera, ThreadedCamera, format_reported, open_camera
from airdraw.drawing import Drawing, append_ndjson, render_strokes
from airdraw.filters import PointFilter
from airdraw.gestures import INDEX_TIP, METHODS, Debouncer, Gesture, GestureClassifier
from airdraw.hand_tracker import HandTracker
from airdraw.metrics import StageTimer
from airdraw.ui import STATE_COLORS, Dashboard

WINDOW = "Air Pictionary - Day 1"
CLEAR_HOLD_MS = 1000
BRUSH_COLORS = [(0, 0, 255), (255, 80, 0), (0, 170, 0), (20, 20, 20), (0, 140, 255)]  # BGR
# Keys map to the same action names the dashboard buttons send.
KEY_ACTIONS = {
    ord("q"): "quit", 27: "quit", ord("c"): "clear", ord("u"): "undo", ord("s"): "save",
    ord("["): "thinner", ord("]"): "thicker", ord("b"): "colour", ord("0"): "gt:off",
    ord("1"): "gt:draw", ord("2"): "gt:hover", ord("3"): "gt:palm", ord("4"): "gt:none",
}


WARMUP_FRAMES = 30  # same as StageTimer.summary(skip_first): model init, auto exposure
FPS_WINDOW = 30     # loop FPS shown live = frames over the last N iterations' wall-clock time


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
    args = ap.parse_args()
    fourcc = None if args.fourcc.lower() == "none" else args.fourcc
    fps_req = args.fps or None

    cap, reported = open_camera(args.camera, args.width, args.height, fourcc=fourcc, fps=fps_req,
                                manual_exposure=args.manual_exposure)
    print(f"requested: fourcc={fourcc or 'default'} fps={fps_req or 'default'} capture={args.capture}")
    print(format_reported(reported))
    timer = StageTimer()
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
    ), BRUSH_COLORS, label=args.label)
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
    t_ends = deque(maxlen=FPS_WINDOW + 1)  # wall-clock end of recent iterations
    cam_fps, t_cam_fps = None, 0.0
    n_frames, n_warm, t_warm = 0, 0, None
    # t_start before the reader exists, so every frame's arrival time is >= t_start.
    t_start = time.perf_counter()
    cam = ThreadedCamera(cap) if args.capture == "threaded" else SyncCamera(cap)

    def add_point(x, y, t):
        drawing.add_point(x, y, t, display=pen_filter(x, y, t))

    def save(w, h):
        nonlocal saved
        if not dash.label:
            print("Type a label in the dashboard (or start with --label <category>) to save drawings.")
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

    with HandTracker(num_hands=1, min_det=args.min_det, min_presence=args.min_presence,
                     min_track=args.min_track) as tracker:
        while True:
            t_frame = time.perf_counter()

            # sync: the read itself; threaded: waiting for a frame we haven't processed yet.
            ok, frame, cinfo = cam.read()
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
                ))
                cv2.imshow(WINDOW, canvas)
                key = cv2.waitKey(1) & 0xFF

            t_end = time.perf_counter()
            timer.add("frame_total", (t_end - t_frame) * 1000.0)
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
                    save(w, h)
                elif action == "gt:off":
                    gt = None
                elif action.startswith("gt:"):
                    gt = Gesture(action[3:])

    t_stop = time.perf_counter()
    cstats = cam.stats()
    cam.release()
    cv2.destroyAllWindows()

    args.results.mkdir(parents=True, exist_ok=True)
    # Tag with the settings at quit time (they can be changed live) plus the capture
    # config, so before/after runs don't overwrite each other.
    tag = (f"debounce{debouncer.k}" + ("_hyst" if classifier.hysteresis else "")
           + f"_{fourcc or 'default'}" + (f"_fps{fps_req:g}" if fps_req else "")
           + f"_{args.capture}"
           + (f"_det{args.min_det:g}" if args.min_det != 0.5 else "")
           + (f"_pres{args.min_presence:g}" if args.min_presence != 0.5 else "")
           + (f"_track{args.min_track:g}" if args.min_track != 0.5 else "")
           + (f"_{args.finger_method}" if args.finger_method != "distance" else "")
           + (f"_hold{args.hold_frames}" if args.hold_frames > 0 else "")).lower()
    timer.save_csv(args.results / f"day1_latency_{tag}.csv")
    print("\n" + timer.to_markdown())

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
