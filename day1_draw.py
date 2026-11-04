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
"""
import argparse
import csv
import json
import time
from collections import deque
from pathlib import Path

import cv2

from airdraw.camera import SyncCamera, ThreadedCamera, format_reported, open_camera
from airdraw.drawing import Drawing, append_ndjson, render_strokes
from airdraw.filters import PointFilter
from airdraw.gestures import INDEX_TIP, Debouncer, Gesture, GestureClassifier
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
    args = ap.parse_args()
    fourcc = None if args.fourcc.lower() == "none" else args.fourcc
    fps_req = args.fps or None

    cap, reported = open_camera(args.camera, args.width, args.height, fourcc=fourcc, fps=fps_req,
                                manual_exposure=args.manual_exposure)
    print(f"requested: fourcc={fourcc or 'default'} fps={fps_req or 'default'} capture={args.capture}")
    print(format_reported(reported))
    timer = StageTimer()
    classifier = GestureClassifier(hysteresis=not args.no_hysteresis)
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
                                    hysteresis=classifier.hysteresis)
            append_ndjson(rec, args.out / f"{dash.label}.ndjson")
            saved += 1
            print(f"Saved {dash.label} #{saved} ({len(rec['drawing'])} strokes)")
            drawing.clear()

    with HandTracker(num_hands=1) as tracker:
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
                raw = classifier(lm)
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

                if tip is None:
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

                if gt is not None:
                    gesture_rows.append([f"{now_ms:.1f}", gt.value, raw.value, state.value])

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
           + f"_{args.capture}").lower()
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
            wr.writerow(["t_ms", "gt", "raw", "debounced"])
            wr.writerows(gesture_rows)
        print(f"\nGesture log: {path}  ->  python analyze_day1.py {path}")


if __name__ == "__main__":
    main()
