"""Day 1: draw in the air with your index finger.

Gestures:  index only = draw | index+middle = move without drawing | open palm (hold) = clear
Keys:      s = save drawing (needs --label)   u = undo stroke   c = clear   q/Esc = quit
Gesture eval (ground truth while you hold a pose):
           1 = draw  2 = hover  3 = palm  4 = no hand  0 = stop labelling

Examples:
  python day1_draw.py
  python day1_draw.py --label cat          # save air drawings to data/air/cat.ndjson
  python day1_draw.py --debounce 1         # no debouncing (for the comparison)
"""
import argparse
import csv
import time
from pathlib import Path

import cv2

from airdraw.drawing import Drawing, append_ndjson, render_strokes
from airdraw.gestures import INDEX_TIP, Debouncer, Gesture, classify
from airdraw.hand_tracker import HandTracker
from airdraw.metrics import StageTimer

CLEAR_HOLD_MS = 800
STATE_COLORS = {  # BGR
    Gesture.DRAW: (0, 0, 255),
    Gesture.HOVER: (0, 200, 0),
    Gesture.PALM: (255, 128, 0),
    Gesture.OTHER: (160, 160, 160),
    Gesture.NONE: (160, 160, 160),
}
GT_KEYS = {ord("1"): Gesture.DRAW, ord("2"): Gesture.HOVER, ord("3"): Gesture.PALM, ord("4"): Gesture.NONE}


def open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    # DirectShow opens much faster than the default MSMF backend on many Windows laptops.
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {index}. Try --camera 1.")
    return cap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--debounce", type=int, default=3, help="frames; 1 = off")
    ap.add_argument("--label", type=str, default=None, help="category name for saved drawings")
    ap.add_argument("--out", type=Path, default=Path("data/air"))
    ap.add_argument("--results", type=Path, default=Path("results"))
    args = ap.parse_args()

    cap = open_camera(args.camera, args.width, args.height)
    timer = StageTimer()
    debouncer = Debouncer(args.debounce)
    drawing = Drawing()
    pending = []  # points seen while pen-down was waiting for debounce
    palm_since, cleared_this_hold = None, False
    gt, gesture_rows = None, []
    saved, fps_ema = 0, 0.0
    t_start = time.perf_counter()

    with HandTracker(num_hands=1) as tracker:
        while True:
            t_frame = time.perf_counter()

            with timer.time("capture"):
                ok, frame = cap.read()
            if not ok:
                print("Camera read failed.")
                break
            frame = cv2.flip(frame, 1)  # mirror: moving right draws right
            h, w = frame.shape[:2]
            now_ms = (time.perf_counter() - t_start) * 1000.0

            with timer.time("hand_tracking"):
                hands = tracker.process(frame, now_ms)

            with timer.time("logic"):
                lm = hands[0] if hands else None
                raw = classify(lm)
                state = debouncer.update(raw)
                tip = (float(lm[INDEX_TIP, 0]), float(lm[INDEX_TIP, 1])) if lm is not None else None

                # Pen logic. Backfill the frames we "lost" to debouncing so
                # the start of each stroke isn't cut off.
                if raw == Gesture.DRAW and state != Gesture.DRAW and tip:
                    pending.append((*tip, now_ms))
                elif raw != Gesture.DRAW:
                    pending.clear()

                if state == Gesture.DRAW:
                    if tip is not None:  # brief tracking dropouts: just skip the point
                        if not drawing.is_drawing:
                            drawing.pen_down()
                            for p in pending:
                                drawing.add_point(*p)
                            pending.clear()
                        drawing.add_point(*tip, now_ms)
                elif drawing.is_drawing:
                    drawing.pen_up()

                # Clear: palm must be held, so a passing open hand doesn't wipe the drawing.
                if state == Gesture.PALM:
                    palm_since = palm_since or now_ms
                    if not cleared_this_hold and now_ms - palm_since > CLEAR_HOLD_MS:
                        drawing.clear()
                        cleared_this_hold = True
                else:
                    palm_since, cleared_this_hold = None, False

                if gt is not None:
                    gesture_rows.append([f"{now_ms:.1f}", gt.value, raw.value, state.value])

            with timer.time("render"):
                render_strokes(frame, drawing.all_strokes())
                if tip:
                    cv2.circle(frame, (int(tip[0]), int(tip[1])), 8, STATE_COLORS[state], -1)
                if palm_since and not cleared_this_hold:
                    frac = min(1.0, (now_ms - palm_since) / CLEAR_HOLD_MS)
                    cv2.rectangle(frame, (10, h - 20), (10 + int(200 * frac), h - 10), (255, 128, 0), -1)
                hud = f"{state.value:>5} (raw {raw.value})  FPS {fps_ema:4.1f}"
                if args.label:
                    hud += f"  label={args.label} saved={saved}"
                if gt is not None:
                    hud += f"  GT={gt.value}"
                cv2.putText(frame, hud, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(frame, hud, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.imshow("Air Pictionary - Day 1", frame)
                key = cv2.waitKey(1) & 0xFF

            frame_ms = (time.perf_counter() - t_frame) * 1000.0
            timer.add("frame_total", frame_ms)
            fps_ema = 0.9 * fps_ema + 0.1 * (1000.0 / max(frame_ms, 1e-3))

            if key in (ord("q"), 27):
                break
            elif key == ord("c"):
                drawing.clear()
            elif key == ord("u"):
                drawing.undo()
            elif key == ord("s"):
                if not args.label:
                    print("Start with --label <category> to save drawings.")
                elif drawing.is_empty():
                    print("Nothing to save.")
                else:
                    drawing.pen_up()
                    rec = drawing.to_record(args.label, (w, h), debounce=args.debounce)
                    append_ndjson(rec, args.out / f"{args.label}.ndjson")
                    saved += 1
                    print(f"Saved {args.label} #{saved} ({len(rec['drawing'])} strokes)")
                    drawing.clear()
            elif key in GT_KEYS:
                gt = GT_KEYS[key]
            elif key == ord("0"):
                gt = None

    cap.release()
    cv2.destroyAllWindows()

    args.results.mkdir(parents=True, exist_ok=True)
    tag = f"debounce{args.debounce}"
    timer.save_csv(args.results / f"day1_latency_{tag}.csv")
    print("\n" + timer.to_markdown())
    if gesture_rows:
        path = args.results / f"day1_gestures_{tag}.csv"
        with open(path, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["t_ms", "gt", "raw", "debounced"])
            wr.writerows(gesture_rows)
        print(f"\nGesture log: {path}  ->  python analyze_day1.py {path}")


if __name__ == "__main__":
    main()
