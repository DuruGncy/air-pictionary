"""Remote tracking bench: hand tracking on a screen region (the remote player's video in a call).

Pipeline (same as play.py, minus drawing/classifier): ScreenRegionSource -> mirror ->
HandTracker -> GestureClassifier (distance, hysteresis) -> Debouncer(k=3).
Logs capture fps, content fps (how often the call video actually changes), tracker fps,
hand-detection rate, gesture distribution (debounced), DRAW flicker per minute (DRAW on/off
transitions of the debounced state, and of the raw state for reference), and per-stage
latency (capture wait, grab, frame age, hand_tracking, gesture, frame_total) with StageTimer
(median + p95, 30-frame warm-up skip).

Gate for the real call: detection >= ~90 % with the hand in frame, capture >= 15 fps.

Examples:
  python scripts/bench/bench_remote_tracking.py --select            # pick the call video, save, run 60 s
  python scripts/bench/bench_remote_tracking.py --seconds 30        # reuse results/remote/region.json
  python scripts/bench/bench_remote_tracking.py --region 0,0,640,480 --seconds 10 --no-preview --tag synthetic
Keys in the preview: q / Esc = stop early.
"""
import argparse
import csv
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]  # repo root: scripts/<stage>/<name>.py
sys.path.insert(0, str(ROOT))

from airdraw.metrics import StageTimer  # noqa: E402
from airdraw.paths import RESULTS_REMOTE  # noqa: E402
from airdraw.tracking.gestures import Debouncer, Gesture, GestureClassifier  # noqa: E402
from airdraw.tracking.screen_source import (DEFAULT_REGION_PATH, ScreenRegionSource, load_region,  # noqa: E402
                                            save_region, select_region)

# MediaPipe hand skeleton (pairs of landmark indices), for the preview only.
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
GESTURE_COLORS = {Gesture.DRAW: (0, 200, 0), Gesture.HOVER: (255, 160, 0), Gesture.PALM: (0, 0, 255),
                  Gesture.OTHER: (160, 160, 160), Gesture.NONE: (80, 80, 80)}
WARMUP = 30


def parse_region(s: str):
    parts = [int(v) for v in s.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("region must be left,top,width,height")
    return tuple(parts)


def draw_preview(frame, lm, state, raw, fps_txt):
    vis = frame.copy()
    if lm is not None:
        pts = [(int(x), int(y)) for x, y, _ in lm]
        for a, b in HAND_EDGES:
            cv2.line(vis, pts[a], pts[b], (255, 255, 255), 2)
        for p in pts:
            cv2.circle(vis, p, 3, (0, 0, 255), -1)
        cv2.circle(vis, pts[8], 8, GESTURE_COLORS[state], -1)
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(vis, f"{state.value.upper()} (raw {raw.value})  {fps_txt}", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, GESTURE_COLORS[state], 2)
    return vis


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--select", action="store_true", help="pick the region interactively and save it")
    ap.add_argument("--monitor", type=int, default=1, help="--select: mss monitor (1 = primary, 0 = all)")
    ap.add_argument("--region", type=parse_region, default=None,
                    help="left,top,width,height in physical screen pixels (overrides the saved region)")
    ap.add_argument("--region-file", type=Path, default=DEFAULT_REGION_PATH)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--fps", type=float, default=30, help="capture cap; 0 = uncapped")
    ap.add_argument("--skip-repeats", action="store_true",
                    help="drop grabs whose pixels did not change (call video slower than --fps)")
    ap.add_argument("--mirror", action=argparse.BooleanOptionalAction, default=True,
                    help="flip horizontally like play.py does for the webcam (default on: the call shows "
                         "the remote camera unmirrored, so flipping makes her drawing read as she sees it)")
    ap.add_argument("--threads", type=int, default=None,
                    help="cap OpenCV threads (cv2.setNumThreads); MediaPipe's own pool is not affected")
    ap.add_argument("--min-det", type=float, default=0.5)
    ap.add_argument("--min-presence", type=float, default=0.5)
    ap.add_argument("--min-track", type=float, default=0.5)
    ap.add_argument("--debounce", type=int, default=3)
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--tag", default="", help="extra name part for the result files")
    ap.add_argument("--results", type=Path, default=RESULTS_REMOTE)
    args = ap.parse_args()

    if args.threads is not None:
        cv2.setNumThreads(args.threads)

    if args.select:
        region = select_region(args.monitor)
        if region is None:
            raise SystemExit("Selection cancelled.")
        print(f"Saved region {region} to {save_region(args.region_file, region)}")
    elif args.region is not None:
        region = args.region
    else:
        region = load_region(args.region_file)
    print(f"region (physical px): left={region[0]} top={region[1]} {region[2]}x{region[3]}")

    from airdraw.tracking.hand_tracker import HandTracker  # mediapipe import is slow; after selection

    timer = StageTimer()
    classifier = GestureClassifier(hysteresis=True, method="distance")  # play.py defaults
    debouncer = Debouncer(args.debounce)
    rows = []
    n_frames = n_hand = 0
    state_counts, raw_counts = Counter(), Counter()
    flips_state = flips_raw = 0
    prev_state_draw = prev_raw_draw = None
    win = "remote tracking (q = stop)"

    src = ScreenRegionSource(region, fps=args.fps, skip_repeats=args.skip_repeats)
    try:
        with HandTracker(num_hands=1, min_det=args.min_det, min_presence=args.min_presence,
                         min_track=args.min_track) as tracker:
            t_start = time.perf_counter()
            t_measure = None
            t_end = t_start + args.seconds
            while time.perf_counter() < t_end:
                t_frame = time.perf_counter()
                ok, frame, info = src.read()
                if not ok:
                    print(f"capture read failed: {src.error or 'timeout'}")
                    break
                timer.add("capture", info["wait_ms"])
                timer.add("grab", info["grab_ms"])
                timer.add("frame_age", info["age_ms"])
                if args.mirror:
                    frame = cv2.flip(frame, 1)
                now_ms = (info["t_arrival"] - t_start) * 1000.0  # as in play.py
                with timer.time("hand_tracking"):
                    hands = tracker.process(frame, now_ms)
                with timer.time("gesture"):
                    lm = hands[0] if hands else None
                    world = tracker.last_world[0] if tracker.last_world else None
                    raw = classifier(lm, world) if lm is not None else classifier(None)
                    state = debouncer.update(raw)
                n_frames += 1
                if n_frames == WARMUP:
                    src.reset_stats()
                    t_measure = time.perf_counter()
                if n_frames > WARMUP:  # stats after the same warm-up StageTimer skips
                    n_hand += lm is not None
                    state_counts[state.value] += 1
                    raw_counts[raw.value] += 1
                    sd, rd = state == Gesture.DRAW, raw == Gesture.DRAW
                    flips_state += prev_state_draw is not None and sd != prev_state_draw
                    flips_raw += prev_raw_draw is not None and rd != prev_raw_draw
                    prev_state_draw, prev_raw_draw = sd, rd
                rows.append([n_frames, info["seq"], f"{now_ms:.1f}", int(info["repeat"]), int(lm is not None),
                             raw.value, state.value, f"{info['wait_ms']:.3f}", f"{info['grab_ms']:.3f}",
                             f"{timer.samples['hand_tracking'][-1]:.3f}"])
                if not args.no_preview:
                    s = timer.recent("frame_total") or 0
                    vis = draw_preview(frame, lm, state, raw, f"{1000 / s:.0f} fps" if s else "")
                    cv2.imshow(win, vis)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        break
                timer.add("frame_total", (time.perf_counter() - t_frame) * 1000.0)
            elapsed = time.perf_counter() - (t_measure or t_start)
            cstats = src.stats()
    finally:
        src.release()
        cv2.destroyAllWindows()

    n = max(0, n_frames - WARMUP)
    minutes = elapsed / 60.0 if n else float("nan")
    fmt = lambda v: "-" if v is None else f"{v:.1f}"  # noqa: E731
    summ = timer.summary(WARMUP)
    lines = [
        f"# Remote tracking bench {datetime.now():%Y-%m-%d %H:%M:%S}",
        "",
        f"Region (physical px): left={region[0]} top={region[1]} size={region[2]}x{region[3]}, "
        f"mirror={args.mirror}, fps cap={args.fps:g}, skip_repeats={args.skip_repeats}, "
        f"threads={args.threads}, measured {elapsed:.1f} s after a {WARMUP}-frame warm-up.",
        "",
        "| Metric | Value |", "|---|---|",
        f"| Capture fps (published grabs) | {fmt(cstats['camera_fps'])} |",
        f"| Content fps (grabs whose pixels changed) | {fmt(cstats['content_fps'])} |",
        f"| Repeated grabs | {cstats['repeats']} / {cstats['grabs']} |",
        f"| Tracker loop fps (frames processed / s) | {n / elapsed if n and elapsed > 0 else 0:.1f} |",
        f"| Frames dropped by newest-frame policy | {cstats['dropped']} |",
        f"| Hand-detection rate | {100 * n_hand / n if n else 0:.1f} % ({n_hand}/{n}) |",
        f"| DRAW flicker / min (debounced) | {flips_state / minutes if n else 0:.1f} |",
        f"| DRAW flicker / min (raw) | {flips_raw / minutes if n else 0:.1f} |",
        "",
        "Gesture distribution (debounced state; raw in brackets):",
        "",
        "| Gesture | Debounced % | Raw % |", "|---|---|---|",
    ]
    for g in Gesture:
        lines.append(f"| {g.value} | {100 * state_counts[g.value] / n if n else 0:.1f} "
                     f"| {100 * raw_counts[g.value] / n if n else 0:.1f} |")
    lines += ["", "Per-stage latency (capture = waiting in read(); grab = mss grab + BGRA->BGR in the thread; "
              "frame_age = frame age when handed out):", "", timer.to_markdown()]
    md = "\n".join(lines)
    print("\n" + md)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"remote_{region[2]}x{region[3]}" + (f"_{args.tag}" if args.tag else "") + f"_{stamp}"
    args.results.mkdir(parents=True, exist_ok=True)
    with open(args.results / f"{name}_frames.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "seq", "t_ms", "repeat", "hand", "raw", "state", "capture_wait_ms", "grab_ms",
                    "hand_tracking_ms"])
        w.writerows(rows)
    timer.save_csv(args.results / f"{name}_latency.csv")
    (args.results / f"{name}.md").write_text(md + "\n")
    print(f"\nWrote {args.results / name}_frames.csv, _latency.csv and .md")


if __name__ == "__main__":
    main()
