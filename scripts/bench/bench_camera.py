"""Camera-only benchmark: how fast does cap.read() deliver frames per camera config?

No MediaPipe, no window: this isolates the camera from processing. Each config is
opened fresh, warmed up for 1 s (auto exposure settles), then read in a tight loop.

Configs:  default = driver defaults (Day 1)   mjpg = MJPG, fps not set   mjpg30 = MJPG + 30 fps

Examples:
  python scripts/bench/bench_camera.py
  python scripts/bench/bench_camera.py --configs mjpg30 --manual-exposure -6 --tag manualexp
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # repo root: scripts/<stage>/<name>.py
sys.path.insert(0, str(ROOT))

from airdraw.paths import RESULTS_CAMERA  # noqa: E402
from airdraw.tracking.camera import format_reported, open_camera  # noqa: E402

CONFIGS = {
    "default": dict(fourcc=None, fps=None),
    "mjpg": dict(fourcc="MJPG", fps=None),
    "mjpg30": dict(fourcc="MJPG", fps=30),
}
WARMUP_S = 1.0


def bench(args, name: str):
    cap, rep = open_camera(args.camera, args.width, args.height,
                           manual_exposure=args.manual_exposure,
                           auto_exposure=args.auto_exposure, **CONFIGS[name])
    print(f"[{name}] {format_reported(rep)}")
    try:
        t_end = time.perf_counter() + WARMUP_S
        while time.perf_counter() < t_end:
            cap.read()
        times = []
        bright = []
        t0 = time.perf_counter()
        t_end = t0 + args.seconds
        while True:
            t = time.perf_counter()
            if t >= t_end:
                break
            ok, frame = cap.read()
            if not ok:
                print(f"[{name}] read failed")
                break
            times.append((time.perf_counter() - t) * 1000.0)
            # Brightness on every 5th frame, after the timing is recorded.
            if len(times) % 5 == 0:
                g = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                bright.append(float(g.mean()))
        elapsed = time.perf_counter() - t0
    finally:
        cap.release()
    return rep, times, elapsed, (float(np.mean(bright)) if bright else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--seconds", type=float, default=8)
    ap.add_argument("--configs", default="default,mjpg,mjpg30", help=f"comma list of {list(CONFIGS)}")
    ap.add_argument("--manual-exposure", type=float, default=None, help="applied to every config")
    ap.add_argument("--auto-exposure", action="store_true",
                    help="explicitly restore auto exposure (DSHOW settings persist across sessions)")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--results", type=Path, default=RESULTS_CAMERA, help="output folder (default results/camera)")
    args = ap.parse_args()

    names = [c.strip() for c in args.configs.split(",") if c.strip()]
    bad = [c for c in names if c not in CONFIGS]
    if bad:
        raise SystemExit(f"Unknown config(s) {bad}; choose from {list(CONFIGS)}")

    rows = ["| Config | Reported FOURCC | Reported FPS | Measured fps | Read median (ms) "
            "| Read p95 (ms) | Auto exp. | Exposure | Mean brightness |",
            "|---|---|---|---|---|---|---|---|---|"]
    per_read = []
    for name in names:
        rep, times, elapsed, brightness = bench(args, name)
        per_read += [(name, i, f"{ms:.3f}") for i, ms in enumerate(times)]
        v = np.array(times) if times else np.array([np.nan])
        rows.append(f"| {name} | {rep['fourcc']} | {rep['fps']:g} | {len(times) / elapsed:.1f} "
                    f"| {np.median(v):.1f} | {np.percentile(v, 95):.1f} "
                    f"| {rep['auto_exposure']:g} | {rep['exposure']:g} | {brightness:.1f} |")

    table = "\n".join(rows)
    if args.manual_exposure is not None:
        table += f"\n\nManual exposure: {args.manual_exposure:g}"
    print("\n" + table)

    args.results.mkdir(parents=True, exist_ok=True)
    csv_path = args.results / f"bench_{args.tag}.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "i", "ms"])
        w.writerows(per_read)
    md_path = args.results / f"bench_{args.tag}.md"
    md_path.write_text(table + "\n")
    print(f"\nWrote {csv_path} and {md_path}")


if __name__ == "__main__":
    main()
