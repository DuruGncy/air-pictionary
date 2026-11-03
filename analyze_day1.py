"""Gesture reliability from a labelled log: per-gesture accuracy and flicker.

Usage: python analyze_day1.py results/day1_gestures_debounce3.csv [more.csv ...]

Accuracy skips the first GRACE_MS of each labelled segment (the time your hand
is still moving into the pose), so raw and debounced are compared fairly.
Flicker = state changes per minute *within* a segment, ideally 0. Every flicker
while drawing means a broken stroke.
"""
import csv
import sys
from collections import defaultdict

GRACE_MS = 500


def segments(rows):
    seg, last = [], None
    for r in rows:
        if r["gt"] != last and seg:
            yield seg
            seg = []
        seg.append(r)
        last = r["gt"]
    if seg:
        yield seg


def analyze(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    stats = defaultdict(lambda: {"n": 0, "raw_ok": 0, "deb_ok": 0, "raw_sw": 0, "deb_sw": 0, "ms": 0.0})
    for seg in segments(rows):
        g = seg[0]["gt"]
        t0 = float(seg[0]["t_ms"])
        s = stats[g]
        s["ms"] += float(seg[-1]["t_ms"]) - t0
        for prev, cur in zip(seg, seg[1:]):
            s["raw_sw"] += prev["raw"] != cur["raw"]
            s["deb_sw"] += prev["debounced"] != cur["debounced"]
        for r in seg:
            if float(r["t_ms"]) - t0 < GRACE_MS:
                continue
            s["n"] += 1
            s["raw_ok"] += r["raw"] == g
            s["deb_ok"] += r["debounced"] == g

    print(f"\n### {path}\n")
    print("| Gesture | Frames | Raw acc. | Debounced acc. | Raw flicker/min | Debounced flicker/min |")
    print("|---|---|---|---|---|---|")
    for g, s in sorted(stats.items()):
        n, mins = max(s["n"], 1), max(s["ms"] / 60000, 1e-9)
        print(f"| {g} | {s['n']} | {s['raw_ok']/n:.1%} | {s['deb_ok']/n:.1%} | "
              f"{s['raw_sw']/mins:.1f} | {s['deb_sw']/mins:.1f} |")


if __name__ == "__main__":
    for p in sys.argv[1:] or ["results/day1_gestures_debounce3.csv"]:
        analyze(p)
