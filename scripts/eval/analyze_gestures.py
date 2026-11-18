"""Gesture reliability from a labelled log: per-gesture accuracy and flicker.

Usage: python scripts/eval/analyze_gestures.py results/gestures/log_debounce3.csv [more.csv ...]

Accuracy skips the first GRACE_MS of each labelled segment (the time your hand
is still moving into the pose), so raw and debounced are compared fairly.
Flicker = state changes per minute *within* a segment, ideally 0. Every flicker
while drawing means a broken stroke.

Extra columns (the first six are unchanged, so old numbers stay comparable):
  Hand found %    = share of frames with raw != none (only for gt != none). Low means
                    MediaPipe lost the hand (e.g. motion blur), not a finger-test error.
  Acc. when found = raw accuracy over the frames where a hand was found: the finger
                    test on its own.
A confusion table (gt rows x raw predictions, counts after the grace period) follows.
"""
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # repo root: scripts/<stage>/<name>.py
sys.path.insert(0, str(ROOT))

from airdraw.paths import RESULTS_GESTURES  # noqa: E402

GRACE_MS = 500
PRED_ORDER = ["draw", "hover", "palm", "other", "none"]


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
    try:
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            fields = reader.fieldnames or []
    except (OSError, UnicodeDecodeError) as e:
        print(f"\n### {path}\n\nCould not read this file as CSV ({e.__class__.__name__}). "
              "Pass a gesture log: results/gestures/log_*.csv")
        return
    if not {"t_ms", "gt", "raw", "debounced"} <= set(fields):
        print(f"\n### {path}\n\nThis is not a gesture log (no 't_ms,gt,raw,debounced' columns); "
              "pass results/gestures/log_*.csv")
        return

    stats = defaultdict(lambda: {"n": 0, "raw_ok": 0, "deb_ok": 0, "raw_sw": 0, "deb_sw": 0, "ms": 0.0,
                                 "found": 0, "found_ok": 0})
    confusion = defaultdict(Counter)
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
            confusion[g][r["raw"]] += 1
            if r["raw"] != "none":
                s["found"] += 1
                s["found_ok"] += r["raw"] == g

    print(f"\n### {path}\n")
    print("| Gesture | Frames | Raw acc. | Debounced acc. | Raw flicker/min | Debounced flicker/min "
          "| Hand found % | Acc. when found |")
    print("|---|---|---|---|---|---|---|---|")
    for g, s in sorted(stats.items()):
        n, mins = max(s["n"], 1), max(s["ms"] / 60000, 1e-9)
        if g == "none":
            found, acc_found = "-", "-"
        else:
            found = f"{s['found']/n:.1%}"
            acc_found = f"{s['found_ok']/s['found']:.1%}" if s["found"] else "n/a"
        print(f"| {g} | {s['n']} | {s['raw_ok']/n:.1%} | {s['deb_ok']/n:.1%} | "
              f"{s['raw_sw']/mins:.1f} | {s['deb_sw']/mins:.1f} | {found} | {acc_found} |")

    preds = [p for p in PRED_ORDER if any(confusion[g][p] for g in confusion)]
    preds += sorted({p for g in confusion for p in confusion[g]} - set(preds))
    print(f"\nConfusion (raw, after {GRACE_MS} ms grace; rows = ground truth):\n")
    print("| gt \\ raw | " + " | ".join(preds) + " |")
    print("|---|" + "---|" * len(preds))
    for g in sorted(confusion):
        print(f"| {g} | " + " | ".join(str(confusion[g][p]) for p in preds) + " |")


if __name__ == "__main__":
    for p in sys.argv[1:] or [str(RESULTS_GESTURES / "log_debounce3.csv")]:
        analyze(p)
