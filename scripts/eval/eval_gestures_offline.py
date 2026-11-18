"""Replay recorded hand landmarks through gesture variants, without the camera.

Record once (play.py with gesture labelling on writes results/gestures/landmarks_<tag>.npz),
then compare finger tests, dropout bridging and debouncing on exactly the same frames:

  python scripts/eval/eval_gestures_offline.py results/gestures/landmarks_<tag>.npz [more.npz ...]
  python scripts/eval/eval_gestures_offline.py results/gestures/landmarks_<tag>.npz --sweep

Variants (each is followed by the Debouncer, k = --debounce, default 3):
  distance  2D tip/PIP distance ratio from the wrist on pixel landmarks, hysteresis on/off
            ratios (--dist-on / --dist-off, Day 1 defaults 1.15 / 1.0).
  angle3d   PIP joint angle (MCP-PIP-TIP) from metric 3D world landmarks, hysteresis on/off
            degrees (--angle-on / --angle-off, defaults 160 / 140). Robust to foreshortening
            when a finger points toward the camera.
  hold-N    dropout bridging: when the hand is missing for <= N consecutive frames, reuse the
            last classification (N from --holds, default 0 2 4 6). Applied to both tests.
--sweep additionally prints accuracy per threshold pair for both tests (at --sweep-hold).

Accuracy uses the same 500 ms grace per labelled segment as analyze_gestures.py.
"Hand found %" = frames with a hand (detected or held) among gt != none frames;
"Acc. when found" = raw accuracy over those frames.

Limits: MediaPipe confidences (--min-det / --min-presence / --min-track) can NOT be
evaluated offline: detection happens at recording time, so a frame where the hand was
lost has no landmarks to replay. Compare those with separate live recordings instead.
Held frames are judged as if the hand were found, so hold-N only helps when the pose
didn't change during the dropout (it can also hold a wrong gesture for N frames).
"""
import argparse
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # repo root: scripts/<stage>/<name>.py
sys.path.insert(0, str(ROOT))

from airdraw.tracking.gestures import ANGLE_OFF, ANGLE_ON, Debouncer, Gesture, GestureClassifier  # noqa: E402

GRACE_MS = 500  # same as analyze_gestures.py
GESTURES = ["draw", "hover", "palm", "none"]
PRED_ORDER = ["draw", "hover", "palm", "other", "none"]


@dataclass
class Variant:
    method: str = "distance"
    on: float = 1.15     # distance ratio or angle degrees, depending on method
    off: float = 1.0
    hold: int = 0
    hysteresis: bool = True

    @property
    def name(self) -> str:
        unit = "" if self.method == "distance" else " deg"
        hyst = f"on {self.on:g} / off {self.off:g}{unit}" if self.hysteresis else "no hysteresis"
        return f"{self.method} ({hyst}), hold-{self.hold}"


def load(paths: list[Path]) -> list[dict]:
    recs = []
    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            rec = {k: z[k] for k in ("t_ms", "gt", "image", "world", "detected")}
        rec["path"] = str(p)
        recs.append(rec)
    return recs


def replay(rec: dict, v: Variant, k: int) -> tuple[list[str], list[str]]:
    """Raw and debounced gesture per frame for one recording."""
    if v.method == "distance":
        clf = GestureClassifier(hysteresis=v.hysteresis, on=v.on, off=v.off, method="distance")
    else:
        clf = GestureClassifier(hysteresis=v.hysteresis, method="angle3d", angle_on=v.on, angle_off=v.off)
    deb = Debouncer(k)
    raw_out, deb_out = [], []
    last_raw, missed = Gesture.NONE, None
    for img, world, det in zip(rec["image"], rec["world"], rec["detected"]):
        if det:
            w = None if np.isnan(world).any() else world
            raw = clf(img, w)
            last_raw, missed = raw, 0
        elif missed is not None and missed < v.hold:
            raw = last_raw  # bridged dropout: classifier state kept, like play.py
            missed += 1
        else:
            raw = clf(None)
            missed = None
        raw_out.append(raw.value)
        deb_out.append(deb.update(raw).value)
    return raw_out, deb_out


def evaluate(recs: list[dict], v: Variant, k: int) -> dict:
    stats = defaultdict(lambda: Counter())
    confusion = defaultdict(Counter)
    for rec in recs:
        raw, deb = replay(rec, v, k)
        gt, t = rec["gt"], rec["t_ms"]
        seg_start = 0
        for i in range(len(gt)):
            if i > 0 and gt[i] != gt[i - 1]:
                seg_start = i
            g = str(gt[i])
            s = stats[g]
            if i > seg_start and gt[i] == gt[i - 1]:
                s["raw_sw"] += raw[i] != raw[i - 1]
                s["deb_sw"] += deb[i] != deb[i - 1]
                s["ms"] += t[i] - t[i - 1]
            if t[i] - t[seg_start] < GRACE_MS:
                continue
            s["n"] += 1
            s["raw_ok"] += raw[i] == g
            s["deb_ok"] += deb[i] == g
            s["det"] += bool(rec["detected"][i])
            confusion[g][raw[i]] += 1
            if raw[i] != "none":
                s["found"] += 1
                s["found_ok"] += raw[i] == g
    return dict(stats=stats, confusion=confusion)


def pct(a, b):
    return f"{a / b:.1%}" if b else "n/a"


def summary_row(res: dict) -> dict:
    st = res["stats"]
    out = {}
    for g in GESTURES:
        s = st.get(g)
        out[g] = (s["raw_ok"] / s["n"], s["deb_ok"] / s["n"]) if s and s["n"] else (np.nan, np.nan)
    hand = [g for g in ("draw", "hover", "palm") if not np.isnan(out[g][0])]
    out["mean_raw"] = float(np.mean([out[g][0] for g in hand])) if hand else np.nan
    out["mean_deb"] = float(np.mean([out[g][1] for g in hand])) if hand else np.nan
    return out


def print_table(v: Variant, res: dict, k: int):
    print(f"\n### {v.name}, debounce k={k}\n")
    print("| Gesture | Frames | Raw acc. | Debounced acc. | Raw flicker/min | Debounced flicker/min "
          "| Detected % | Hand found % | Acc. when found |")
    print("|---|---|---|---|---|---|---|---|---|")
    for g, s in sorted(res["stats"].items()):
        n, mins = max(s["n"], 1), max(s["ms"] / 60000, 1e-9)
        if g == "none":
            det = found = acc_found = "-"
        else:
            det, found, acc_found = pct(s["det"], n), pct(s["found"], n), pct(s["found_ok"], s["found"])
        print(f"| {g} | {s['n']} | {s['raw_ok']/n:.1%} | {s['deb_ok']/n:.1%} | {s['raw_sw']/mins:.1f} "
              f"| {s['deb_sw']/mins:.1f} | {det} | {found} | {acc_found} |")


def print_confusion(res: dict):
    conf = res["confusion"]
    preds = [p for p in PRED_ORDER if any(conf[g][p] for g in conf)]
    print("\n| gt \\ raw | " + " | ".join(preds) + " |")
    print("|---|" + "---|" * len(preds))
    for g in sorted(conf):
        print(f"| {g} | " + " | ".join(str(conf[g][p]) for p in preds) + " |")


def print_summary(rows: list[tuple[str, dict]], title: str):
    f = lambda x: "n/a" if np.isnan(x) else f"{x:.1%}"
    print(f"\n### {title}\n")
    print("| Variant | draw raw / deb | hover raw / deb | palm raw / deb | none raw | Mean hand raw | Mean hand deb |")
    print("|---|---|---|---|---|---|---|")
    for name, r in rows:
        print(f"| {name} | {f(r['draw'][0])} / {f(r['draw'][1])} | {f(r['hover'][0])} / {f(r['hover'][1])} "
              f"| {f(r['palm'][0])} / {f(r['palm'][1])} | {f(r['none'][0])} | {f(r['mean_raw'])} "
              f"| {f(r['mean_deb'])} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="+", type=Path, help="results/gestures/landmarks_*.npz")
    ap.add_argument("--debounce", type=int, default=3)
    ap.add_argument("--holds", type=int, nargs="+", default=[0, 2, 4, 6])
    ap.add_argument("--dist-on", type=float, default=1.15)
    ap.add_argument("--dist-off", type=float, default=1.0)
    ap.add_argument("--angle-on", type=float, default=ANGLE_ON)
    ap.add_argument("--angle-off", type=float, default=ANGLE_OFF)
    ap.add_argument("--confusion", action="store_true", help="also print a confusion table per variant")
    ap.add_argument("--sweep", action="store_true", help="threshold sweep for both finger tests")
    ap.add_argument("--sweep-hold", type=int, default=0, help="hold-N used during the sweep")
    args = ap.parse_args()

    recs = load(args.files)
    n = sum(len(r["t_ms"]) for r in recs)
    n_det = sum(int(r["detected"].sum()) for r in recs)
    print(f"Loaded {len(recs)} file(s), {n} labelled frames, hand detected in {n_det} "
          f"({n_det / max(n, 1):.1%}, all gt incl. none).")
    for r in recs:
        print(f"  {r['path']}: {len(r['t_ms'])} frames, gt counts {dict(Counter(map(str, r['gt'])))}")

    variants = []
    for hold in args.holds:
        variants.append(Variant("distance", args.dist_on, args.dist_off, hold))
        variants.append(Variant("angle3d", args.angle_on, args.angle_off, hold))
    summary = []
    for v in variants:
        res = evaluate(recs, v, args.debounce)
        print_table(v, res, args.debounce)
        if args.confusion:
            print_confusion(res)
        summary.append((v.name, summary_row(res)))
    print_summary(summary, f"Summary (debounce k={args.debounce}; mean over draw/hover/palm)")

    if args.sweep:
        sweeps = {
            "distance": ([1.05, 1.10, 1.15, 1.20, 1.25, 1.30], [0.90, 0.95, 1.00, 1.05, 1.10]),
            "angle3d": ([140, 150, 160, 165, 170], [110, 120, 130, 140, 150, 160]),
        }
        for method, (ons, offs) in sweeps.items():
            rows = []
            for on in ons:
                for off in offs:
                    if off > on:
                        continue
                    v = Variant(method, on, off, args.sweep_hold)
                    rows.append((v.name, summary_row(evaluate(recs, v, args.debounce))))
            best = max(rows, key=lambda r: (np.nan_to_num(r[1]["mean_deb"]), np.nan_to_num(r[1]["mean_raw"])))
            print_summary(rows, f"Sweep: {method}, hold-{args.sweep_hold}, debounce k={args.debounce}")
            print(f"\nBest {method} by mean debounced acc.: {best[0]} "
                  f"(raw {best[1]['mean_raw']:.1%}, deb {best[1]['mean_deb']:.1%})")


if __name__ == "__main__":
    main()
