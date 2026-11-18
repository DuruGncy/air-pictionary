"""Day 4: how do air strokes differ from Quick, Draw! strokes? (to size the augmentation)

Compares the air DEV set (data/air_rounds) with a Quick, Draw! TRAIN-split sample. The frozen air
TEST set (data/air) is also printed, clearly labelled, for reference only: do NOT tune on it.

Everything is measured in the QD 0-255 frame:
  * QD          : simplified strokes as stored (already aligned, scaled to 255, resampled, RDP eps 2).
  * air (simp)  : air through `simplify_like_quickdraw` (the real model input path, RDP eps 2).
  * air (raw)   : air aligned + scaled to 255 exactly like step 1-2 of the simplification but WITHOUT
                  resample/RDP, because RDP removes most small jitter and would hide it.

Metrics (per drawing, then median [p25, p75] over drawings):
  jitter_rms   : RMS distance (0-255 units) of the stroke from a smoothed copy of itself. Each stroke is
                 resampled at a fixed 1-unit arc-length spacing (so point density cannot bias the
                 comparison), then Gaussian-smoothed along arc length (sigma = JITTER_SIGMA units, window
                 shrinks symmetrically at the ends). Pooled over all resampled points of the drawing.
                 Strokes shorter than 4*sigma are skipped. Note: a sharp corner also counts as
                 "jitter" here, equally for both sources.
  n_strokes    : strokes per drawing.
  pts_per_stroke: points per stroke after simplification (mean per drawing).
  ink_length   : total polyline length (0-255 units).
  hook_deg     : at each stroke end (start and end, strokes >= 40 units long): the turn angle between
                 the direction of the last HOOK_LEN units and the direction of the HOOK_LEN..3*HOOK_LEN
                 units before it. Reported as the median angle and the % of ends turning > 45 deg.
  aspect       : bounding-box width / height (all points).
  raw_step     : median distance between consecutive raw air points (one camera frame), 0-255 units.

Usage: .venv\\Scripts\\python.exe scripts\\data\\air_stats.py [--qd-per-class 50]
Outputs: results/air_eval/air_stats.csv, results/air_eval/air_stats.md
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # repo root: scripts/<stage>/<name>.py
sys.path.insert(0, str(ROOT))
from airdraw.ml.strokes import _clean, _resample, load_ndjson, normalize, simplify_like_quickdraw  # noqa: E402
from airdraw.paths import AIR, AIR_ROUNDS, QUICKDRAW, RESULTS_AIR_EVAL  # noqa: E402
from airdraw.tracking.filters import gaussian_smooth  # noqa: E402

RESULTS = RESULTS_AIR_EVAL  # results/air_eval
JITTER_SIGMA = 4.0   # 0-255 units; ~1.6% of the drawing: removes hand shake, keeps shape
HOOK_LEN = 8.0       # 0-255 units
HOOK_MIN_STROKE = 40.0


def air_raw_scaled(strokes) -> list[np.ndarray]:
    """Steps 1-2 of simplify_like_quickdraw only (align top-left, longest side -> 255): no resample, no RDP."""
    arrs = _clean(strokes)
    if not arrs:
        return []
    allp = np.concatenate(arrs)
    mn = allp.min(axis=0)
    ext = float((allp.max(axis=0) - mn).max())
    sc = 255.0 / ext if ext > 0 else 0.0
    return [(a - mn) * sc for a in arrs]


def _arclen(p: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])


def jitter_sq(arrs) -> tuple[float, int]:
    """Sum of squared deviations from the smoothed stroke, and point count (pooled over strokes)."""
    ss, n = 0.0, 0
    for a in arrs:
        if len(a) < 2:
            continue
        r = _resample(a, 1.0)
        if len(r) < 3 or _arclen(r)[-1] < 4 * JITTER_SIGMA:
            continue
        sm = gaussian_smooth(r, _arclen(r), JITTER_SIGMA)
        d2 = ((r - sm) ** 2).sum(1)
        ss += float(d2.sum())
        n += len(r)
    return ss, n


def _angle(u, v) -> float:
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu == 0 or nv == 0:
        return float("nan")
    c = np.clip(np.dot(u, v) / (nu * nv), -1, 1)
    return float(np.degrees(np.arccos(c)))


def hook_angles(arrs) -> list[float]:
    out = []
    for a in arrs:
        if len(a) < 2:
            continue
        r = _resample(a, 1.0)
        L = _arclen(r)
        if L[-1] < HOOK_MIN_STROKE:
            continue
        at = lambda s: np.array([np.interp(s, L, r[:, 0]), np.interp(s, L, r[:, 1])])
        e = L[-1]
        out.append(_angle(at(e) - at(e - HOOK_LEN), at(e - HOOK_LEN) - at(e - 3 * HOOK_LEN)))  # end
        out.append(_angle(at(0) - at(HOOK_LEN), at(HOOK_LEN) - at(3 * HOOK_LEN)))           # start
    return [x for x in out if np.isfinite(x)]


def drawing_stats(simp: list[np.ndarray], raw: list[np.ndarray] | None) -> dict:
    allp = np.concatenate(simp)
    w, h = allp.max(0) - allp.min(0)
    ss, n = jitter_sq(simp)
    d = {"n_strokes": len(simp), "pts_per_stroke": float(np.mean([len(a) for a in simp])),
         "ink_length": float(sum(_arclen(a)[-1] for a in simp)),
         "jitter_rms": float(np.sqrt(ss / n)) if n else float("nan"),
         "aspect": float(w / h) if h > 0 else float("nan"), "_hooks": hook_angles(simp)}
    if raw is not None:
        ss, n = jitter_sq(raw)
        d["jitter_rms_raw"] = float(np.sqrt(ss / n)) if n else float("nan")
        d["ink_length_raw"] = float(sum(_arclen(a)[-1] for a in raw))
        d["pts_per_stroke_raw"] = float(np.mean([len(a) for a in raw]))
        segs = np.concatenate([np.linalg.norm(np.diff(a, axis=0), axis=1) for a in raw if len(a) > 1] or [[np.nan]])
        d["raw_step"] = float(np.nanmedian(segs)) if np.isfinite(segs).any() else float("nan")
        d["_hooks_raw"] = hook_angles(raw)
    return d


def load_air(folder: Path) -> list[dict]:
    out = []
    for f in sorted(folder.glob("*.ndjson")):
        for r in load_ndjson(f):
            simp = [np.asarray(s, float).T for s in simplify_like_quickdraw(r["drawing"])]
            raw = air_raw_scaled(r["drawing"])
            if simp:
                out.append(drawing_stats(simp, raw))
    return out


def load_qd(per_class: int) -> list[dict]:
    """First `per_class` TRAIN-split drawings per class (split membership from the cache key_ids)."""
    z = np.load(QUICKDRAW / "cache_28.npz")
    train_keys = set(z["key_ids"][z["split"] == 0].tolist())
    names = [str(n) for n in z["class_names"]]
    out = []
    for name in names:
        path = QUICKDRAW / f"{name.replace(' ', '_')}.ndjson"
        k = 0
        with open(path, encoding="utf-8") as f:
            import json
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if str(r["key_id"]) not in train_keys:
                    continue
                simp = [np.asarray(s, float).T for s in normalize(r["drawing"])]
                if simp:
                    out.append(drawing_stats(simp, None))
                    k += 1
                if k >= per_class:
                    break
    return out


def summarize(ds: list[dict]) -> dict:
    def q(key):
        v = np.array([d[key] for d in ds if key in d and np.isfinite(d[key])])
        if not len(v):
            return None
        return (float(np.median(v)), float(np.percentile(v, 25)), float(np.percentile(v, 75)))

    out = {"n_drawings": len(ds)}
    for k in ("jitter_rms", "jitter_rms_raw", "n_strokes", "pts_per_stroke", "pts_per_stroke_raw",
              "ink_length", "ink_length_raw", "aspect", "raw_step"):
        out[k] = q(k)
    for key, name in (("_hooks", "hook"), ("_hooks_raw", "hook_raw")):
        hs = np.array([a for d in ds for a in d.get(key, [])])
        out[f"{name}_median_deg"] = float(np.median(hs)) if len(hs) else None
        out[f"{name}_gt45_frac"] = float((hs > 45).mean()) if len(hs) else None
        out[f"{name}_n_ends"] = int(len(hs))
    return out


ROWS = [
    ("jitter_rms", "Jitter RMS, simplified (0-255 units)"),
    ("jitter_rms_raw", "Jitter RMS, raw scaled, no RDP (0-255 units)"),
    ("n_strokes", "Strokes per drawing"),
    ("pts_per_stroke", "Points per stroke, simplified"),
    ("pts_per_stroke_raw", "Points per stroke, raw (camera frames)"),
    ("ink_length", "Ink length, simplified (0-255 units)"),
    ("ink_length_raw", "Ink length, raw scaled (0-255 units)"),
    ("aspect", "Aspect ratio w/h"),
    ("raw_step", "Raw point spacing per camera frame, median (0-255 units)"),
]


def fmt(v):
    if v is None:
        return "-"
    if isinstance(v, tuple):
        return f"{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]"
    return f"{v:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qd-per-class", type=int, default=50)
    ap.add_argument("--air-dev", default=str(AIR_ROUNDS))
    ap.add_argument("--air-test", default=str(AIR))
    args = ap.parse_args()

    sets = {"air_dev": summarize(load_air(Path(args.air_dev))),
            "qd_train_sample": summarize(load_qd(args.qd_per_class)),
            "air_test_REFERENCE_ONLY": summarize(load_air(Path(args.air_test)))}
    cols = list(sets)

    md = ["## Day 4 air vs Quick, Draw! stroke statistics", "",
          f"Median [p25, p75] over drawings. QD = {args.qd_per_class} train-split drawings per class. "
          f"Jitter: 1-unit arc-length resampling, Gaussian sigma {JITTER_SIGMA:g} units along arc length. "
          f"Hooks: turn angle of the last/first {HOOK_LEN:g} units vs the {HOOK_LEN:g}-{3 * HOOK_LEN:g} units "
          f"before, strokes >= {HOOK_MIN_STROKE:g} units. The air TEST column is reference only (not for tuning).",
          "",
          "| Metric | " + " | ".join(f"{c} (n={sets[c]['n_drawings']})" for c in cols) + " |",
          "|---|" + "---|" * len(cols)]
    for key, label in ROWS:
        md.append(f"| {label} | " + " | ".join(fmt(sets[c][key]) for c in cols) + " |")
    for pre, label in (("hook", "simplified"), ("hook_raw", "raw scaled")):
        md.append(f"| Stroke-end turn angle, median deg ({label}) | "
                  + " | ".join(f"{fmt(sets[c][pre + '_median_deg'])} (n={sets[c][pre + '_n_ends']} ends)" for c in cols) + " |")
        md.append(f"| Stroke ends turning > 45 deg ({label}) | "
                  + " | ".join("-" if sets[c][pre + "_gt45_frac"] is None else f"{100 * sets[c][pre + '_gt45_frac']:.1f}%"
                               for c in cols) + " |")

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "air_stats.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    with open(RESULTS / "air_stats.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "set", "median", "p25", "p75"])
        for c in cols:
            for k, v in sets[c].items():
                if isinstance(v, tuple):
                    w.writerow([k, c, *[round(x, 4) for x in v]])
                elif v is not None:
                    w.writerow([k, c, round(v, 4), "", ""])
    print("\n".join(md))
    print(f"\nwrote {RESULTS / 'air_stats.md'}\n      {RESULTS / 'air_stats.csv'}")


if __name__ == "__main__":
    main()
