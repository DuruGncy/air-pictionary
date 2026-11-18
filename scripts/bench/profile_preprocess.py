"""Profile the live classifier preprocessing (prepare("air") + rasterize(28)) on real air drawings.

Replays every drawing in data/air and data/air_rounds as growing RAW prefixes (5% steps of points,
same prefix rule as eval_early.py, airdraw.ml.prefix) and reports, per bucket of raw prefix points:
  * --breakdown : time per stage of the REFERENCE pipeline (_clean, align+scale, _resample, rdp,
                  round/clip/dedupe/_to_lists, rasterize) + point counts raw vs resampled vs after RDP
  * default     : full preprocess old (reference=True) vs new, median + p95 per bucket

Timing: each call is timed individually with perf_counter; the first 30 calls of each variant are a
warm-up and skipped (StageTimer convention). Run:
    .venv\\Scripts\\python.exe scripts\\bench\\profile_preprocess.py [--breakdown] [--repeat 3]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # repo root: scripts/<stage>/<name>.py
sys.path.insert(0, str(ROOT))

from airdraw.ml import strokes as S  # noqa: E402
from airdraw.ml.prefix import k_for_fraction, n_points, prefix_strokes  # noqa: E402
from airdraw.paths import DATA  # noqa: E402

BUCKETS = [(1, 50), (51, 100), (101, 200), (201, 300), (301, 10 ** 9)]
WARMUP = 30


def bucket_name(lo, hi):
    return f"{lo}+" if hi > 10 ** 8 else f"{lo}-{hi}"


def load_prefixes():
    out = []
    for folder in ("air", "air_rounds"):
        for f in sorted((DATA / folder).glob("*.ndjson")):
            for rec in S.load_ndjson(f):
                d = rec["drawing"]
                n = n_points(d)
                for step in range(1, 21):
                    out.append(prefix_strokes(d, k_for_fraction(n, step / 20)))
    return out


def bucket_of(n):
    for i, (lo, hi) in enumerate(BUCKETS):
        if lo <= n <= hi:
            return i
    return None


def breakdown(prefixes, repeat):
    names = ["clean", "align_scale", "resample", "rdp", "round_dedupe_lists", "rasterize"]
    times = {b: {k: [] for k in names} for b in range(len(BUCKETS))}
    counts = {b: {"raw": [], "resampled": [], "rdp": []} for b in range(len(BUCKETS))}
    calls = 0
    for _ in range(repeat):
        for pre in prefixes:
            b = bucket_of(n_points(pre))
            t = {}
            t0 = time.perf_counter()
            arrs = S._clean(pre)
            t1 = time.perf_counter()
            allp = np.concatenate(arrs)
            mn = allp.min(axis=0)
            extent = float((allp.max(axis=0) - mn).max())
            scale = 255.0 / extent if extent > 0 else 0.0
            scaled = [(a - mn) * scale for a in arrs]
            t2 = time.perf_counter()
            res = [S._resample(p, 1.0) for p in scaled]
            t3 = time.perf_counter()
            rd = [S._rdp_reference(p, 2.0) for p in res]
            t4 = time.perf_counter()
            out = []
            for p in rd:
                p = np.clip(np.round(p), 0, 255)
                if len(p) > 1:
                    dup = np.all(p[1:] == p[:-1], axis=1)
                    p = np.concatenate([p[:1], p[1:][~dup]])
                out.append(p)
            lists = S._to_lists(out)
            t5 = time.perf_counter()
            S._rasterize_reference(lists, 28)
            t6 = time.perf_counter()
            calls += 1
            if calls <= WARMUP:
                continue
            for k, v in zip(names, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t6 - t5)):
                times[b][k].append(v * 1e3)
            counts[b]["raw"].append(n_points(pre))
            counts[b]["resampled"].append(sum(len(p) for p in res))
            counts[b]["rdp"].append(sum(len(p) for p in rd))
    print("| raw points | n | " + " | ".join(names) + " | total | raw pts | resampled pts | after RDP |")
    print("|" + "---|" * (len(names) + 6))
    for b, (lo, hi) in enumerate(BUCKETS):
        if not counts[b]["raw"]:
            continue
        meds = [float(np.median(times[b][k])) for k in names]
        row = [bucket_name(lo, hi), str(len(times[b]["clean"]))] + [f"{m:.3f}" for m in meds]
        row += [f"{sum(meds):.3f}"] + [f"{np.median(counts[b][k]):.0f}" for k in ("raw", "resampled", "rdp")]
        print("| " + " | ".join(row) + " |")
    print("(median ms per stage; point counts are medians over the bucket)")


def compare(prefixes, repeat):
    res = {}
    for label, ref in (("old", True), ("new", False)):
        per = {b: [] for b in range(len(BUCKETS))}
        calls = 0
        for _ in range(repeat):
            for pre in prefixes:
                t0 = time.perf_counter()
                S.rasterize(S.prepare(pre, "air", reference=ref), size=28, reference=ref)
                dt = (time.perf_counter() - t0) * 1e3
                calls += 1
                if calls > WARMUP:
                    per[bucket_of(n_points(pre))].append(dt)
        res[label] = per
    print("| raw points | n | old median | old p95 | new median | new p95 | speedup (median) |")
    print("|---|---|---|---|---|---|---|")
    allo, alln = [], []
    for b, (lo, hi) in enumerate(BUCKETS):
        o, n = np.array(res["old"][b]), np.array(res["new"][b])
        if not len(o):
            continue
        allo += list(o)
        alln += list(n)
        print(f"| {bucket_name(lo, hi)} | {len(o)} | {np.median(o):.3f} | {np.percentile(o, 95):.3f} | "
              f"{np.median(n):.3f} | {np.percentile(n, 95):.3f} | {np.median(o) / np.median(n):.2f}x |")
    print(f"| all | {len(allo)} | {np.median(allo):.3f} | {np.percentile(allo, 95):.3f} | "
          f"{np.median(alln):.3f} | {np.percentile(alln, 95):.3f} | {np.median(allo) / np.median(alln):.2f}x |")
    print("(ms per prepare('air') + rasterize(28) call, 30 warm-up calls skipped per variant)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--breakdown", action="store_true")
    ap.add_argument("--repeat", type=int, default=3)
    a = ap.parse_args()
    prefixes = load_prefixes()
    print(f"{len(prefixes)} prefixes, repeat {a.repeat}")
    (breakdown if a.breakdown else compare)(prefixes, a.repeat)


if __name__ == "__main__":
    main()
