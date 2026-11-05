"""Day 5: early-guess comparison. How much of a drawing does each model need before it guesses right?

Every drawing is replayed as a growing prefix and classified with the model's FULL live
preprocessing (the same `classify(raw_strokes)` call the live app makes every frame, which
re-simplifies the whole drawing each time):

    prefix at fraction f = the first ceil(f * N) RAW points in drawing order (N = all points over
    all strokes, the last kept stroke cut), f = 1/steps, 2/steps, ..., 1.

For air drawings a second x-axis is computed: f = fraction of the drawing TIME (t_ms of the last
point; pen-up pauses count as time). Points is the primary axis (comparable with Quick, Draw!,
which has no time in the simplified data).

Sets
  * air  : data/air/*.ndjson, the frozen air TEST set (90 drawings). Report only.
  * qd   : Quick, Draw! TEST split (Day 2 md5(key_id) split from cache_28.npz), `--qd-per-class`
           drawings per class, fixed seed. The simplified strokes are fed through the SAME raw
           `classify()` path as air (i.e. prepare("air") re-simplifies them). This is not pixel
           identical to the Day 2 test rasters (prepare("quickdraw") = no rescale, no second RDP);
           the difference is measured at f = 1 and printed in the summary. Reason for the choice:
           a prefix must be rescaled to 0..255 the way the live app does it, and every model
           (CNN, GRU) must get its own unmodified preprocessing through one interface.

Metrics: top-1 / top-3 / mean p(true) curves; per drawing f_first (first f with top-1 correct),
f_stable (smallest f after which top-1 stays correct up to 100%; None if wrong at 100%), f_lock
(first f with top-1 == target and p >= 0.5: a SINGLE-STEP version of the game rule, which needs 3
consecutive frames; on a 5%-step grid one step is already several frames), f_conf_wrong (first f
with a wrong top-1 at p >= 0.5: a confident wrong guess the player would see). AUC = mean top-1
over the `steps` fractions (area under the step curve on (0, 1]). Paired model comparisons on air:
sign test on f_stable (exact binomial; scipy not installed -> no Wilcoxon) and exact McNemar on
top-1 at 25/50/75/100%.

Usage:
  .venv\\Scripts\\python.exe eval_early.py [--models models/cnn_28.pt models/cnn_28_aug.pt models/rnn_seq.pt]
      [--qd-per-class 50] [--steps 20] [--tag TAG] [--workers N] [--no-cache]
Per-model probabilities are cached in results/day5_early_cache_<model stem>.npz, keyed on the
checkpoint mtime/size and the data/settings, so adding a model later only computes the new one.
Outputs: results/day5_early_curve[_TAG].csv, results/day5_early_per_drawing[_TAG].csv,
         results/day5_early_summary[_TAG].md, results/day5_early_curve[_TAG].png
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import time
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
QD_DIR = ROOT / "data" / "quickdraw"
DEFAULT_MODELS = [ROOT / "models" / "cnn_28.pt", ROOT / "models" / "cnn_28_aug.pt", ROOT / "models" / "rnn_seq.pt"]
DAY4_AIR_TOP1 = {"cnn_28": 83, "cnn_28_aug": 86}  # Day 4 headline, filter none, n = 90
LOCK_P = 0.5
CHECKPOINTS = (0.25, 0.5, 0.75, 1.0)


# ----------------------------------------------------------------------------- prefixes (pure, tested)
def n_points(strokes) -> int:
    return sum(min(len(s[0]), len(s[1])) for s in strokes if s is not None and len(s) >= 2)


def k_for_fraction(n: int, frac: float) -> int:
    """ceil(frac * n), at least 1, at most n (tolerant to float error: 0.15 * 20 -> 3, not 4)."""
    if n <= 0:
        return 0
    return int(min(n, max(1, math.ceil(frac * n - 1e-9))))


def prefix_strokes(strokes, k: int) -> list[list[list]]:
    """The first `k` points of the drawing in drawing order; the last kept stroke is cut.

    All rows of a stroke are kept (x, y and t if present), so a model that uses time still sees it.
    Empty strokes are skipped. k >= total returns a copy of the whole drawing.
    """
    out = []
    for s in strokes:
        if s is None or len(s) < 2:
            continue
        m = min(len(r) for r in s)
        if m == 0:
            continue
        if k <= 0:
            break
        take = min(k, m)
        out.append([list(r[:take]) for r in s])
        k -= take
    return out


def prefix_by_points(strokes, frac: float):
    return prefix_strokes(strokes, k_for_fraction(n_points(strokes), frac))


def k_for_time(strokes, frac: float) -> int:
    """Number of leading points (drawing order) with t <= t0 + frac * (t_max - t0); at least 1."""
    ts = [t for s in strokes if s is not None and len(s) >= 3 for t in s[2][:min(len(r) for r in s)]]
    n = n_points(strokes)
    if not ts or len(ts) != n:
        raise ValueError("time axis needs a t row on every stroke")
    t0, tmax = ts[0], max(ts)
    if tmax <= t0:
        return n
    thr = t0 + frac * (tmax - t0) + 1e-6
    k = 0
    for t in ts:
        if t > thr:
            break
        k += 1
    return max(1, min(n, k))


# ----------------------------------------------------------------------------- per-drawing metrics (pure, tested)
def f_first(correct, fracs):
    """First fraction where top-1 is correct, None if never."""
    for c, f in zip(correct, fracs):
        if c:
            return float(f)
    return None


def f_stable(correct, fracs):
    """Smallest fraction after which top-1 stays correct up to the last fraction; None if wrong at the end."""
    correct = list(correct)
    if not correct or not correct[-1]:
        return None
    i = len(correct) - 1
    while i > 0 and correct[i - 1]:
        i -= 1
    return float(fracs[i])


def first_true(mask, fracs):
    for m, f in zip(mask, fracs):
        if m:
            return float(f)
    return None


def binom_two_sided(k: int, n: int) -> float:
    """Exact two-sided binomial test p-value at p = 0.5 (sign test / exact McNemar)."""
    if n == 0:
        return 1.0
    k = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


# ----------------------------------------------------------------------------- model loading
def load_model(path):
    """airdraw.classifier.load_classifier if available (CNN or GRU), else LiveClassifier (CNN)."""
    try:
        from airdraw.classifier import load_classifier
    except ImportError:
        load_classifier = None
    if load_classifier is not None:
        return load_classifier(str(path))
    from airdraw.classifier import LiveClassifier
    return LiveClassifier(str(path))


_W = {}


def _worker_init(path):
    import torch
    torch.set_num_threads(1)
    _W["clf"] = load_model(path)


def _worker_run(job):
    """job = (strokes, [k1, k2, ...]) -> (len(ks), C) float32 probabilities."""
    strokes, ks = job
    clf = _W["clf"]
    out = []
    for k in ks:
        clf.classify(prefix_strokes(strokes, k))
        p = clf.last_probs
        out.append(np.full(len(clf.class_names), np.nan, np.float32) if p is None else np.asarray(p, np.float32))
    return np.stack(out)


# ----------------------------------------------------------------------------- data
def load_air(folder: Path) -> list[dict]:
    """Same naming as eval_air.load_air (file, or file#i when a file holds several records)."""
    from airdraw.strokes import load_ndjson
    out = []
    for f in sorted(folder.glob("*.ndjson")):
        recs = load_ndjson(f)
        for i, r in enumerate(recs):
            name = f.name if len(recs) == 1 else f"{f.name}#{i}"
            out.append({"id": name, "word": r["word"], "drawing": r["drawing"]})
    return out


def load_qd_test(per_class: int, seed: int = 0) -> list[dict]:
    """`per_class` drawings per class from the Day 2 TEST split (rows of cache_28.npz with split == test)."""
    from airdraw.strokes import load_ndjson
    z = np.load(QD_DIR / "cache_28.npz")
    split, labels, key_ids = z["split"], z["labels"], z["key_ids"]
    names = [str(n) for n in z["class_names"]]
    te = list(map(str, z["split_names"])).index("test")
    rng = np.random.default_rng(seed)
    out = []
    for ci, name in enumerate(names):
        rows = np.where((split == te) & (labels == ci))[0]
        pick = np.sort(rng.choice(rows, size=min(per_class, len(rows)), replace=False))
        need = {str(key_ids[r]): int(r) for r in pick}
        found = {}
        for rec in load_ndjson(QD_DIR / f"{name.replace(' ', '_')}.ndjson"):
            k = str(rec["key_id"])
            if k in need:
                found[k] = rec["drawing"]
        missing = set(need) - set(found)
        if missing:
            raise RuntimeError(f"{name}: {len(missing)} test key_ids missing from ndjson")
        for k, r in need.items():
            out.append({"id": k, "word": name, "drawing": found[k], "cache_row": r})
    return out


# ----------------------------------------------------------------------------- evaluation
def jobs_for(recs, steps, axis):
    fracs = [i / steps for i in range(1, steps + 1)]
    jobs = []
    for r in recs:
        if axis == "points":
            n = n_points(r["drawing"])
            ks = [k_for_fraction(n, f) for f in fracs]
        else:
            ks = [k_for_time(r["drawing"], f) for f in fracs]
        jobs.append((r["drawing"], ks))
    return jobs


def fingerprint(recs, steps, extra="") -> str:
    h = hashlib.md5()
    h.update(f"{steps}|{extra}".encode())
    for r in recs:
        h.update(f"{r['id']}|{r['word']}|{n_points(r['drawing'])};".encode())
    return h.hexdigest()


def run_model(path: Path, sets: dict, steps: int, workers: int, use_cache: bool):
    """-> (class_names, arch, {(set, axis): probs (n_draw, steps, C)}, seconds computed, from_cache)."""
    st = path.stat()
    key = {"mtime": st.st_mtime, "size": st.st_size, "steps": steps,
           "data": {s: fingerprint(recs, steps) for s, (recs, _) in sets.items()},
           "version": 1}
    cache = RESULTS / f"day5_early_cache_{path.stem}.npz"
    if use_cache and cache.exists():
        z = np.load(cache, allow_pickle=False)
        if json.loads(str(z["key"])) == key:
            probs = {tuple(k.split("|")): z[k] for k in z.files if "|" in k}
            return [str(c) for c in z["class_names"]], str(z["arch"]), probs, 0.0, True
    clf = load_model(path)
    class_names, arch = list(clf.class_names), str(getattr(clf, "arch", "cnn"))
    if isinstance(getattr(clf, "arch", None), dict):
        arch = clf.arch.get("name", "?")
    t0 = time.perf_counter()
    probs = {}
    with Pool(workers, initializer=_worker_init, initargs=(str(path),)) as pool:
        for s, (recs, axes) in sets.items():
            for axis in axes:
                jobs = jobs_for(recs, steps, axis)
                res = pool.map(_worker_run, jobs, chunksize=max(1, len(jobs) // (workers * 4)))
                probs[(s, axis)] = np.stack(res)
    secs = time.perf_counter() - t0
    np.savez_compressed(cache, key=json.dumps(key), class_names=np.array(class_names), arch=arch,
                        **{f"{s}|{a}": p for (s, a), p in probs.items()})
    return class_names, arch, probs, secs, False


def analyse(probs: np.ndarray, recs, class_names, fracs):
    """probs (n, steps, C) -> per-drawing dicts + arrays top1/top3/p_true (n, steps)."""
    cidx = {c: i for i, c in enumerate(class_names)}
    y = np.array([cidx[r["word"]] for r in recs])
    pt = probs[np.arange(len(y)), :, y]                       # (n, steps)
    rank = (probs > pt[:, :, None]).sum(2)                     # 0 = top-1 (ties count in favour)
    top1, top3 = rank == 0, rank < 3
    pmax, amax = probs.max(2), probs.argmax(2)
    rows = []
    for i, r in enumerate(recs):
        c = top1[i]
        lock = c & (pt[i] >= LOCK_P)
        wrong_conf = (~c) & (pmax[i] >= LOCK_P)
        row = {"id": r["id"], "word": r["word"], "n_points": n_points(r["drawing"]),
               "f_first": f_first(c, fracs), "f_stable": f_stable(c, fracs),
               "f_lock": first_true(lock, fracs), "f_conf_wrong": first_true(wrong_conf, fracs),
               "conf_wrong_name": class_names[amax[i][int(np.argmax(wrong_conf))]] if wrong_conf.any() else "",
               "top1_final": class_names[amax[i, -1]], "p_true_final": round(float(pt[i, -1]), 5),
               "correct_seq": "".join("1" if v else "0" for v in c)}
        for q in CHECKPOINTS:
            j = int(round(q * len(fracs))) - 1
            row[f"top1_at_{int(q * 100)}"] = int(c[j])
        rows.append(row)
    return rows, top1, top3, pt


def fmt_f(v):
    return "-" if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))) else f"{100 * v:.0f}%"


def median_inf(vals):
    """Median with None treated as +inf ('never')."""
    a = np.array([math.inf if v is None else v for v in vals], float)
    return float(np.median(a)) if len(a) else math.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=[str(p) for p in DEFAULT_MODELS])
    ap.add_argument("--qd-per-class", type=int, default=50)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--air", default=str(ROOT / "data" / "air"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    T0 = time.perf_counter()
    RESULTS.mkdir(exist_ok=True)
    sfx = f"_{args.tag}" if args.tag else ""
    fracs = [i / args.steps for i in range(1, args.steps + 1)]

    t = time.perf_counter()
    air = load_air(Path(args.air))
    qd = load_qd_test(args.qd_per_class, args.seed) if args.qd_per_class > 0 else []
    print(f"data: air {len(air)} drawings, qd {len(qd)} drawings ({time.perf_counter() - t:.1f}s)")
    sets = {"air": (air, ["points", "time"])}
    if qd:
        sets["qd"] = (qd, ["points"])

    models = []
    for m in args.models:
        p = Path(m)
        if not p.exists():
            print(f"WARNING: {p} not found, skipping")
            continue
        t = time.perf_counter()
        names, arch, probs, secs, cached = run_model(p, sets, args.steps, args.workers, not args.no_cache)
        print(f"{p.stem}: arch {arch}, {'from cache' if cached else f'computed in {secs:.1f}s'} "
              f"({time.perf_counter() - t:.1f}s)")
        models.append({"name": p.stem, "path": p, "arch": arch, "class_names": names, "probs": probs,
                       "secs": secs, "cached": cached})
    if not models:
        raise SystemExit("no models")

    curve_rows, per_rows, res = [], [], {}
    for m in models:
        for (s, axis), probs in m["probs"].items():
            recs = [r for r in sets[s][0] if r["word"] in m["class_names"]]
            if len(recs) != len(sets[s][0]):
                print(f"  {m['name']}/{s}: {len(sets[s][0]) - len(recs)} drawings with unknown words dropped")
                keep = [i for i, r in enumerate(sets[s][0]) if r["word"] in m["class_names"]]
                probs = probs[keep]
            rows, top1, top3, pt = analyse(probs, recs, m["class_names"], fracs)
            res[(m["name"], s, axis)] = {"rows": rows, "top1": top1, "top3": top3, "pt": pt}
            n = len(recs)
            for j, f in enumerate(fracs):
                k1 = int(top1[:, j].sum())
                lo, hi = wilson(k1, n)
                curve_rows.append({"model": m["name"], "set": s, "axis": axis, "fraction": round(f, 4), "n": n,
                                   "top1": round(k1 / n, 5), "top3": round(float(top3[:, j].mean()), 5),
                                   "mean_p_true": round(float(pt[:, j].mean()), 5),
                                   "top1_lo": round(lo, 5), "top1_hi": round(hi, 5)})
            for r in rows:
                per_rows.append({"model": m["name"], "set": s, "axis": axis, **r})

    # ---- sanity check: f = 1.0 (points axis) on air must reproduce Day 4 (filter none) per drawing
    sanity = []
    for m in models:
        d4 = RESULTS / f"day4_air_eval_{m['name']}.csv"
        rows = res[(m["name"], "air", "points")]["rows"]
        k = sum(r["top1_at_100"] for r in rows)
        line = f"`{m['name']}`: air top-1 at 100% = {k}/{len(rows)}"
        if d4.exists():
            with open(d4, encoding="utf-8") as f:
                ref = {r["file"]: r for r in csv.DictReader(f) if r["set"] == "air_test" and r["filter"] == "none"}
            mism = [r["id"] for r in rows if r["id"] not in ref or int(ref[r["id"]]["top1"]) != r["top1_at_100"]]
            dp = max(abs(float(ref[r["id"]]["p_true"]) - r["p_true_final"]) for r in rows if r["id"] in ref)
            kref = sum(int(v["top1"]) for v in ref.values())
            ok = not mism and len(ref) == len(rows) and k == kref
            if m["name"] in DAY4_AIR_TOP1:
                ok = ok and k == DAY4_AIR_TOP1[m["name"]]
            line += (f"; Day 4 = {kref}/{len(ref)}; per-drawing top-1 mismatches {len(mism)}; "
                     f"max |p(true) diff| {dp:.1e} -> {'PASS' if ok else 'FAIL'}")
            assert ok, f"sanity check failed for {m['name']}: {mism[:5]}"
        else:
            line += " (no Day 4 file, not checked)"
        sanity.append(line)
        print("SANITY " + line)

    # ---- QD path check at f = 1: classify() path (prepare('air') re-simplify) vs the Day 2 cached rasters
    qd_check = []
    if qd:
        import torch
        z = np.load(QD_DIR / "cache_28.npz")
        imgs = z["images"][[r["cache_row"] for r in qd]].astype(np.float32) / 255.0
        for m in models:
            clf = load_model(m["path"])
            if not hasattr(clf, "model") or "rnn" in m["arch"].lower() or "gru" in m["arch"].lower():
                continue
            with torch.inference_mode():
                pc = torch.softmax(clf.model(torch.from_numpy(imgs)[:, None]), 1).numpy()
            names = m["class_names"]
            y = np.array([names.index(r["word"]) for r in qd])
            pred_cache = pc.argmax(1)
            pred_live = m["probs"][("qd", "points")][:, -1].argmax(1)
            qd_check.append(f"`{m['name']}`: top-1 Day 2 rasters {np.mean(pred_cache == y):.1%} vs live path "
                            f"{np.mean(pred_live == y):.1%}; top-1 prediction agreement "
                            f"{np.mean(pred_cache == pred_live):.1%} ({int((pred_cache != pred_live).sum())}/{len(y)} differ)")
            print("QD PATH " + qd_check[-1])

    # ---- write CSVs
    with open(RESULTS / f"day5_early_curve{sfx}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(curve_rows[0]))
        w.writeheader()
        w.writerows(curve_rows)
    with open(RESULTS / f"day5_early_per_drawing{sfx}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_rows[0]))
        w.writeheader()
        w.writerows([{k: ("" if v is None else v) for k, v in r.items()} for r in per_rows])

    # ---- summary tables
    md = [f"## Day 5 early-guess comparison{(' (tag `' + args.tag + '`)') if args.tag else ''}", "",
          f"Prefix = first ceil(f*N) raw points (drawing order), re-preprocessed by each model's live `classify()`; "
          f"{args.steps} steps of {100 / args.steps:.0f}%. Air = frozen test set (n={len(air)}); "
          f"QD = Quick, Draw! test split, {args.qd_per_class}/class (n={len(qd)}, seed {args.seed}). "
          f"AUC = mean top-1 over the {args.steps} fractions. f_stable 'never' = wrong at 100%. "
          f"Lock = single-step game rule (top-1 = target and p >= {LOCK_P}). "
          f"Confident wrong = top-1 wrong with p >= {LOCK_P} at some prefix.", "",
          "**Sanity check (air, f = 100%, points axis vs Day 4 filter none):**", ""]
    md += [f"- {s}" for s in sanity] + [""]
    if qd_check:
        md += ["**QD input path at f = 100%** (live `classify()` re-simplifies QD strokes; Day 2 rasters do not):", ""]
        md += [f"- {s}" for s in qd_check] + [""]
    hdr = ("| Model | n | AUC top-1 | Top-1 @25 / 50 / 75 / 100% | Top-3 @50% | Median f_first | Median f_stable "
           "| Mean f_stable (stable only) | Stably correct by 25 / 50 / 75% | Median f_lock | Locked by 50% "
           "| Confident wrong ever |")
    for s, axis, title in (("air", "points", "Air TEST, x = % of points (primary)"),
                           ("qd", "points", "Quick, Draw! test, x = % of points"),
                           ("air", "time", "Air TEST, x = % of drawing time")):
        keys = [m["name"] for m in models if (m["name"], s, axis) in res]
        if not keys:
            continue
        md += [f"**{title}**", "", hdr, "|" + "---|" * 12]
        for name in keys:
            R = res[(name, s, axis)]
            rows, top1, top3 = R["rows"], R["top1"], R["top3"]
            n = len(rows)
            fs = [r["f_stable"] for r in rows]
            stab = [v for v in fs if v is not None]
            acc = lambda q: top1[:, int(round(q * args.steps)) - 1].mean()
            by = lambda q: np.mean([v is not None and v <= q + 1e-9 for v in fs])
            locks = [r["f_lock"] for r in rows]
            md.append(f"| `{name}` | {n} | {top1.mean():.3f} | "
                      + " / ".join(f"{100 * acc(q):.1f}" for q in CHECKPOINTS) + "% | "
                      f"{100 * top3[:, int(round(0.5 * args.steps)) - 1].mean():.1f}% | "
                      f"{fmt_f(median_inf([r['f_first'] for r in rows]))} | {fmt_f(median_inf(fs))} | "
                      f"{fmt_f(float(np.mean(stab)) if stab else None)} (n={len(stab)}) | "
                      + " / ".join(f"{100 * by(q):.0f}" for q in (0.25, 0.5, 0.75)) + "% | "
                      f"{fmt_f(median_inf(locks))} | {100 * np.mean([v is not None and v <= 0.5 + 1e-9 for v in locks]):.0f}% | "
                      f"{sum(r['f_conf_wrong'] is not None for r in rows)}/{n} |")
        md.append("")

    # ---- paired comparisons on air (points axis)
    names_air = [m["name"] for m in models if (m["name"], "air", "points") in res]
    if len(names_air) >= 2:
        md += ["**Paired comparisons, air TEST, points axis** (A vs B). f_stable: 'never' ranks worst; sign test "
               "(exact binomial, ties dropped; scipy not installed, so no Wilcoxon). Top-1 at checkpoints: exact McNemar "
               "(A-only correct / B-only correct).", "",
               "| A | B | f_stable A earlier / B earlier / tie | Median diff A-B (both stable) | Sign test p "
               "| @25%: A-only / B-only, p | @50% | @75% | @100% |", "|---|---|---|---|---|---|---|---|---|"]
        for a, b in combinations(names_air, 2):
            ra, rb = res[(a, "air", "points")], res[(b, "air", "points")]
            fa = [math.inf if r["f_stable"] is None else r["f_stable"] for r in ra["rows"]]
            fb = [math.inf if r["f_stable"] is None else r["f_stable"] for r in rb["rows"]]
            assert [r["id"] for r in ra["rows"]] == [r["id"] for r in rb["rows"]]
            ae = sum(x < y - 1e-9 for x, y in zip(fa, fb))
            be = sum(y < x - 1e-9 for x, y in zip(fa, fb))
            tie = len(fa) - ae - be
            diffs = [x - y for x, y in zip(fa, fb) if math.isfinite(x) and math.isfinite(y)]
            cells = []
            for q in CHECKPOINTS:
                j = int(round(q * args.steps)) - 1
                ca, cb = ra["top1"][:, j], rb["top1"][:, j]
                b1, c1 = int((ca & ~cb).sum()), int((~ca & cb).sum())
                cells.append(f"{b1} / {c1}, p={binom_two_sided(b1, b1 + c1):.3f}")
            md.append(f"| `{a}` | `{b}` | {ae} / {be} / {tie} | {100 * float(np.median(diffs)):+.1f} pp "
                      f"| {binom_two_sided(ae, ae + be):.3f} | " + " | ".join(cells) + " |")
        md.append("")

    # ---- plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    x = 100 * np.array(fracs)
    for mi, m in enumerate(models):
        col = colors[mi % len(colors)]
        for s, ls in (("air", "-"), ("qd", "--")):
            R = res.get((m["name"], s, "points"))
            if R is None:
                continue
            n = len(R["rows"])
            y1 = R["top1"].mean(0)
            lbl = f"{m['name']} ({'air test' if s == 'air' else 'Quick, Draw! test'}, n={n})"
            axes[0].plot(x, 100 * y1, ls, color=col, marker="o" if s == "air" else None, ms=3, label=lbl)
            axes[1].plot(x, R["pt"].mean(0), ls, color=col, marker="o" if s == "air" else None, ms=3, label=lbl)
            if s == "air":
                ci = np.array([wilson(int(k), n) for k in R["top1"].sum(0)])
                axes[0].fill_between(x, 100 * ci[:, 0], 100 * ci[:, 1], color=col, alpha=0.12, lw=0)
    axes[0].set(xlabel="% of drawing (raw points, drawing order)", ylabel="Top-1 accuracy (%)",
                title="Top-1 accuracy vs % drawn (band: 95% Wilson, air)", ylim=(0, 100), xlim=(0, 100))
    axes[1].set(xlabel="% of drawing (raw points, drawing order)", ylabel="Mean p(true class)",
                title="Mean probability of the true class vs % drawn", ylim=(0, 1), xlim=(0, 100))
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Day 5: how early does each model guess right? (solid = air, dashed = Quick, Draw!)")
    fig.tight_layout()
    png = RESULTS / f"day5_early_curve{sfx}.png"
    fig.savefig(png, dpi=120)
    plt.close(fig)

    runtime = time.perf_counter() - T0
    per_model = ", ".join(f"{m['name']}: " + ("cached" if m["cached"] else f"{m['secs']:.1f}s") for m in models)
    md += [f"Runtime: {runtime:.1f}s total ({per_model}; {args.workers} workers).", ""]
    sum_md = RESULTS / f"day5_early_summary{sfx}.md"
    sum_md.write_text("\n".join(md), encoding="utf-8")
    print()
    print("\n".join(md))
    print(f"wrote {RESULTS / f'day5_early_curve{sfx}.csv'}\n      {RESULTS / f'day5_early_per_drawing{sfx}.csv'}\n"
          f"      {sum_md}\n      {png}")


if __name__ == "__main__":
    main()
