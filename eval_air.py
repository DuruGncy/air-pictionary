"""Day 4: air-vs-screen accuracy gap, and offline path smoothing.

Evaluates one CNN checkpoint on
  * the Quick, Draw! TEST split (cache npz, split == 2): the "screen" baseline,
  * the air DEV set  (data/air_rounds: live-round drawings, truncated at the AI lock, player adapted
    to the live guesses -> biased, used ONLY to choose a filter),
  * the air TEST set (data/air: frozen, never trained or tuned on -> report only),
under a list of smoothing presets. Filters run on the RAW camera-pixel strokes before the
training-identical preprocessing `airdraw.classifier.preprocess` (prepare("air") -> rasterize -> uint8).

Selection protocol (--select-on dev, default): the best preset is chosen on the DEV set by mean
probability of the true class (ties: top-1, then preset order), BEFORE looking at the test numbers.
The test set is only reported. Intervals are 95% Wilson score intervals (n is tiny).

Usage:
  .venv\\Scripts\\python.exe eval_air.py [--model models/cnn_28.pt] [--filters none oe_display ...]
      [--air data/air] [--air-dev data/air_rounds] [--select-on dev|none] [--tag TAG]
Outputs: results/day4_air_eval_<tag>.csv (per drawing), results/day4_air_summary_<tag>.{csv,md}
"""
from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch

from airdraw.classifier import preprocess
from airdraw.filters import smooth_strokes
from airdraw.models import load_model
from airdraw.seq import encode
from airdraw.strokes import load_ndjson, prepare

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

# name -> (method, params). Units: one_euro in Hz / camera px per s; moving_average window in points;
# gaussian sigma in ms of real t (one camera frame ~64 ms at 15.6 fps).
PRESETS: dict[str, tuple[str, dict]] = {
    "none": ("none", {}),
    "oe_display": ("one_euro", {"min_cutoff": 1.0, "beta": 0.05}),   # live display defaults (day1_draw.py)
    "oe_strong": ("one_euro", {"min_cutoff": 0.5, "beta": 0.01}),
    "oe_xstrong": ("one_euro", {"min_cutoff": 0.2, "beta": 0.0}),
    "ma3": ("moving_average", {"window": 3}),
    "ma5": ("moving_average", {"window": 5}),
    "ma9": ("moving_average", {"window": 9}),
    "gauss64": ("gaussian", {"sigma_ms": 64}),
    "gauss128": ("gaussian", {"sigma_ms": 128}),
    "gauss256": ("gaussian", {"sigma_ms": 256}),
}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def load_air(folder: Path, class_names: list[str]) -> list[dict]:
    """All records of all *.ndjson in `folder` (a file may hold several records, e.g. repeated round targets)."""
    out = []
    for f in sorted(folder.glob("*.ndjson")):
        recs = load_ndjson(f)
        for i, r in enumerate(recs):
            if r["word"] not in class_names:
                print(f"  skip {f.name}#{i}: word {r['word']!r} not a model class")
                continue
            name = f.name if len(recs) == 1 else f"{f.name}#{i}"
            out.append({"file": name, "word": r["word"], "drawing": r["drawing"]})
    return out


@torch.inference_mode()
def predict(model, x: np.ndarray, bs: int = 1024) -> np.ndarray:
    """(N, H, W) float32 in [0, 1] -> softmax probs (N, C)."""
    probs = []
    for i in range(0, len(x), bs):
        lg = model(torch.from_numpy(x[i:i + bs]).unsqueeze(1))
        probs.append(torch.softmax(lg, dim=1).numpy())
    return np.concatenate(probs)


@torch.inference_mode()
def predict_seq(model, drawings, max_len) -> np.ndarray:
    """Day 5 GRU: list of RAW air drawings -> softmax probs (N, C), same path as LiveClassifier (batch 1)."""
    probs = []
    for d in drawings:
        x = encode(prepare(d, "air"), max_len=max_len)
        if len(x) == 0:  # no points: uniform (cannot happen for saved drawings)
            probs.append(np.full(model.arch["num_classes"], 1.0 / model.arch["num_classes"], np.float32))
            continue
        probs.append(torch.softmax(model(torch.from_numpy(x)[None]), dim=1)[0].numpy())
    return np.stack(probs)


@torch.inference_mode()
def eval_qd_test_seq(model, cache: Path, max_len) -> dict:
    """Day 5 GRU: QD test split from strokes_test_<cache>.npz (verified 1:1 with the raster cache by train_rnn.py)."""
    from airdraw.augment import StrokeStore
    from build_dataset import stroke_cache_path
    store, z = StrokeStore.load(stroke_cache_path(cache, "test"))
    rc = np.load(cache)
    assert np.array_equal(z["cache_index"], np.where(rc["split"] == 2)[0]), "stroke cache != raster test split"
    y = z["labels"].astype(np.int64)
    seqs = [encode(store.get(i), max_len=max_len) for i in range(len(store))]
    lens = np.array([len(q) for q in seqs])
    p = np.zeros((len(y), model.arch["num_classes"]), np.float32)
    order = np.argsort(lens, kind="stable")
    for i in range(0, len(order), 1024):
        idx = order[i:i + 1024]
        L = lens[idx]
        x = np.zeros((len(idx), L.max(), seqs[0].shape[1]), np.float32)
        for k, j in enumerate(idx):
            x[k, :L[k]] = seqs[j]
        p[idx] = torch.softmax(model(torch.from_numpy(x), torch.from_numpy(L)), dim=1).numpy()
    rank = (p > p[np.arange(len(y)), y][:, None]).sum(1)
    return {"n": len(y), "top1_k": int((rank == 0).sum()), "top3_k": int((rank < 3).sum()),
            "p_true": float(p[np.arange(len(y)), y].mean())}


def eval_qd_test(model, cache: Path) -> dict:
    """Same as train_cnn.evaluate on the test split (uint8 / 255, top-k on logits == top-k on softmax)."""
    z = np.load(cache)
    split = z["split"]
    x = z["images"][split == 2].astype(np.float32) / 255.0
    y = z["labels"][split == 2].astype(np.int64)
    p = predict(model, x)
    rank = (p > p[np.arange(len(y)), y][:, None]).sum(1)  # 0 = top-1
    return {"n": len(y), "top1_k": int((rank == 0).sum()), "top3_k": int((rank < 3).sum()),
            "p_true": float(p[np.arange(len(y)), y].mean())}


def eval_air_set(model, recs, size, class_names, preset_names, set_name, seq_max_len=None):
    rows, imgs_none = [], None
    cidx = {c: i for i, c in enumerate(class_names)}
    for fname in preset_names:
        method, params = PRESETS[fname]
        imgs = np.stack([preprocess(smooth_strokes(r["drawing"], method, **params), size) for r in recs])
        if seq_max_len is None:
            p = predict(model, imgs)
        else:  # GRU: the rasters above are only used for the raster-MAD column
            p = predict_seq(model, [smooth_strokes(r["drawing"], method, **params) for r in recs], seq_max_len)
        if fname == "none":
            imgs_none, pred_none = imgs, p.argmax(1)
        for i, r in enumerate(recs):
            yi = cidx[r["word"]]
            order = np.argsort(-p[i], kind="stable")
            rank = int(np.where(order == yi)[0][0])
            row = {"set": set_name, "file": r["file"], "word": r["word"], "filter": fname,
                   "top1": int(rank == 0), "top3": int(rank < 3), "p_true": round(float(p[i, yi]), 5),
                   "rank_true": rank + 1}
            for k in range(3):
                row[f"top{k + 1}_name"] = class_names[order[k]]
                row[f"top{k + 1}_p"] = round(float(p[i, order[k]]), 5)
            if imgs_none is not None:
                row["pred_changed_vs_none"] = int(order[0] != pred_none[i])
                row["raster_mad_vs_none"] = round(float(np.abs(imgs[i] - imgs_none[i]).mean()), 5)
            rows.append(row)
    return rows


def summarize(rows, set_name, fname, qd_top1):
    rs = [r for r in rows if r["set"] == set_name and r["filter"] == fname]
    n = len(rs)
    k1, k3 = sum(r["top1"] for r in rs), sum(r["top3"] for r in rs)
    lo1, hi1 = wilson(k1, n)
    lo3, hi3 = wilson(k3, n)
    return {"set": set_name, "filter": fname, "n": n, "top1": k1 / n, "top1_lo": lo1, "top1_hi": hi1,
            "top3": k3 / n, "top3_lo": lo3, "top3_hi": hi3,
            "mean_p_true": float(np.mean([r["p_true"] for r in rs])),
            "gap_pp": 100 * (qd_top1 - k1 / n),
            "changed_vs_none": sum(r.get("pred_changed_vs_none", 0) for r in rs),
            "raster_mad_vs_none": float(np.mean([r.get("raster_mad_vs_none", 0.0) for r in rs]))}


def pct(v):
    return f"{100 * v:.1f}%"


def md_table(summ, title):
    lines = [f"**{title}**", "",
             "| Filter | n | Top-1 [95% CI] | Top-3 [95% CI] | Mean p(true) | Gap QD-air top-1 (pp) "
             "| Top-1 pred changed vs none | Raster MAD vs none |",
             "|---|---|---|---|---|---|---|---|"]
    for s in summ:
        mark = " (selected on dev)" if s.get("selected") else ""
        lines.append(f"| {s['filter']}{mark} | {s['n']} | {pct(s['top1'])} [{pct(s['top1_lo'])}, {pct(s['top1_hi'])}] "
                     f"| {pct(s['top3'])} [{pct(s['top3_lo'])}, {pct(s['top3_hi'])}] | {s['mean_p_true']:.3f} "
                     f"| {s['gap_pp']:+.1f} | {s['changed_vs_none']}/{s['n']} | {s['raster_mad_vs_none']:.4f} |")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(ROOT / "models" / "cnn_28.pt"))
    ap.add_argument("--cache", default=None, help="QD cache npz (default data/quickdraw/cache_<size>.npz)")
    ap.add_argument("--air", default=str(ROOT / "data" / "air"), help="frozen air TEST set folder")
    ap.add_argument("--air-dev", default=str(ROOT / "data" / "air_rounds"), help="air DEV set folder")
    ap.add_argument("--filters", nargs="+", default=list(PRESETS), help=f"presets: {', '.join(PRESETS)}")
    ap.add_argument("--select-on", choices=["dev", "none"], default="dev")
    ap.add_argument("--tag", default=None, help="output suffix (default: model file stem)")
    args = ap.parse_args()

    bad = [f for f in args.filters if f not in PRESETS]
    if bad:
        ap.error(f"unknown presets {bad}; known: {list(PRESETS)}")
    filters = ["none"] + [f for f in args.filters if f != "none"]  # 'none' always first: the reference
    tag = args.tag or Path(args.model).stem
    RESULTS.mkdir(exist_ok=True)

    model, class_names, ckpt = load_model(args.model)
    arch = ckpt["arch"]["name"]
    seq_max_len = ckpt["seq"]["max_len"] if arch == "DoodleGRU" else None
    size = ckpt.get("size", 28)  # GRU: 28 = the raster cache that defines the split (and the MAD column)
    cache = Path(args.cache) if args.cache else ROOT / "data" / "quickdraw" / f"cache_{size}.npz"
    print(f"model {args.model}  size {size}  classes {len(class_names)}  tag {tag}")

    t = time.perf_counter()
    qd = eval_qd_test(model, cache) if seq_max_len is None else eval_qd_test_seq(model, cache, seq_max_len)
    qd_top1 = qd["top1_k"] / qd["n"]
    print(f"QD test: n {qd['n']}  top-1 {pct(qd_top1)}  top-3 {pct(qd['top3_k'] / qd['n'])}  "
          f"mean p(true) {qd['p_true']:.3f}  ({time.perf_counter() - t:.1f}s)")

    sets = []
    if args.air_dev and Path(args.air_dev).is_dir():
        sets.append(("air_dev", load_air(Path(args.air_dev), class_names)))
    if args.air and Path(args.air).is_dir():
        sets.append(("air_test", load_air(Path(args.air), class_names)))
    rows = []
    for set_name, recs in sets:
        t = time.perf_counter()
        rows += eval_air_set(model, recs, size, class_names, filters, set_name, seq_max_len)
        print(f"{set_name}: {len(recs)} drawings x {len(filters)} filters ({time.perf_counter() - t:.1f}s)")

    summ = {s: [summarize(rows, s, f, qd_top1) for f in filters] for s, _ in sets}

    selected = None
    if args.select_on == "dev" and summ.get("air_dev"):
        # max mean p_true, then top-1; stable over preset order so 'none' wins exact ties.
        best = max(range(len(filters)), key=lambda i: (round(summ["air_dev"][i]["mean_p_true"], 6),
                                                       summ["air_dev"][i]["top1"], -i))
        selected = filters[best]
        for s in summ.values():
            for r in s:
                r["selected"] = r["filter"] == selected

    # ---- outputs
    per_path = RESULTS / f"day4_air_eval_{tag}.csv"
    if rows:
        keys = list(rows[0])
        with open(per_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)

    qd_row = {"set": "qd_test", "filter": "-", "n": qd["n"], "top1": qd_top1,
              "top1_lo": wilson(qd["top1_k"], qd["n"])[0], "top1_hi": wilson(qd["top1_k"], qd["n"])[1],
              "top3": qd["top3_k"] / qd["n"], "top3_lo": wilson(qd["top3_k"], qd["n"])[0],
              "top3_hi": wilson(qd["top3_k"], qd["n"])[1], "mean_p_true": qd["p_true"], "gap_pp": 0.0,
              "changed_vs_none": "", "raster_mad_vs_none": "", "selected": ""}
    flat = [qd_row] + [r for s in summ.values() for r in s]
    sum_csv = RESULTS / f"day4_air_summary_{tag}.csv"
    with open(sum_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(qd_row))
        w.writeheader()
        for r in flat:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})

    md = [f"## Day 4 air eval: `{Path(args.model).name}` (tag `{tag}`)", "",
          f"Quick, Draw! test split: n = {qd['n']}, top-1 {pct(qd_top1)} "
          f"[{pct(qd_row['top1_lo'])}, {pct(qd_row['top1_hi'])}], top-3 {pct(qd_row['top3'])}, "
          f"mean p(true) {qd['p_true']:.3f}.", "",
          "Gap = QD test top-1 minus air top-1, in percentage points. CIs: 95% Wilson. "
          "'Raster MAD vs none' = mean absolute pixel difference of the 28x28 input vs the unfiltered input.", ""]
    if selected:
        md += [f"**Selection protocol:** filter chosen on the DEV set (`air_rounds`) by mean p(true), ties by top-1: "
               f"**{selected}**. The TEST set (`data/air`) was NOT used to choose; its rows are report-only.", ""]
    for s, title in (("air_dev", "Air DEV set (data/air_rounds; truncated, biased; used for selection)"),
                     ("air_test", "Air TEST set (data/air; frozen; report only)")):
        if s in summ:
            md += md_table(summ[s], title) + [""]
    sum_md = RESULTS / f"day4_air_summary_{tag}.md"
    sum_md.write_text("\n".join(md), encoding="utf-8")

    print()
    print("\n".join(md))
    if selected:
        test_sel = next(r for r in summ.get("air_test", []) if r["filter"] == selected) if "air_test" in summ else None
        print(f"\n>>> DEV-selected filter: {selected}  (chosen on air_rounds only; test set used for reporting)")
        if test_sel:
            print(f">>> TEST with {selected}: top-1 {pct(test_sel['top1'])} "
                  f"[{pct(test_sel['top1_lo'])}, {pct(test_sel['top1_hi'])}], gap {test_sel['gap_pp']:+.1f} pp")
    print(f"\nwrote {per_path}\n      {sum_csv}\n      {sum_md}")


if __name__ == "__main__":
    main()
