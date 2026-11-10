"""Day 7: confidence calibration of the live default model (cnn_28_aug) on Quick, Draw! test and air test.

Reliability (top-1 confidence vs accuracy), ECE / MCE, NLL / Brier, and the game-rule view: accuracy and
coverage of the predictions with p_top1 >= 0.5 (the lock threshold of airdraw/game/rounds.py), 0.7 and 0.9.
Mid-drawing behaviour is NOT recomputed: it is summarized from results/early_guess/per_drawing.csv.

Backend: torch (airdraw.ml.dataset.predict, softmax over the checkpoint's logits; ONNX agrees to 1e-5).
Data: QD test = cache_28.npz split == 2 ("test"), uint8 / 255 like train_cnn.evaluate; air test = the
frozen data/air set through airdraw.ml.dataset.load_air + airdraw.ml.classifier.preprocess (no smoothing). The air set
is only measured, never fitted on. Optional temperature scaling is fitted on the QD VALIDATION split only
(split == 1) and only when QD-test ECE > --temp-if-ece.

Usage: .venv\\Scripts\\python.exe scripts/eval/calibration.py [--model models/cnn_28_aug.pt] [--bins 10]
Outputs: results/calibration/calibration<tag>.csv, results/calibration/calibration_summary<tag>.csv,
         results/calibration/calibration<tag>.md,
         docs/img/reliability<tag>.png   (--tag default "")
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # repo root: scripts/<stage>/<name>.py
sys.path.insert(0, str(ROOT))

from airdraw.ml.classifier import preprocess  # noqa: E402
from airdraw.ml.models import load_model  # noqa: E402
from airdraw.ml.dataset import load_air, predict  # noqa: E402
from airdraw.paths import AIR, DOCS_IMG, MODELS, QUICKDRAW, RESULTS_CALIBRATION, RESULTS_EARLY  # noqa: E402
from airdraw.stats import wilson  # noqa: E402

RESULTS = RESULTS_CALIBRATION  # results/calibration
IMG = DOCS_IMG
THRESHOLDS = (0.5, 0.7, 0.9)


# ---------------------------------------------------------------- metrics
def bin_index(conf: np.ndarray, n_bins: int) -> np.ndarray:
    """Equal-width bins (lo, hi]; confidence 0 goes in bin 0."""
    return np.clip(np.ceil(conf * n_bins).astype(int) - 1, 0, n_bins - 1)


def reliability(conf, correct, n_bins):
    idx = bin_index(conf, n_bins)
    rows = []
    for b in range(n_bins):
        m = idx == b
        n = int(m.sum())
        k = int(correct[m].sum())
        lo, hi = wilson(k, n)
        rows.append({"bin_lo": b / n_bins, "bin_hi": (b + 1) / n_bins, "n": n,
                     "mean_conf": float(conf[m].mean()) if n else float("nan"),
                     "acc": k / n if n else float("nan"), "acc_lo": lo, "acc_hi": hi})
    return rows


def ece_mce(conf, correct, n_bins):
    rows = reliability(conf, correct, n_bins)
    N = len(conf)
    gaps = [(r["n"], abs(r["acc"] - r["mean_conf"])) for r in rows if r["n"]]
    return sum(n / N * g for n, g in gaps), max(g for _, g in gaps)


def ece_check(conf, correct, n_bins):
    """Independent second computation: explicit (lo, hi] masks, no shared helper."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece, mce = 0.0, 0.0
    for i in range(n_bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if i == 0:
            m |= conf == 0
        if m.any():
            g = abs(correct[m].mean() - conf[m].mean())
            ece += m.mean() * g
            mce = max(mce, g)
    return ece, mce


def summarize(name, p, y, n_bins):
    conf, pred = p.max(1), p.argmax(1)
    correct = (pred == y).astype(float)
    ece, mce = ece_mce(conf, correct, n_bins)
    ece2, mce2 = ece_check(conf, correct, n_bins)
    onehot = np.eye(p.shape[1])[y]
    row = {"set": name, "n": len(y), "top1": correct.mean(), "ece": ece, "mce": mce,
           "mean_conf": conf.mean(), "overconf": conf.mean() - correct.mean(),
           "nll": float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None)).mean()),
           "brier": float(((p - onehot) ** 2).sum(1).mean())}
    for t in THRESHOLDS:
        m = conf >= t
        k, n = int(correct[m].sum()), int(m.sum())
        lo, hi = wilson(k, n)
        row[f"cov@{t}"] = n / len(y)
        row[f"acc@{t}"] = k / n if n else float("nan")
        row[f"acc@{t}_lo"], row[f"acc@{t}_hi"] = lo, hi
        row[f"wrong_conf@{t}"] = n - k  # confidently wrong count
    return row, conf, correct, (ece2, mce2)


def softmax_T(p, T):
    lg = np.log(np.clip(p, 1e-30, None)) / T  # log-softmax shifted by a constant: same softmax
    lg -= lg.max(1, keepdims=True)
    e = np.exp(lg)
    return e / e.sum(1, keepdims=True)


def fit_temperature(p_val, y_val):
    """1-D NLL minimization on the QD validation split: coarse grid then golden-section refinement."""
    nll = lambda T: -np.log(np.clip(softmax_T(p_val, T)[np.arange(len(y_val)), y_val], 1e-12, None)).mean()
    grid = np.exp(np.linspace(np.log(0.25), np.log(4.0), 41))
    i = int(np.argmin([nll(T) for T in grid]))
    a, b = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    g = (np.sqrt(5) - 1) / 2
    for _ in range(40):
        c, d = b - g * (b - a), a + g * (b - a)
        if nll(c) < nll(d):
            b = d
        else:
            a = c
    T = (a + b) / 2
    return float(T), float(nll(1.0)), float(nll(T))


# ---------------------------------------------------------------- early-guess CSV summary
def early_summary(path: Path, model: str):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    out = []
    for axis in ("points", "time"):
        rs = [r for r in rows if r["model"] == model and r["set"] == "air" and r["axis"] == axis]
        if not rs:
            continue
        cw = [r for r in rs if r["f_conf_wrong"] not in ("", "nan", "None")]
        f = np.array([float(r["f_conf_wrong"]) for r in cw])
        names = {}
        for r in cw:
            names[r["conf_wrong_name"]] = names.get(r["conf_wrong_name"], 0) + 1
        top = sorted(names.items(), key=lambda kv: -kv[1])[:3]
        out.append({"axis": axis, "n": len(rs), "ever_conf_wrong": len(cw),
                    "median_f": float(np.median(f)) if len(f) else float("nan"),
                    "le10": int((f <= 0.10 + 1e-9).sum()), "ge50": int((f >= 0.50 - 1e-9).sum()),
                    "top_names": ", ".join(f"{k} {v}" for k, v in top)})
    return out


# ---------------------------------------------------------------- plot
def plot(qd_rel, air_rel, qd_conf, air_conf, qd_row, air_row, air_bins, out: Path, model_name="cnn_28_aug"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c_qd, c_air = "#4C72B0", "#DD8452"
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(6.4, 7.0), gridspec_kw={"height_ratios": [3, 1.2]},
                                  sharex=True)
    ax.plot([0, 1], [0, 1], ls="--", color="0.5", lw=1, label="perfect calibration")
    w = qd_rel[0]["bin_hi"] - qd_rel[0]["bin_lo"]
    ctr = [(r["bin_lo"] + r["bin_hi"]) / 2 for r in qd_rel]
    ax.bar(ctr, [r["acc"] if r["n"] else 0 for r in qd_rel], width=w * 0.92, color=c_qd, alpha=0.35,
           edgecolor=c_qd, label=f"Quick, Draw! test accuracy per bin (n={qd_row['n']})")
    qm = [r for r in qd_rel if r["n"]]
    ax.plot([r["mean_conf"] for r in qm], [r["acc"] for r in qm], "o-", color=c_qd, ms=4, lw=1.5,
            label=f"QD test  ECE {qd_row['ece']:.3f}")
    am = [r for r in air_rel if r["n"]]
    x = np.array([r["mean_conf"] for r in am])
    yv = np.array([r["acc"] for r in am])
    err = np.array([[r["acc"] - r["acc_lo"] for r in am], [r["acc_hi"] - r["acc"] for r in am]])
    ax.errorbar(x, yv, yerr=err, fmt="s-", color=c_air, ms=6, lw=1.5, capsize=3,
                label=f"air test ({air_bins} bins, Wilson 95% CI)  ECE {air_row['ece5']:.3f}")
    for r in am:
        hollow = r["n"] < 5
        if hollow:
            ax.plot(r["mean_conf"], r["acc"], "s", color="white", mec=c_air, ms=6, zorder=5)
        ax.annotate(f"n={r['n']}", (r["mean_conf"], r["acc_lo"]), textcoords="offset points",
                    xytext=(0, -11), ha="center", fontsize=8, color=c_air)
    ax.axvline(0.5, color="0.3", lw=0.8, ls=":")
    ax.text(0.505, 0.03, "lock threshold 0.5", fontsize=8, color="0.3")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.03)
    ax.set_ylabel("accuracy")
    ax.set_title(f"Reliability of {model_name} (top-1 confidence)", fontsize=11)
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    ax.grid(alpha=0.25)

    edges = np.linspace(0, 1, len(qd_rel) + 1)
    hq, _ = np.histogram(qd_conf, edges)
    ha, _ = np.histogram(air_conf, edges)
    ax2.bar(edges[:-1] + w * 0.27, hq / hq.sum(), width=w * 0.44, color=c_qd, alpha=0.7, label="QD test")
    ax2.bar(edges[:-1] + w * 0.73, ha / ha.sum(), width=w * 0.44, color=c_air, alpha=0.9, label="air test")
    ax2.set_xlabel("top-1 confidence")
    ax2.set_ylabel("fraction")
    ax2.legend(loc="upper left", fontsize=8, frameon=False)
    ax2.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- main
def f3(v):
    return f"{v:.3f}"


def pct(v):
    return f"{100 * v:.1f}%"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(MODELS / "cnn_28_aug.pt"))
    ap.add_argument("--cache", default=str(QUICKDRAW / "cache_28.npz"))
    ap.add_argument("--air", default=str(AIR), help="frozen air TEST set (measured only)")
    ap.add_argument("--early-csv", default=str(RESULTS_EARLY / "per_drawing.csv"))
    ap.add_argument("--tag", default="", help="appended to every output stem (calibration<tag>.csv, ..., reliability<tag>.png)")
    ap.add_argument("--bins", type=int, default=10)
    ap.add_argument("--air-bins", type=int, default=5, help="coarser bins for the small air set (plot + ECE5)")
    ap.add_argument("--temp-if-ece", type=float, default=0.03, help="fit temperature only if QD-test ECE > this")
    args = ap.parse_args()
    t0 = time.perf_counter()

    model, class_names, ckpt = load_model(args.model)
    model_name = Path(args.model).stem
    size = ckpt.get("size", 28)
    print(f"model {args.model} (torch backend)  size {size}  classes {len(class_names)}")

    z = np.load(args.cache)
    split_names = [str(s) for s in z["split_names"]]
    s_test, s_val = split_names.index("test"), split_names.index("val")
    split = z["split"]
    x_qd = z["images"][split == s_test].astype(np.float32) / 255.0
    y_qd = z["labels"][split == s_test].astype(np.int64)
    p_qd = predict(model, x_qd)

    recs = load_air(Path(args.air), class_names)
    cidx = {c: i for i, c in enumerate(class_names)}
    x_air = np.stack([preprocess(r["drawing"], size) for r in recs])
    y_air = np.array([cidx[r["word"]] for r in recs])
    p_air = predict(model, x_air)
    print(f"forward passes done in {time.perf_counter() - t0:.1f}s")

    sets = {"qd_test": (p_qd, y_qd), "air_test": (p_air, y_air)}
    summ, per_bin, curves = [], [], {}
    for name, (p, y) in sets.items():
        row, conf, correct, (e2, m2) = summarize(name, p, y, args.bins)
        row["ece5"], _ = ece_mce(conf, correct, args.air_bins)
        print(f"{name}: n {row['n']} top1 {pct(row['top1'])} ECE {row['ece']:.5f} (check {e2:.5f}) "
              f"MCE {row['mce']:.5f} (check {m2:.5f}) mean conf {row['mean_conf']:.4f}")
        assert abs(row["ece"] - e2) < 1e-9 and abs(row["mce"] - m2) < 1e-9, "ECE checks disagree"
        summ.append(row)
        curves[name] = (conf, correct)
        for r in reliability(conf, correct, args.bins):
            per_bin.append({"set": name, "n_bins": args.bins, **r})
        if name == "air_test":
            for r in reliability(conf, correct, args.air_bins):
                per_bin.append({"set": name, "n_bins": args.air_bins, **r})

    # sanity checks against earlier days
    qd_top1, air_k = summ[0]["top1"], int(round(summ[1]["top1"] * summ[1]["n"]))
    print(f"sanity: QD test top-1 {pct(qd_top1)} (Day 4 metrics: 93.0%), air test {air_k}/{summ[1]['n']} "
          f"(expected 86/90)")

    # optional temperature scaling (fitted on QD VAL only)
    temp = None
    if summ[0]["ece"] > args.temp_if_ece:
        x_val = z["images"][split == s_val].astype(np.float32) / 255.0
        y_val = z["labels"][split == s_val].astype(np.int64)
        T, nll1, nllT = fit_temperature(predict(model, x_val), y_val)
        temp = {"T": T, "val_nll_T1": nll1, "val_nll_T": nllT}
        print(f"temperature T = {T:.4f} on QD val (NLL {nll1:.4f} -> {nllT:.4f})")
        for name, (p, y) in sets.items():
            row, conf, correct, _ = summarize(f"{name}_T{T:.2f}", softmax_T(p, T), y, args.bins)
            row["ece5"], _ = ece_mce(conf, correct, args.air_bins)
            summ.append(row)
    else:
        print(f"QD-test ECE {summ[0]['ece']:.4f} <= {args.temp_if_ece}: temperature scaling skipped")

    early = early_summary(Path(args.early_csv), model_name) if Path(args.early_csv).exists() else []
    if not early:
        print(f"note: no rows for model '{model_name}' in {args.early_csv}: mid-drawing section skipped")

    # ---- outputs
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / f"calibration{args.tag}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_bin[0]))
        w.writeheader()
        for r in per_bin:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
    with open(RESULTS / f"calibration_summary{args.tag}.csv", "w", newline="", encoding="utf-8") as f:
        keys = ["set", "n", "top1", "ece", "ece5", "mce", "mean_conf", "overconf", "nll", "brier"]
        keys += [k for k in summ[0] if "@" in k]
        w = csv.DictWriter(f, fieldnames=keys + ["temperature"])
        w.writeheader()
        for r in summ:
            out = {k: (round(r[k], 5) if isinstance(r[k], float) else r[k]) for k in keys}
            out["temperature"] = round(temp["T"], 4) if temp and "_T" in r["set"] else 1.0
            w.writerow(out)

    md = [f"## Day 7: confidence calibration of `{model_name}` (torch backend)", "",
          f"Top-1 confidence, {args.bins} equal-width bins; air ECE also with {args.air_bins} bins (n = 90 "
          "is small). Overconf = mean conf - accuracy (positive = overconfident).", "",
          f"| set | n | top-1 | ECE ({args.bins} bins) | ECE ({args.air_bins} bins) | MCE | mean conf | "
          "overconf | NLL | Brier |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in summ:
        md.append(f"| {r['set']} | {r['n']} | {pct(r['top1'])} | {f3(r['ece'])} | {f3(r['ece5'])} | "
                  f"{f3(r['mce'])} | {f3(r['mean_conf'])} | {r['overconf']:+.3f} | {f3(r['nll'])} | "
                  f"{f3(r['brier'])} |")
    md += ["", "**Game rule view (single classification, full drawing):** accuracy of the guesses the AI "
           "would be allowed to make (p_top1 >= t), coverage = share of drawings with p_top1 >= t, "
           "confidently wrong = count of wrong guesses above t. Wilson 95% CI.", "",
           "| set | t | coverage | selective acc [95% CI] | confidently wrong |", "|---|---|---|---|---|"]
    for r in summ:
        for t in THRESHOLDS:
            md.append(f"| {r['set']} | {t} | {pct(r[f'cov@{t}'])} | {pct(r[f'acc@{t}'])} "
                      f"[{pct(r[f'acc@{t}_lo'])}, {pct(r[f'acc@{t}_hi'])}] | {r[f'wrong_conf@{t}']} |")
    md += ["", f"**Reliability bins** ({args.bins} bins; empty bins omitted):", "",
           "| set | bin | n | mean conf | acc [95% CI] |", "|---|---|---|---|---|"]
    for r in per_bin:
        if r["n"]:
            md.append(f"| {r['set']} ({r['n_bins']}b) | {r['bin_lo']:.1f}-{r['bin_hi']:.1f} | {r['n']} | "
                      f"{f3(r['mean_conf'])} | {pct(r['acc'])} [{pct(r['acc_lo'])}, {pct(r['acc_hi'])}] |")
    md.append("")
    if temp:
        md.append(f"Temperature scaling: T = {temp['T']:.3f} fitted on QD validation only "
                  f"(val NLL {temp['val_nll_T1']:.4f} -> {temp['val_nll_T']:.4f}); rows `*_T...` above.")
    else:
        md.append(f"Temperature scaling skipped: QD-test ECE {f3(summ[0]['ece'])} <= {args.temp_if_ece}.")
    if early:
        md += ["", "**Mid-drawing (from `results/early_guess/per_drawing.csv`, not recomputed):** prefixes at "
               "5% steps; confidently wrong = top-1 wrong with p >= 0.5 at some prefix; f = first such prefix.", "",
               "| axis | drawings | ever confidently wrong | median first f | at f <= 10% | at f >= 50% | "
               "most common wrong names |", "|---|---|---|---|---|---|---|"]
        for e in early:
            md.append(f"| {e['axis']} | {e['n']} | {e['ever_conf_wrong']} | {pct(e['median_f'])} | {e['le10']} | "
                      f"{e['ge50']} | {e['top_names']} |")
    (RESULTS / f"calibration{args.tag}.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    air_row = dict(summ[1])
    air_rel = [r for r in per_bin if r["set"] == "air_test" and r["n_bins"] == args.air_bins]
    qd_rel = [r for r in per_bin if r["set"] == "qd_test"]
    plot(qd_rel, air_rel, curves["qd_test"][0], curves["air_test"][0], summ[0], air_row, args.air_bins,
         IMG / f"reliability{args.tag}.png", model_name)
    print("\n".join(md))
    print(f"\nwrote results/calibration/calibration{args.tag}*.{{csv,md}}, docs/img/reliability{args.tag}.png  "
          f"(total {time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
