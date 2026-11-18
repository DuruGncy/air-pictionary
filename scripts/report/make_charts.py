"""README charts from existing results/<topic>/*.csv only (no inference). Writes docs/img/*.png.

Writes air_vs_screen.png, early_guess.png, latency.png, onnx.png (reliability.png comes from
scripts/eval/calibration.py).
"""
import csv
import glob
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]  # repo root: scripts/<stage>/<name>.py
sys.path.insert(0, str(ROOT))

from airdraw.paths import DOCS_IMG, RESULTS  # noqa: E402

RES = RESULTS
OUT = DOCS_IMG
OUT.mkdir(parents=True, exist_ok=True)

# Okabe-Ito, one colour per model everywhere.
COL = {"cnn_28": "#0072B2", "cnn_28_aug": "#56B4E9", "rnn_seq": "#D55E00", "rnn_seq_aug": "#E69F00"}
LAB = {"cnn_28": "CNN", "cnn_28_aug": "CNN + aug", "rnn_seq": "GRU", "rnn_seq_aug": "GRU + aug"}
BEFORE, AFTER = "#999999", "#009E73"
plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150, "figure.facecolor": "white", "axes.facecolor": "white",
                     "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True})


def rows(name):
    with open(RES / name, newline="") as f:
        return list(csv.DictReader(f))


def footer(fig, src):
    fig.text(0.99, -0.01, "source: " + src, ha="right", va="top", fontsize=7, color="#777777")


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


# ---------------------------------------------------------------- 1. air vs screen
def chart_air():
    models = list(COL)
    d = {}
    for m in models:
        r = rows(f"air_eval/summary_{m}.csv")
        qd = next(x for x in r if x["set"] == "qd_test")
        air = next(x for x in r if x["set"] == "air_test" and x["filter"] == "none")
        d[m] = {k: tuple(float(x[c]) * 100 for c in ("top1", "top1_lo", "top1_hi")) for k, x in (("qd", qd), ("air", air))}
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(models)); w = 0.38
    for j, key in enumerate(("qd", "air")):
        hatch = "" if key == "qd" else "//"
        v = np.array([d[m][key][0] for m in models])
        lo = v - np.array([d[m][key][1] for m in models]); hi = np.array([d[m][key][2] for m in models]) - v
        bars = ax.bar(x + (j - .5) * w, v, w, color=[COL[m] for m in models], hatch=hatch,
                      edgecolor="white" if not hatch else "#333", linewidth=0.8, yerr=[lo, hi], capsize=3, error_kw={"lw": 1.2})
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, 5, f"{val:.1f}", ha="center", color="white", fontsize=9, fontweight="bold",
                    bbox={"boxstyle": "round,pad=0.1", "fc": "#00000055", "ec": "none"})
    ax.set_xticks(x); ax.set_xticklabels([LAB[m] for m in models])
    ax.set_ylim(0, 122); ax.set_ylabel("Top-1 accuracy (%)")
    ax.set_title("The CNN shows no air gap; the GRU loses ~24 pp")
    ax.legend(handles=[Patch(fc="#bbbbbb", ec="white", label="Quick, Draw! test (n=30000)"),
                       Patch(fc="#bbbbbb", ec="#333", hatch="//", label="Air test (n=90, hatched)")],
              loc="upper center", ncol=2, fontsize=9, framealpha=0.95)
    footer(fig, "results/air_eval/summary_*.csv, filter=none, Wilson 95% CI")
    save(fig, "air_vs_screen.png")
    print("\n[air_vs_screen] top1 % (lo-hi)")
    for m in models:
        print(f"  {LAB[m]:10s} QD {d[m]['qd'][0]:.1f} ({d[m]['qd'][1]:.1f}-{d[m]['qd'][2]:.1f})  "
              f"air {d[m]['air'][0]:.1f} ({d[m]['air'][1]:.1f}-{d[m]['air'][2]:.1f})  gap {d[m]['qd'][0]-d[m]['air'][0]:+.1f} pp")


# ---------------------------------------------------------------- 2. early guess
def chart_early():
    r = [x for x in rows("early_guess/curve.csv") if x["axis"] == "points"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.5), sharey=True)
    for ax, st, ttl in zip(axes, ("air", "qd"), ("Air test (n=90)", "Quick, Draw! reference (n=1500)")):
        for m in ("cnn_28_aug", "rnn_seq_aug"):
            pts = sorted((x for x in r if x["model"] == m and x["set"] == st), key=lambda x: float(x["fraction"]))
            f = np.array([float(p["fraction"]) * 100 for p in pts])
            y = np.array([float(p["top1"]) * 100 for p in pts])
            ax.fill_between(f, [float(p["top1_lo"]) * 100 for p in pts], [float(p["top1_hi"]) * 100 for p in pts],
                            color=COL[m], alpha=0.18, lw=0)
            ax.plot(f, y, color=COL[m], lw=2, marker="o", ms=3, label=LAB[m])
        ax.set_title(ttl, fontsize=10.5); ax.set_xlabel("Drawing shown (% of points)")
        ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    axes[0].set_ylabel("Top-1 accuracy (%)"); axes[0].legend(loc="upper left", fontsize=9)
    fig.suptitle("The stroke model does not guess earlier than the CNN", fontweight="bold", fontsize=13)
    fig.tight_layout()
    footer(fig, "results/early_guess/curve.csv, axis=points, Wilson 95% band")
    save(fig, "early_guess.png")
    print("\n[early_guess] top1 % at 25/50/75/100")
    for st in ("air", "qd"):
        for m in ("cnn_28_aug", "rnn_seq_aug"):
            vals = []
            for fr in (0.25, 0.5, 0.75, 1.0):
                x = next(p for p in r if p["model"] == m and p["set"] == st and abs(float(p["fraction"]) - fr) < 1e-6)
                vals.append(f"{float(x['top1'])*100:.1f}")
            print(f"  {st:3s} {LAB[m]:10s}", " / ".join(vals))


# ---------------------------------------------------------------- 3. latency
def live(path):
    by = {}
    with open(path, newline="") as f:
        for x in csv.DictReader(f):
            by.setdefault(x["stage"], []).append(float(x["ms"]))
    out = {}
    for s, v in by.items():  # same logic as StageTimer.summary
        a = np.array(v[30:] or v)
        out[s] = (float(np.median(a)), float(np.percentile(a, 95)))
    return out


def chart_latency():
    base = "live/latency_debounce3_hyst_mjpg_fps30_threaded_cls_"
    # [0-9]*: the run stamp must follow the backend directly, so later runs with more tag parts
    # (_voice_*, _twoscreen, _call, _t95 ...) never match these two Day 6 runs.
    fa = glob.glob(str(RES / (base + "cnn_28_aug_torch_refprep_[0-9]*.csv")))
    fd = glob.glob(str(RES / (base + "threads1_cnn_28_aug_onnx_[0-9]*.csv")))
    assert len(fa) == 1 and len(fd) == 1, (fa, fd)
    A, D = live(fa[0]), live(fd[0])
    stages = ["hand_tracking", "preprocess", "cnn", "render", "busy"]
    names = ["Hand\ntracking", "Preprocess", "CNN", "Render", "Busy\n(frame total)"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 4.5), gridspec_kw={"width_ratios": [1.6, 1]})
    x = np.arange(len(stages)); w = 0.38
    for j, (S, lab, c) in enumerate(((A, "Before: torch + old preprocess", BEFORE),
                                     (D, "After: ONNX, 1 thread, new preprocess", AFTER))):
        med = np.array([S[s][0] for s in stages]); p95 = np.array([S[s][1] for s in stages])
        bars = a1.bar(x + (j - .5) * w, med, w, color=c, label=lab)
        a1.errorbar(x + (j - .5) * w, med, yerr=[np.zeros(len(x)), p95 - med], fmt="none", ecolor="#222", capsize=2.5, lw=1)
        for b, v, p in zip(bars, med, p95):
            a1.text(b.get_x() + b.get_width() / 2, p + 0.8, f"{v:.1f}", ha="center", fontsize=7.5)
    a1.set_xticks(x); a1.set_xticklabels(names, fontsize=8)
    a1.set_ylabel("Time per frame (ms)"); a1.set_title("Live run, per stage", fontsize=11)
    a1.set_ylim(0, 62); a1.legend(fontsize=7.5, loc="upper left", framealpha=0.95)
    a1.text(0.30, 0.66, "bar = median\nwhisker = p95", transform=a1.transAxes, ha="left", fontsize=8, color="#444")
    e = [x for x in rows("latency/latency_bench.csv") if x["section"] == "C_end_to_end" and x["bucket"] == "all"]
    pick = [("1 ", "Day 3\nbaseline", BEFORE), ("2 ", "New\npreproc.", "#88CCB0"), ("3 ", "ONNX\nonly", "#88CCB0"), ("4 ", "Both\n(final)", AFTER)]
    meds, p95s, labs, cols = [], [], [], []
    for pre, lab, c in pick:
        r = next(x for x in e if x["variant"].startswith(pre))
        meds.append(float(r["median_ms"])); p95s.append(float(r["p95_ms"])); labs.append(lab); cols.append(c)
    xx = np.arange(len(pick))
    a2.bar(xx - .2, meds, .4, color=cols)
    a2.bar(xx + .2, p95s, .4, color=cols, hatch="//", edgecolor="white")
    for i, (m, p) in enumerate(zip(meds, p95s)):
        a2.text(i - .2, m + .1, f"{m:.2f}", ha="center", fontsize=6.5); a2.text(i + .2, p + .1, f"{p:.2f}", ha="center", fontsize=6.5)
    a2.set_xticks(xx); a2.set_xticklabels(labs, fontsize=7.5); a2.set_ylim(0, 9)
    a2.set_ylabel("classify() time (ms)"); a2.set_title("Offline classify()", fontsize=11)
    a2.legend(handles=[Patch(fc="#bbb", label="median"), Patch(fc="#bbb", hatch="//", ec="white", label="p95")],
              fontsize=8, loc="upper right")
    fig.suptitle(f"Live busy p95 {A['busy'][1]:.1f} -> {D['busy'][1]:.1f} ms; classify() {meds[0]/meds[3]:.1f}x faster", fontweight="bold", fontsize=12.5)
    fig.tight_layout()
    footer(fig, "results/live/latency_* (live runs a, d), results/latency/latency_bench.csv")
    save(fig, "latency.png")
    print("\n[latency live] median / p95 ms   (a) torch+ref  ->  (d) onnx t1 new")
    for s in stages:
        print(f"  {s:14s} {A[s][0]:5.1f} / {A[s][1]:5.1f}  ->  {D[s][0]:5.1f} / {D[s][1]:5.1f}")
    print("[latency offline end-to-end, all] median/p95:",
          "; ".join(f"{l.replace(chr(10), ' ')} {m:.2f}/{p:.2f}" for l, m, p in zip(labs, meds, p95s)))


# ---------------------------------------------------------------- 4. onnx
def chart_onnx():
    var = [("torch", "torch (.pt)", "Torch fp32"), ("onnx", "onnx fp32", "ONNX fp32"),
           ("onnx-int8", "onnx int8 static QDQ", "ONNX int8 static"), ("onnx-int8dyn", "onnx int8 dynamic", "ONNX int8 dynamic")]
    fw = {x["variant"]: float(x["median_ms"]) for x in rows("latency/latency_bench.csv")
          if x["section"] == "B_forward" and x["threads"] == "1" and x["bucket"] == "all"}
    sz = {x["variant"]: float(x["size_kb"]) for x in rows("latency/onnx_export.csv")}
    labs = [v[2] for v in var]; t = [fw[v[0]] for v in var]; s = [sz[v[1]] for v in var]
    cols = [BEFORE, AFTER, "#56B4E9", "#CC79A7"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 4.5), sharey=True)
    y = np.arange(len(var))[::-1]
    a1.barh(y, t, color=cols)
    for yi, v in zip(y, t):
        a1.text(v + .1, yi, f"{v:.2f}", va="center", fontsize=9)
    a1.set_xlim(0, 7.6); a1.set_xlabel("Forward pass, median (ms, 1 thread)"); a1.set_title("Speed", fontsize=11)
    a2.barh(y, s, color=cols)
    for yi, v in zip(y, s):
        a2.text(v + 8, yi, f"{v:.0f}", va="center", fontsize=9)
    a2.set_xlim(0, 620); a2.set_xlabel("File size (KB)"); a2.set_title("Size", fontsize=11)
    a1.set_yticks(y); a1.set_yticklabels(labs)
    fig.suptitle("ONNX fp32 is 4.6x faster; int8 is 3.6x smaller but not faster", fontweight="bold", fontsize=12)
    fig.tight_layout()
    footer(fig, "results/latency/latency_bench.csv, onnx_export.csv")
    save(fig, "onnx.png")
    print("\n[onnx] forward ms (1 thread) / size KB")
    for l, a, b in zip(labs, t, s):
        print(f"  {l:18s} {a:.3f} / {b:.1f}")
    print(f"  torch/onnx speedup {t[0]/t[1]:.2f}x; fp32/int8 size {s[1]/s[2]:.2f}x; dyn/fp32 {t[3]/t[1]:.1f}x slower")


# ---------------------------------------------------------------- 5. learning curve
def chart_learning_curve():
    r = sorted(rows("training/learning_curve.csv"), key=lambda x: float(x["train_per_class"]))
    n = np.array([float(x["train_per_class"]) for x in r])
    qd = np.array([float(x["qd_test_top1"]) * 100 for x in r])
    air = np.array([float(x["air_top1"]) * 100 for x in r])
    lo = np.array([float(x["air_top1_lo"]) * 100 for x in r]); hi = np.array([float(x["air_top1_hi"]) * 100 for x in r])
    c_qd, c_air = COL["cnn_28"], COL["rnn_seq"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.axhline(100 / 30, color="#777777", ls="--", lw=1)
    ax.text(5.2, 100 / 30 + 1.5, "chance (1/30 = 3.3%)", fontsize=8.5, color="#555555", va="bottom")
    ax.fill_between(n, lo, hi, color=c_air, alpha=0.15, lw=0)
    ax.plot(n, air, color=c_air, lw=2, marker="o", ms=4, label="Air test (n=90, band = Wilson 95%)")
    ax.plot(n, qd, color=c_qd, lw=2, marker="o", ms=4, label="Quick, Draw! test (n=30000)")
    # game levels, labelled on the Quick, Draw! curve: label placed below-right of each point
    offs = {"easy": (14, -26), "normal": (14, -26), "hard": (-62, -30)}
    for x in r:
        lv = x["level"]
        if not lv:
            continue
        xv, yv = float(x["train_per_class"]), float(x["qd_test_top1"]) * 100
        ax.scatter([xv], [yv], s=110, facecolor="white", edgecolor="#111", linewidth=2, zorder=5)
        ax.annotate(f"{lv.upper()}\n{xv:.0f}/class, {yv:.0f}%", (xv, yv), xytext=offs[lv], textcoords="offset points",
                    fontsize=8.5, fontweight="bold", ha="left",
                    arrowprops={"arrowstyle": "-", "color": "#111", "lw": 0.8})
    ax.set_xscale("log")
    ax.set_xticks([5, 10, 30, 100, 300, 1000, 6000]); ax.set_xticklabels(["5", "10", "30", "100", "300", "1000", "6000"])
    ax.minorticks_off()
    ax.set_xlim(4, 8000); ax.set_ylim(0, 105)
    ax.set_xlabel("Training images per class (log scale)"); ax.set_ylabel("Top-1 accuracy (%)")
    ax.set_title(f"Same CNN, more training data: {qd[0]:.0f}% to {qd[-1]:.0f}%")
    ax.legend(loc="lower right", fontsize=9, framealpha=0.95)
    ax.text(0.5, 1.015, "Same architecture and recipe for every point, one seed each. The three AI levels are three points on this curve.",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5, color="#444444")
    ax.set_title(ax.get_title(), pad=22)
    fig.tight_layout()
    footer(fig, "results/training/learning_curve.csv")
    save(fig, "learning_curve.png")
    print("\n[learning_curve] train/class: QD % / air % (lo-hi)")
    for x, q, a, l, h in zip(r, qd, air, lo, hi):
        print(f"  {x['train_per_class']:>5s} {q:5.1f} / {a:5.1f} ({l:.1f}-{h:.1f}) {x['level']}")


if __name__ == "__main__":
    chart_air(); chart_early(); chart_latency(); chart_onnx(); chart_learning_curve()
