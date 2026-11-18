"""REJECTED experiment: per-level AI say thresholds by "matched eagerness", chosen on QD VALIDATION only.

Kept as a documented negative result. It describes the EARLIER level models, the learning-curve rungs
N = 26 (easy) and N = 70 (normal) per class plus cnn_28_aug.pt (hard), passed explicitly here (MODELS_REJECTED,
override with --easy / --normal / --hard), NOT the current airdraw/game/difficulty.py levels. Rejected because
on the air replay (eval_say_rule.py --matched-table -> levels_say_rule_matched.md) easy says 3.7 wrong words per
drawing and both weak levels blurt words early. The final design keeps 0.95 x 3 for every level and picks
other rungs (scripts/eval/eval_levels.py, results/training/learning_curve.md).

Those weak models are under-confident, so at the hard model's 0.95 they hardly ever speak. Rule (validation
only, the air TEST set is never read here):

  1. coverage(model, t) = share of QD validation images with max softmax p >= t (the say rule's per-
     classification condition on finished drawings).
  2. target coverage c* = coverage(hard, 0.95), computed here (hard = cnn_28_aug.pt keeps exactly 0.95).
  3. a level's threshold = the LARGEST t on the 2-decimal grid {0.01, ..., 0.99} with coverage(t) >= c*,
     i.e. the exact quantile t_exact (the ceil(c* n)-th largest max p) rounded DOWN to 2 decimals. So every
     level speaks at least as often as hard on finished validation images, never less.
  Sanity: hard at c* must give back 0.95.

Reference rows (to revisit the choice without rerunning): the same rule at coverage targets 0.50 and 0.60.

Input path as scripts/eval/eval_levels.py: data/quickdraw/cache_28.npz split == 1 (validation, 30000 images,
uint8 / 255), torch forward (airdraw.ml.dataset.predict). Selective accuracy = top-1 accuracy among covered
images, Wilson 95% CI.

Usage: .venv\\Scripts\\python.exe scripts/eval/level_thresholds.py [--easy PT] [--normal PT] [--hard PT]
Outputs: results/calibration/level_thresholds.csv, results/calibration/level_thresholds.md
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # repo root: scripts/<stage>/<name>.py
sys.path.insert(0, str(ROOT))

from airdraw.ml.dataset import predict  # noqa: E402
from airdraw.ml.models import load_model  # noqa: E402
from airdraw.paths import MODELS, QUICKDRAW, RESULTS_CALIBRATION  # noqa: E402
from airdraw.stats import wilson  # noqa: E402

# The level models this (rejected) experiment was run on: the old accuracy-band choice, NOT difficulty.LEVELS.
MODELS_REJECTED = {"easy": MODELS / "cnn_28_aug_n26.pt", "normal": MODELS / "cnn_28_aug_n70.pt",
                   "hard": MODELS / "cnn_28_aug.pt"}
HARD_T = 0.95
GRID = tuple(round(i / 100, 2) for i in range(1, 100))
REF_TARGETS = (0.50, 0.60)


def coverage(maxp: np.ndarray, t: float) -> float:
    return float((maxp >= t).mean())


def grid_threshold(maxp: np.ndarray, target: float) -> float | None:
    """Largest t in GRID with coverage(t) >= target (None if even 0.01 covers less)."""
    ok = [t for t in GRID if coverage(maxp, t) >= target]
    return max(ok) if ok else None


def exact_threshold(maxp: np.ndarray, target: float) -> float:
    """The ceil(target n)-th largest max p: the largest t with coverage(t) >= target."""
    k = max(1, math.ceil(target * len(maxp) - 1e-9))
    return float(np.sort(maxp)[::-1][k - 1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for lv, p in MODELS_REJECTED.items():
        ap.add_argument(f"--{lv}", default=str(p), help=f"checkpoint for {lv} (default {p.name})")
    args = ap.parse_args()

    z = np.load(QUICKDRAW / "cache_28.npz")
    split, labels = z["split"], z["labels"].astype(np.int64)
    x_va, y_va = z["images"][split == 1].astype(np.float32) / 255.0, labels[split == 1]
    cache_names = [str(n) for n in z["class_names"]]

    stats = {}
    for lv in MODELS_REJECTED:
        pt = Path(getattr(args, lv))
        model, names, _ = load_model(pt)
        assert names == cache_names, f"{pt}: class order differs from the cache"
        p = predict(model, x_va)
        maxp = p.max(1).astype(np.float64)
        correct = p.argmax(1) == y_va
        stats[lv] = (pt.stem, maxp, correct)
        print(f"{lv}: {pt.name} val top-1 {correct.mean():.4f}, coverage@0.95 {coverage(maxp, HARD_T):.4f}")

    c_star = coverage(stats["hard"][1], HARD_T)
    rows = []
    for rule, target in (("matched", c_star),) + tuple((f"ref{int(round(100 * c))}", c) for c in REF_TARGETS):
        for lv, (stem, maxp, correct) in stats.items():
            t = HARD_T if (rule == "matched" and lv == "hard") else grid_threshold(maxp, target)
            t_ex = exact_threshold(maxp, target)
            m = maxp >= t
            k, nc = int(correct[m].sum()), int(m.sum())
            lo, hi = wilson(k, nc) if nc else (float("nan"), float("nan"))
            rows.append({"rule": rule, "level": lv, "model": stem, "target_coverage": target,
                         "t_exact": t_ex, "threshold": t, "coverage": nc / len(maxp), "n_covered": nc,
                         "n": len(maxp), "selective_acc": k / nc if nc else float("nan"),
                         "selective_acc_lo": lo, "selective_acc_hi": hi, "val_top1": float(correct.mean()),
                         "coverage_at_095": coverage(maxp, HARD_T)})

    hard_check = grid_threshold(stats["hard"][1], c_star)
    if hard_check != HARD_T:
        raise SystemExit(f"sanity FAILED: hard at its own coverage {c_star:.4f} gives {hard_check}, not {HARD_T}")

    RESULTS_CALIBRATION.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_CALIBRATION / "level_thresholds.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})

    pc = lambda v: "-" if v != v else f"{100 * v:.1f}%"
    md = ["## REJECTED: AI say threshold per level by matched eagerness (QD validation only)", "",
          "**Negative result, not the current design.** Computed for the EARLIER level models: "
          + ", ".join(f"{lv} = `{stats[lv][0]}`" for lv in stats)
          + " (the rejected QD-accuracy-band choice), not the current `airdraw/game/difficulty.py` levels. "
          "Rejected because on the air replay (`results/calibration/levels_say_rule_matched.md`) easy says about "
          "3.7 wrong words per drawing and both weak levels blurt words early and are never silent. Final design: "
          "0.95 x 3 for every level, levels = other rungs (`results/training/learning_curve.md`).", "",
          f"QD validation split (n = {len(y_va)}, "
          "`cache_28.npz` split 1, torch forward as `scripts/eval/eval_levels.py`). The air TEST set is not read.", "",
          f"**Rule:** coverage(t) = share of validation images with max p >= t. Target c* = coverage of hard "
          f"(`{stats['hard'][0]}`) at {HARD_T} = **{pc(c_star)}**. A level's threshold = the LARGEST t on the "
          "grid 0.01..0.99 (2 decimals) with coverage(t) >= c* (= the exact quantile t_exact rounded DOWN to 2 "
          f"decimals), so no level speaks less often than hard on finished validation images. Hard keeps {HARD_T}. "
          "lock_frames 3 and delay 0 for every level. Reference rows: the same rule at coverage targets "
          + " and ".join(pc(c) for c in REF_TARGETS) + ".", "",
          "| rule | level | model | QD val top-1 | coverage at 0.95 | t_exact | **threshold** | coverage at threshold "
          "| selective accuracy [95% CI] |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['rule']} ({pc(r['target_coverage'])}) | {r['level']} | `{r['model']}` | {pc(r['val_top1'])} | "
                  f"{pc(r['coverage_at_095'])} | {r['t_exact']:.4f} | **{r['threshold']:.2f}** | "
                  f"{pc(r['coverage'])} ({r['n_covered']}) | {pc(r['selective_acc'])} "
                  f"[{pc(r['selective_acc_lo'])}, {pc(r['selective_acc_hi'])}] |")
    md += ["", f"Sanity: hard at its own coverage {pc(c_star)} gives back {hard_check:.2f} by the grid rule: PASS.", "",
           "The hard reference rows hit the top of the grid (0.99) and so cover more than their target: they are "
           "listed for completeness only, hard keeps 0.95.", "",
           "Reading: matched coverage means each level tries to speak about as often as hard on finished drawings; "
           "the selective accuracy column is how often that speech is right on validation, so the levels differ "
           "in wrong words and missed targets rather than in silence. Validation images are finished QD drawings: "
           "live the say rule runs on every prefix (3 consecutive classifications), see "
           "`results/calibration/levels_say_rule_matched.md` for the air replay (report only).", ""]
    (RESULTS_CALIBRATION / "level_thresholds.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
