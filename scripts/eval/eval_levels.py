"""Learning curve of the augmented CNN (train images per class) and the choice of the AI difficulty levels.

Ladder: models/cnn_28_aug_n<N>.pt (scripts/train/train_cnn.py --augment --aug-config configs/augment.json
--tag _n<N> --train-per-class N: the first N TRAIN images per class, val/test FULL, recipe otherwise identical)
plus models/cnn_28_aug.pt (all 6000 per class, the live default, "hard").

Per rung: train images per class / total, optimizer steps (run, and up to the kept best-val-loss epoch),
train seconds (from results/training/cnn_metrics_aug*.json), QD val top-1, QD val share at max p >= 0.95
("sure enough to speak", the ONLY number used to choose) with the selective accuracy there, QD test top-1 /
top-3, air TEST top-1 / top-3 with Wilson 95% CIs and mean p(true) on air. The air TEST set (data/air, frozen)
is preprocessed exactly as scripts/eval/eval_air.py does with no filter (airdraw.ml.classifier.preprocess ->
airdraw.ml.dataset.predict) and is report only.

Level rule (QD VALIDATION only): the say rule is the same for every level (0.95 x 3, no delay); c(N) = share
of validation images with max p >= 0.95. hard = cnn_28_aug.pt (c_hard). easy = the rung whose c is closest to
c_hard / 2; normal = the rung whose c is closest to (c_hard / 2 + c_hard) / 2, i.e. halfway between easy's
TARGET and hard (ties: the smaller N).

Usage: .venv\\Scripts\\python.exe scripts/eval/eval_levels.py [--copy]
  --copy  copies the chosen checkpoints to models/cnn_28_normal.pt and models/cnn_28_easy.pt
Outputs: results/training/learning_curve.csv, results/training/learning_curve.md
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # repo root: scripts/<stage>/<name>.py
sys.path.insert(0, str(ROOT))

from airdraw.ml.classifier import preprocess  # noqa: E402
from airdraw.ml.dataset import load_air, predict  # noqa: E402
from airdraw.ml.models import load_model  # noqa: E402
from airdraw.paths import AIR, MODELS, QUICKDRAW, RESULTS_TRAINING  # noqa: E402
from airdraw.stats import wilson  # noqa: E402

RESULTS = RESULTS_TRAINING
SAY_T = 0.95  # the say threshold of EVERY level (airdraw/game/difficulty.py)
FULL_N = 6000  # train images per class of cnn_28_aug.pt (180000 / 30)


def level_targets(c_hard: float) -> dict:
    """Target val share at p >= SAY_T per level: easy = half of hard's, normal = halfway easy target -> hard."""
    easy = c_hard / 2
    return {"easy": easy, "normal": (easy + c_hard) / 2}


def choose(rows, target: float) -> dict:
    """The rung whose val share at p >= SAY_T is closest to `target` (ties: the smaller N)."""
    return min(rows, key=lambda r: (abs(r["qd_val_sure"] - target), r["train_per_class"]))


def ladder() -> list[tuple[int, Path, Path]]:
    out = []
    for p in MODELS.glob("cnn_28_aug_n*.pt"):
        m = re.fullmatch(r"cnn_28_aug_n(\d+)\.pt", p.name)
        if m:
            n = int(m.group(1))
            out.append((n, p, RESULTS / f"cnn_metrics_aug_n{n}.json"))
    out.sort()
    out.append((FULL_N, MODELS / "cnn_28_aug.pt", RESULTS / "cnn_metrics_aug.json"))
    return out


def topk_counts(p: np.ndarray, y: np.ndarray):
    """Stable-argsort rank of the true class (as eval_air.py)."""
    order = np.argsort(-p, axis=1, kind="stable")
    rank = np.argmax(order == y[:, None], axis=1)
    return int((rank == 0).sum()), int((rank < 3).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--air", default=str(AIR), help="frozen air TEST set (report only)")
    ap.add_argument("--copy", action="store_true", help="copy the chosen rungs to cnn_28_normal.pt / cnn_28_easy.pt")
    args = ap.parse_args()

    z = np.load(QUICKDRAW / "cache_28.npz")
    split, labels = z["split"], z["labels"].astype(np.int64)
    x_va, y_va = z["images"][split == 1].astype(np.float32) / 255.0, labels[split == 1]
    x_te, y_te = z["images"][split == 2].astype(np.float32) / 255.0, labels[split == 2]
    cache_names = [str(n) for n in z["class_names"]]

    rows, air_x, air_y = [], None, None
    for n_pc, pt, mj in ladder():
        model, names, ckpt = load_model(pt)
        assert names == cache_names, f"{pt}: class order differs from the cache"
        if air_x is None:
            air = load_air(Path(args.air), names)
            cidx = {c: i for i, c in enumerate(names)}
            air_x = np.stack([preprocess(r["drawing"], ckpt["size"]) for r in air]).astype(np.float32)
            air_y = np.array([cidx[r["word"]] for r in air], np.int64)
        met = json.loads(mj.read_text(encoding="utf-8"))
        sub = met.get("train_subset")
        if sub is not None:
            assert sub["train_per_class"] == n_pc
        train_n = met["train_n"]
        spe = sub["steps_per_epoch"] if sub else math.ceil(train_n / 256)
        p_va, p_te, p_air = predict(model, x_va), predict(model, x_te), predict(model, air_x)
        va1, _ = topk_counts(p_va, y_va)
        te1, te3 = topk_counts(p_te, y_te)
        a1, a3 = topk_counts(p_air, air_y)
        na = len(air_y)
        sure = p_va.max(1) >= SAY_T
        n_sure = int(sure.sum())
        k_sure = int((np.argmax(p_va, 1)[sure] == y_va[sure]).sum())  # argmax = top-1 when p >= 0.95
        sel_lo, sel_hi = wilson(k_sure, n_sure) if n_sure else (float("nan"), float("nan"))
        r = {"model": pt.stem, "train_per_class": n_pc, "train_n": train_n,
             "steps_per_epoch": spe, "epochs_run": met["epochs_run"], "best_epoch": met["best_epoch"],
             "optimizer_steps_run": spe * met["epochs_run"], "optimizer_steps_to_best": spe * met["best_epoch"],
             "train_seconds": met["train_seconds"],
             "qd_val_top1": va1 / len(y_va), "qd_val_top1_json": met["val_top1"],
             "qd_val_sure_n": n_sure, "qd_val_sure": n_sure / len(y_va),
             "qd_val_sure_acc": k_sure / n_sure if n_sure else float("nan"),
             "qd_val_sure_acc_lo": sel_lo, "qd_val_sure_acc_hi": sel_hi,
             "qd_test_top1": te1 / len(y_te), "qd_test_top3": te3 / len(y_te), "qd_test_n": len(y_te),
             "air_n": na, "air_top1_k": a1, "air_top1": a1 / na, "air_top1_lo": wilson(a1, na)[0],
             "air_top1_hi": wilson(a1, na)[1], "air_top3_k": a3, "air_top3": a3 / na,
             "air_top3_lo": wilson(a3, na)[0], "air_top3_hi": wilson(a3, na)[1],
             "air_p_true_mean": float(p_air[np.arange(na), air_y].mean())}
        rows.append(r)
        print(f"{pt.name}: N={n_pc} val {r['qd_val_top1']:.4f} sure@{SAY_T} {r['qd_val_sure']:.4f} "
              f"test {r['qd_test_top1']:.4f} air {a1}/{na}")

    hard = rows[-1]
    if not (abs(hard["qd_test_top1"] - 0.9299) < 5e-5 and hard["air_top1_k"] == 86 and hard["air_n"] == 90):
        raise SystemExit(f"cnn_28_aug.pt does not reproduce 92.99% QD test / 86 of 90 air: {hard}")

    cand = rows[:-1]
    targets = level_targets(hard["qd_val_sure"])
    chosen = {lv: choose(cand, t) for lv, t in targets.items()}
    if chosen["normal"]["model"] == chosen["easy"]["model"]:
        raise SystemExit("normal and easy picked the same rung: add rungs")
    for r in rows:
        r["level"] = next((lv for lv, c in chosen.items() if c is r), "hard" if r is hard else "")

    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "learning_curve.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})

    pc = lambda v: f"{100 * v:.1f}%"
    md = ["## Learning curve: augmented CNN vs train images per class (AI difficulty levels)", "",
          "Same model, augmentation (configs/augment.json, p = 1), seed, batch 256, AdamW + OneCycle, 10 epochs and "
          "early-stopping rule as `cnn_28_aug.pt`; the only change is `--train-per-class N` (first N TRAIN images "
          "per class in cache order). Validation (30000) and QD test (30000) are the FULL splits. The batch size is "
          "fixed, so a small N also means few optimizer steps: that is part of 'trained less'. Air = frozen TEST "
          f"set data/air (n = {hard['air_n']}, no filter, preprocessing as eval_air.py), report only; Wilson 95% CIs.",
          "",
          "| level | N / class | train images | steps (run / to best) | train s | QD val top-1 "
          f"| QD val share at p >= {SAY_T} | QD val accuracy at p >= {SAY_T} [95% CI] | QD test top-1 "
          "| QD test top-3 | air top-1 [95% CI] | air top-3 [95% CI] | air mean p(true) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {('**' + r['level'] + '**') if r['level'] else ''} | {r['train_per_class']} | {r['train_n']} | "
                  f"{r['optimizer_steps_run']} / {r['optimizer_steps_to_best']} | {r['train_seconds']:.0f} | "
                  f"{pc(r['qd_val_top1'])} | {pc(r['qd_val_sure'])} ({r['qd_val_sure_n']}) | "
                  + ("-" if not r["qd_val_sure_n"] else
                     f"{pc(r['qd_val_sure_acc'])} [{pc(r['qd_val_sure_acc_lo'])}, {pc(r['qd_val_sure_acc_hi'])}]")
                  + f" | {pc(r['qd_test_top1'])} | {pc(r['qd_test_top3'])} | "
                  f"{pc(r['air_top1'])} [{pc(r['air_top1_lo'])}, {pc(r['air_top1_hi'])}] | "
                  f"{pc(r['air_top3'])} [{pc(r['air_top3_lo'])}, {pc(r['air_top3_hi'])}] | {r['air_p_true_mean']:.3f} |")
    c_hard = hard["qd_val_sure"]
    md += ["", f"**Level rule (QD VALIDATION only; air test never used to choose):** the say rule is the SAME for "
           f"every level (top-1 at p >= {SAY_T} for 3 consecutive classifications, no delay); the levels differ only "
           f"in training data. c(N) = share of validation images with max p >= {SAY_T} ('sure enough to speak'). "
           f"hard = `cnn_28_aug.pt` (all {FULL_N} per class), c = {pc(c_hard)}. easy = the rung whose c is closest "
           f"to half of hard's ({pc(targets['easy'])}); normal = the rung whose c is closest to halfway between "
           f"easy's target and hard ({pc(targets['normal'])}); ties go to the smaller N.", ""]
    for lv, c in chosen.items():
        md.append(f"- {lv}: `{c['model']}` (N = {c['train_per_class']}/class), c = {pc(c['qd_val_sure'])} vs target "
                  f"{pc(targets[lv])} (QD val top-1 {pc(c['qd_val_top1'])}) -> `models/cnn_28_{lv}.pt`")
    md += [f"- hard: `cnn_28_aug` (N = {FULL_N}/class), c = {pc(c_hard)}, QD val top-1 {pc(hard['qd_val_top1'])}; "
           f"reproduces {pc(hard['qd_test_top1'])} QD test and {hard['air_top1_k']}/{hard['air_n']} air.", "",
           "**Rejected earlier choices** (kept as documented negative results):", "",
           "1. Levels by QD val top-1 bands (easy = closest to 50-60% -> N = 26, normal = closest to 75-80% -> "
           "N = 70) at the fixed 0.95 x 3 rule: those models are almost never sure enough (c = 0.0% / 26.0%), so on "
           "the air replay easy never says a word and normal is silent on 60% of the drawings (rows N = 26 / 70 in "
           "`results/calibration/levels_say_rule.md`).",
           "2. 'Matched eagerness' on those same N = 26 / 70 models: a per-level threshold (0.21 / 0.51 / 0.95) "
           "so every level covers about as much validation as hard at 0.95 "
           "(`results/calibration/level_thresholds.md`): on the air replay easy says 3.73 wrong words per "
           "drawing and normal 2.49, both blurt words early and are never silent "
           "(`results/calibration/levels_say_rule_matched.md`).", "",
           "Train seconds are wall time on this laptop's CPU (16 logical cores, 8 DataLoader workers) and include "
           "the per-epoch validation pass over the full 30000-image split, which dominates for small N.", "",
           "**Small-N regime:** with batch 256 fixed, a rung below ~N = 100 gets only ceil(30 N / 256) optimizer "
           "steps per epoch (N = 5: 1, N = 25: 3, N = 26: 4), and its val accuracy is still climbing at epoch 10. "
           "Accuracy there tracks the step count as much as the data (N = 10 is not better than N = 5; "
           "N = 25 -> 26 adds one step per epoch and about 4 pp), so neighbouring small rungs are noisy and not "
           "a smooth curve; one seed per rung, no repeats.", ""]
    (RESULTS / "learning_curve.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))

    if args.copy:
        for lv, c in chosen.items():
            dst = MODELS / f"cnn_28_{lv}.pt"
            shutil.copy2(MODELS / f"{c['model']}.pt", dst)
            print(f"copied {c['model']}.pt -> {dst}")


if __name__ == "__main__":
    main()
