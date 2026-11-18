"""Paired comparison of two models on the SAME air drawings, from eval_air.py per-drawing CSVs.

2x2 correct/wrong table, exact two-sided McNemar (binomial on the discordant pairs), discordant
drawings listed, and a paired bootstrap 95% CI of the mean p(true) difference (10k resamples, seed 0).
Same protocol as results/air_eval/paired_cnn_aug.md.

Usage:
  .venv\\Scripts\\python.exe scripts\\eval\\paired_compare.py --out results\\air_eval\\paired_gru.md \\
      --pair rnn_seq=results\\air_eval\\eval_rnn_seq.csv rnn_seq_aug=results\\air_eval\\eval_rnn_seq_aug.csv \\
      --pair cnn_28_aug=results\\air_eval\\eval_cnn_28_aug.csv rnn_seq_aug=results\\air_eval\\eval_rnn_seq_aug.csv
"""
import argparse
import csv
from math import comb
from pathlib import Path

import numpy as np


def load(path, set_name, filt):
    rows = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["set"] == set_name and r["filter"] == filt:
                rows[r["file"]] = r
    return rows


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def section(na, pa, nb, pb, set_name, filt, n_boot=10000):
    A, B = load(pa, set_name, filt), load(pb, set_name, filt)
    if set(A) != set(B):
        raise SystemExit(f"drawing sets differ between {pa} and {pb} ({set_name}, {filt})")
    keys = sorted(A)
    ca = np.array([int(A[k]["top1"]) for k in keys])
    cb = np.array([int(B[k]["top1"]) for k in keys])
    pta = np.array([float(A[k]["p_true"]) for k in keys])
    ptb = np.array([float(B[k]["p_true"]) for k in keys])
    n = len(keys)
    both, a_only, b_only, none = (int(((ca == 1) & (cb == 1)).sum()), int(((ca == 1) & (cb == 0)).sum()),
                                  int(((ca == 0) & (cb == 1)).sum()), int(((ca == 0) & (cb == 0)).sum()))
    p = mcnemar_exact(a_only, b_only)
    d = ptb - pta
    rng = np.random.default_rng(0)
    boots = d[rng.integers(0, n, (n_boot, n))].mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    out = [f"| | {nb} correct | {nb} wrong |", "|---|---|---|",
           f"| {na} correct | {both} | {a_only} |", f"| {na} wrong | {b_only} | {none} |", "",
           f"Top-1: {na} {ca.sum()}/{n}, {nb} {cb.sum()}/{n}. Discordant: {na}-only {a_only}, {nb}-only {b_only}. "
           f"Exact McNemar two-sided p = {p:.4f}.",
           f"Mean p(true): {na} {pta.mean():.3f}, {nb} {ptb.mean():.3f}; paired difference ({nb} - {na}) "
           f"{d.mean():+.3f}, bootstrap 95% CI [{lo:+.3f}, {hi:+.3f}] ({n_boot // 1000}k resamples, seed 0).", ""]
    disc = [k for k in keys if ca[keys.index(k)] != cb[keys.index(k)]]
    if disc:
        out += [f"| drawing | word | {na} top1 (p) | {na} p(true) | {nb} top1 (p) | {nb} p(true) | who is right |",
                "|---|---|---|---|---|---|---|"]
        for k in disc:
            a, b = A[k], B[k]
            who = na if int(a["top1"]) else nb
            out.append(f"| {k} | {a['word']} | {a['top1_name']} ({float(a['top1_p']):.2f}) | {float(a['p_true']):.2f} "
                       f"| {b['top1_name']} ({float(b['top1_p']):.2f}) | {float(b['p_true']):.2f} | {who} |")
        out.append("")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", nargs=2, action="append", required=True, metavar="NAME=CSV")
    ap.add_argument("--filter", default="none")
    ap.add_argument("--sets", nargs="+", default=["air_test"])
    ap.add_argument("--title", default="Paired comparison on the air drawings")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lines = [f"# {a.title}", "",
             f"Filter `{a.filter}`. Per-drawing rows from eval_air.py CSVs; exact McNemar on discordant pairs; "
             "paired bootstrap of mean p(true).", ""]
    for x, y in a.pair:
        (na, pa), (nb, pb) = x.split("=", 1), y.split("=", 1)
        for s in a.sets:
            lines += [f"## {na} vs {nb}, {s}", ""] + section(na, pa, nb, pb, s, a.filter)
    Path(a.out).write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
