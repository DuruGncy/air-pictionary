"""The 50-word model on the air TEST set, split into the 30 old words and the 20 new words.

Purpose: `cnn_28_aug_c50` (50 words) is evaluated on all 150 frozen air TEST drawings (3 per word). This
script splits its results into (a) the 90 drawings of the 30 old words (the words of `cnn_28_aug`),
(b) the 60 drawings of the 20 new words, (c) all 150, and adds a PAIRED comparison with the 30-word model
on the 90 old-word drawings. It only reads per-drawing outputs that other scripts wrote; nothing is tuned
here and nothing is chosen on the air set (report only).

Inputs (all must exist; run the producing scripts first):
  * results/air_eval/eval_cnn_28_aug_c50.csv   eval_air.py --model models/cnn_28_aug_c50.pt
                                               --cache data/quickdraw/cache_28_c50.npz --tag cnn_28_aug_c50
  * results/air_eval/eval_cnn_28_aug.csv       eval_air.py for cnn_28_aug (Day 4; 30 words, the same 90 old files)
  * results/calibration/say_rule_per_drawing_c50.csv   eval_say_rule.py --model models/cnn_28_aug_c50.pt --tag _c50
  * results/calibration/say_rule_per_drawing.csv       eval_say_rule.py for cnn_28_aug (reference rows only)
  * results/training/cnn_metrics_aug_c50.json  per_class_test_acc (Quick, Draw! test, per word)
  * configs/categories.txt                     the 30 old words; data/air/*.ndjson for the recording dates
  * models/cnn_28_aug.pt                       only for the reproduction check (--no-recheck skips it)

Definitions: air top-1 = filter `none` (no smoothing, the live path). Say rule = the live rule, any label
top-1 at p >= 0.95 for 3 consecutive classifications, replayed point by point on FINISHED drawings
(no human racing: upper bounds). 'Median % drawn when said' is over the drawings where the target was said.
CIs: 95% Wilson (`airdraw.stats.wilson`). Paired test: exact two-sided McNemar on the discordant pairs
(`airdraw.stats.binom_two_sided`), plus a paired bootstrap 95% CI of the mean p(true) difference
(10k resamples, seed 0, as in paired_compare.py). QD per group = the MEAN of per-class test accuracies.

Reproduction check (default on): `cnn_28_aug` is re-run on the current data/air (torch, filter none) and
its p(true) is compared per drawing with the stored eval_cnn_28_aug.csv, so the paired comparison is known
to use the same 90 drawings with the same content, not just the same file ids.

Usage:  .venv\\Scripts\\python.exe scripts/eval/eval_c50_split.py [--no-recheck]
Outputs: results/air_eval/c50_split.md, results/air_eval/c50_split.csv (one row per group and metric set)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # repo root: scripts/<stage>/<name>.py
sys.path.insert(0, str(ROOT))

from airdraw.paths import AIR, CONFIGS, MODELS, RESULTS_AIR_EVAL, RESULTS_CALIBRATION, RESULTS_TRAINING, rel  # noqa: E402
from airdraw.stats import binom_two_sided, wilson  # noqa: E402

EVAL_C50 = RESULTS_AIR_EVAL / "eval_cnn_28_aug_c50.csv"
EVAL_30 = RESULTS_AIR_EVAL / "eval_cnn_28_aug.csv"
SAY_C50 = RESULTS_CALIBRATION / "say_rule_per_drawing_c50.csv"
SAY_30 = RESULTS_CALIBRATION / "say_rule_per_drawing.csv"
METRICS_C50 = RESULTS_TRAINING / "cnn_metrics_aug_c50.json"
OUT_MD = RESULTS_AIR_EVAL / "c50_split.md"
OUT_CSV = RESULTS_AIR_EVAL / "c50_split.csv"
SAY_T, SAY_LF = 0.95, 3


def read_words(path: Path) -> list[str]:
    return [ln.split("#")[0].strip() for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.split("#")[0].strip()]


def load_eval(path: Path) -> dict[str, dict]:
    """air_test, filter none rows of an eval_air.py per-drawing CSV, keyed by file id ('apple.ndjson#0')."""
    with open(path, encoding="utf-8") as f:
        return {r["file"]: r for r in csv.DictReader(f) if r["set"] == "air_test" and r["filter"] == "none"}


def load_say(path: Path) -> dict[str, dict]:
    """air, say_any 0.95 x 3 rows of an eval_say_rule.py per-drawing CSV, keyed by drawing id."""
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r for r in csv.DictReader(f)
                if r["set"] == "air" and r["rule"] == "say_any"
                and float(r["threshold"]) == SAY_T and int(r["lock_frames"]) == SAY_LF}


def record_dates(ids) -> dict[str, str]:
    """file id -> 'YYYY-MM-DD' from the ndjson 'timestamp' field (read only)."""
    out, cache = {}, {}
    for fid in ids:
        name, idx = fid.split("#")
        if name not in cache:
            with open(AIR / name, encoding="utf-8") as f:
                cache[name] = [json.loads(ln) for ln in f if ln.strip()]
        out[fid] = str(cache[name][int(idx)].get("timestamp", ""))[:10]
    return out


def top1_stats(rows: list[dict]) -> dict:
    n, k = len(rows), sum(int(r["top1"]) for r in rows)
    lo, hi = wilson(k, n)
    return {"n": n, "k": k, "rate": k / n, "lo": lo, "hi": hi}


def say_stats(rows: list[dict]) -> dict:
    n = len(rows)
    k = sum(int(r["said_target"]) for r in rows)
    kn = sum(int(r["said_nothing"]) for r in rows)
    fr = [float(r["frac_target"]) for r in rows if r["said_target"] == "1"]
    ts = [float(r["t_target_s"]) for r in rows if r["said_target"] == "1" and r["t_target_s"] != ""]
    lo, hi = wilson(k, n)
    nlo, nhi = wilson(kn, n)
    return {"n": n, "k": k, "rate": k / n, "lo": lo, "hi": hi,
            "frac_median": float(np.median(fr)) if fr else float("nan"),
            "time_s_median": float(np.median(ts)) if ts else float("nan"),
            "wrong_mean": float(np.mean([int(r["n_wrong"]) for r in rows])),
            "nothing_k": kn, "nothing": kn / n, "nothing_lo": nlo, "nothing_hi": nhi}


def pct(v: float) -> str:
    return "-" if v != v else f"{100 * v:.1f}%"


def ci(s: dict, key: str = "rate", lo: str = "lo", hi: str = "hi") -> str:
    return f"{pct(s[key])} [{100 * s[lo]:.1f}, {100 * s[hi]:.1f}]"


def recheck(files_30: dict[str, dict]) -> tuple[int, float]:
    """Re-run cnn_28_aug (torch, filter none) on the current data/air; max |p_true - stored| over the drawings."""
    from airdraw.ml.classifier import preprocess
    from airdraw.ml.dataset import load_air, predict
    from airdraw.ml.models import load_model

    model, names, _ = load_model(str(MODELS / "cnn_28_aug.pt"))
    recs = load_air(AIR, names)
    if sorted(r["file"] for r in recs) != sorted(files_30):
        raise SystemExit("current data/air old-word files != eval_cnn_28_aug.csv files")
    p = predict(model, np.stack([preprocess(r["drawing"], 28) for r in recs]))
    d = max(abs(float(files_30[r["file"]]["p_true"]) - float(p[i, names.index(r["word"])]))
            for i, r in enumerate(recs))
    return len(recs), d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-recheck", action="store_true", help="skip re-running cnn_28_aug on data/air")
    args = ap.parse_args()

    old_words = set(read_words(CONFIGS / "categories.txt"))
    ev50, ev30 = load_eval(EVAL_C50), load_eval(EVAL_30)
    say50, say30 = load_say(SAY_C50), load_say(SAY_30)
    if set(ev50) != set(say50):
        raise SystemExit("eval_air and say-rule per-drawing files cover different drawings")
    groups = {"old": sorted(f for f in ev50 if ev50[f]["word"] in old_words),
              "new": sorted(f for f in ev50 if ev50[f]["word"] not in old_words)}
    groups["all"] = sorted(ev50)
    if set(groups["old"]) != set(ev30) or any(ev30[f]["word"] != ev50[f]["word"] for f in ev30):
        raise SystemExit("the 90 old-word drawings of eval_cnn_28_aug.csv do not match the c50 old-word drawings")
    if set(say30) != set(ev30):
        raise SystemExit("say_rule_per_drawing.csv (cnn_28_aug) does not cover the same 90 drawings")
    dates = record_dates(groups["all"])
    rc = None if args.no_recheck else recheck(ev30)

    # ---- (a) / (b) / (c): top-1 and say rule per group
    label = {"old": "30 old words", "new": "20 new words", "all": "all 50 words"}
    rows_csv, summ = [], {}
    for g, ids in groups.items():
        t1 = top1_stats([ev50[f] for f in ids])
        sy = say_stats([say50[f] for f in ids])
        summ[g] = (t1, sy)
        rows_csv.append({"model": "cnn_28_aug_c50", "group": g, "n": t1["n"],
                         "top1_k": t1["k"], "top1": t1["rate"], "top1_lo": t1["lo"], "top1_hi": t1["hi"],
                         "said_target_k": sy["k"], "said_target": sy["rate"], "said_target_lo": sy["lo"],
                         "said_target_hi": sy["hi"], "frac_drawn_median": sy["frac_median"],
                         "time_s_median": sy["time_s_median"], "wrong_words_mean": sy["wrong_mean"],
                         "said_nothing_k": sy["nothing_k"], "said_nothing": sy["nothing"],
                         "said_nothing_lo": sy["nothing_lo"], "said_nothing_hi": sy["nothing_hi"]})
    t30 = top1_stats(list(ev30.values()))
    s30 = say_stats(list(say30.values()))
    rows_csv.append({"model": "cnn_28_aug", "group": "old", "n": t30["n"],
                     "top1_k": t30["k"], "top1": t30["rate"], "top1_lo": t30["lo"], "top1_hi": t30["hi"],
                     "said_target_k": s30["k"], "said_target": s30["rate"], "said_target_lo": s30["lo"],
                     "said_target_hi": s30["hi"], "frac_drawn_median": s30["frac_median"],
                     "time_s_median": s30["time_s_median"], "wrong_words_mean": s30["wrong_mean"],
                     "said_nothing_k": s30["nothing_k"], "said_nothing": s30["nothing"],
                     "said_nothing_lo": s30["nothing_lo"], "said_nothing_hi": s30["nothing_hi"]})

    # new words by recording date
    by_date = {}
    for d in sorted({dates[f] for f in groups["new"]}):
        ids = [f for f in groups["new"] if dates[f] == d]
        by_date[d] = (top1_stats([ev50[f] for f in ids]), say_stats([say50[f] for f in ids]))

    # ---- paired, old words: top-1 and says-target
    files = groups["old"]
    a = np.array([int(ev30[f]["top1"]) for f in files])
    b = np.array([int(ev50[f]["top1"]) for f in files])
    only30, only50 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    both, neither = int(((a == 1) & (b == 1)).sum()), int(((a == 0) & (b == 0)).sum())
    p_top1 = binom_two_sided(min(only30, only50), only30 + only50)
    dp = np.array([float(ev50[f]["p_true"]) - float(ev30[f]["p_true"]) for f in files])
    rng = np.random.default_rng(0)
    boot = np.array([dp[rng.integers(0, len(dp), len(dp))].mean() for _ in range(10000)])
    dp_lo, dp_hi = np.percentile(boot, [2.5, 97.5])
    sa = np.array([int(say30[f]["said_target"]) for f in files])
    sb = np.array([int(say50[f]["said_target"]) for f in files])
    s_only30, s_only50 = int(((sa == 1) & (sb == 0)).sum()), int(((sa == 0) & (sb == 1)).sum())
    p_say = binom_two_sided(min(s_only30, s_only50), s_only30 + s_only50)
    disc = [f for f in files if ev30[f]["top1"] != ev50[f]["top1"]]

    # ---- per new word
    per_word = []
    for w in sorted({ev50[f]["word"] for f in groups["new"]}):
        ids = [f for f in groups["new"] if ev50[f]["word"] == w]
        wrong = Counter(ev50[f]["top1_name"] for f in ids if ev50[f]["top1"] == "0")
        runner = Counter(ev50[f]["top2_name"] for f in ids)
        said_wrong = Counter(p.split("->")[1] for f in ids for p in say50[f]["wrong_pairs"].split(";") if p)
        per_word.append({"word": w, "n": len(ids), "top1_k": sum(int(ev50[f]["top1"]) for f in ids),
                         "wrong_top1": "; ".join(f"{k} x{c}" for k, c in wrong.most_common()) or "-",
                         "runner_up": runner.most_common(1)[0][0],
                         "said_target_k": sum(int(say50[f]["said_target"]) for f in ids),
                         "wrong_words": sum(int(say50[f]["n_wrong"]) for f in ids),
                         "said_wrong": "; ".join(f"{k} x{c}" for k, c in said_wrong.most_common()) or "-",
                         "dates": ", ".join(sorted({dates[f] for f in ids}))})
    old_wrong = Counter(f"{ev50[f]['word']}->{ev50[f]['top1_name']}" for f in groups["old"] if ev50[f]["top1"] == "0")

    # ---- Quick, Draw! per-class test accuracy, mean over each group
    pc = json.loads(METRICS_C50.read_text(encoding="utf-8"))["per_class_test_acc"]
    qd = {}
    for g in ("old", "new"):
        ws = [w for w in pc if (w in old_words) == (g == "old")]
        accs = [pc[w] for w in ws]
        lo_w, hi_w = min(ws, key=lambda w: pc[w]), max(ws, key=lambda w: pc[w])
        qd[g] = {"n_words": len(ws), "mean": float(np.mean(accs)), "min": (lo_w, pc[lo_w]), "max": (hi_w, pc[hi_w])}
    qd_all = float(np.mean(list(pc.values())))

    # ---- CSV
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_csv[0]))
        w.writeheader()
        for r in rows_csv:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})

    # ---- markdown
    n_dates = Counter(dates[f] for f in groups["new"])
    md = ["## The 50-word model on the air TEST set: old vs new words", "",
          f"Model `cnn_28_aug_c50` (50 words). Frozen air TEST set `data/air` (report only, never trained or tuned "
          f"on): {len(groups['all'])} drawings, 3 per word; {len(groups['old'])} of the 30 old words, "
          f"{len(groups['new'])} of the 20 new words (recorded "
          + ", ".join(f"{c} on {d}" for d, c in sorted(n_dates.items())) + "). "
          "Top-1 = filter `none` (live path) from `eval_cnn_28_aug_c50.csv`. Say rule = the live rule (any label "
          f"top-1 at p >= {SAY_T} for {SAY_LF} consecutive classifications), replayed point by point on FINISHED "
          "drawings (`say_rule_per_drawing_c50.csv`; no human racing, so upper bounds). Wilson 95% CIs; medians "
          "over the drawings where the target was said.", "",
          "| model | words | n | air top-1 k/n | air top-1 [95% CI] | says target [95% CI] | median % drawn when said "
          "| median s when said | wrong words / drawing | says nothing [95% CI] |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for g in ("old", "new", "all"):
        t1, sy = summ[g]
        md.append(f"| cnn_28_aug_c50 | {label[g]} | {t1['n']} | {t1['k']}/{t1['n']} | {ci(t1)} | {ci(sy)} | "
                  f"{pct(sy['frac_median'])} | {sy['time_s_median']:.1f} | {sy['wrong_mean']:.2f} | "
                  f"{ci(sy, 'nothing', 'nothing_lo', 'nothing_hi')} |")
    md.append(f"| cnn_28_aug (reference) | 30 old words | {t30['n']} | {t30['k']}/{t30['n']} | {ci(t30)} | {ci(s30)} | "
              f"{pct(s30['frac_median'])} | {s30['time_s_median']:.1f} | {s30['wrong_mean']:.2f} | "
              f"{ci(s30, 'nothing', 'nothing_lo', 'nothing_hi')} |")
    md += ["", "Says-target k/n: " + "; ".join(f"{label[g]} {summ[g][1]['k']}/{summ[g][1]['n']}" for g in summ)
           + f"; cnn_28_aug {s30['k']}/{s30['n']}. Says-nothing k/n: "
           + "; ".join(f"{label[g]} {summ[g][1]['nothing_k']}/{summ[g][1]['n']}" for g in summ)
           + f"; cnn_28_aug {s30['nothing_k']}/{s30['n']}.", "",
           "**New words by recording date** (cnn_28_aug_c50):", "",
           "| recorded | n | air top-1 [95% CI] | says target [95% CI] | wrong words / drawing |",
           "|---|---|---|---|---|"]
    for d, (t1, sy) in by_date.items():
        md.append(f"| {d} | {t1['n']} | {t1['k']}/{t1['n']} = {ci(t1)} | {sy['k']}/{sy['n']} = {ci(sy)} | "
                  f"{sy['wrong_mean']:.2f} |")
    md += ["", f"**Paired, the 90 old-word drawings: cnn_28_aug (30 words) vs cnn_28_aug_c50 (50 words), top-1, "
           "filter none**", "",
           "| | c50 correct | c50 wrong |", "|---|---|---|",
           f"| 30-word correct | {both} | {only30} |", f"| 30-word wrong | {only50} | {neither} |", "",
           f"Discordant: {only30} correct only with the 30-word model, {only50} only with the 50-word model; "
           f"exact McNemar p = {p_top1:.3g}. Mean p(true) difference (c50 minus 30-word) {dp.mean():+.3f}, "
           f"paired bootstrap 95% CI [{dp_lo:+.3f}, {dp_hi:+.3f}] (10k resamples, seed 0).", "",
           "Discordant drawings: " + ("; ".join(
               f"{f} ({ev30[f]['word']}): 30-word {ev30[f]['top1_name']} {float(ev30[f]['top1_p']):.2f}, "
               f"c50 {ev50[f]['top1_name']} {float(ev50[f]['top1_p']):.2f}" for f in disc) or "none") + ".", "",
           f"Paired says-target (0.95 x 3) on the same 90: {s_only30} said only by the 30-word model, {s_only50} "
           f"only by the 50-word model; exact McNemar p = {p_say:.3g}.", "",
           "c50 errors on old words: " + ("; ".join(f"{k} x{c}" for k, c in old_wrong.most_common()) or "none") + ".", ""]
    if rc is not None:
        md += [f"Reproduction check: `cnn_28_aug` re-run on the current `data/air` ({rc[0]} old-word drawings, "
               f"torch, filter none) vs the stored `eval_cnn_28_aug.csv`: same files, max |p(true) diff| = {rc[1]:.1e}.", ""]
    md += ["**Per new word (cnn_28_aug_c50, n = 3 each)**", "",
           "| word | recorded | top-1 k/3 | wrong top-1 predictions | most common runner-up (top-2) "
           "| says target k/3 | wrong words said | which wrong words |",
           "|---|---|---|---|---|---|---|---|"]
    for r in per_word:
        md.append(f"| {r['word']} | {r['dates']} | {r['top1_k']}/{r['n']} | {r['wrong_top1']} | {r['runner_up']} | "
                  f"{r['said_target_k']}/{r['n']} | {r['wrong_words']} | {r['said_wrong']} |")
    md += ["", "**Quick, Draw! test (same model), mean of per-class test accuracies** "
           "(`cnn_metrics_aug_c50.json` `per_class_test_acc`; each class has the same number of test images):", "",
           "| words | n words | mean per-class top-1 | weakest | strongest |", "|---|---|---|---|---|"]
    for g in ("old", "new"):
        q = qd[g]
        md.append(f"| {label[g]} | {q['n_words']} | {pct(q['mean'])} | {q['min'][0]} {pct(q['min'][1])} | "
                  f"{q['max'][0]} {pct(q['max'][1])} |")
    md.append(f"| {label['all']} | {len(pc)} | {pct(qd_all)} | | |")
    md.append("")
    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"wrote {rel(OUT_MD)}\n      {rel(OUT_CSV)}")


if __name__ == "__main__":
    main()
