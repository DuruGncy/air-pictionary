"""How does the live "AI says a word" rule behave? Point-by-point replay of finished drawings.

The live rule (airdraw/game/rounds.py `Game.update`, the single source of truth, driven here as is):
the AI SAYS any label once it is top-1 with p >= threshold for `lock_frames` consecutive
classifications; each label at most once per round; saying the target wins the round (and ends it);
a wrong said word is shown and the round goes on.

Cadence assumption (stated in the outputs): play.py classifies whenever the drawing changed, i.e.
about once per processed camera frame while the pen is down = once per new RAW point. So every
drawing is replayed one raw point at a time: prefix k = the first k raw points in drawing order
(`airdraw.ml.prefix.prefix_strokes`), k = 1..N, each fully re-preprocessed and classified with the
live `LiveClassifier.classify()` (same call the app makes, so bit-identical inputs). Pen-up pauses
add no classifications (the drawing does not change), exactly as live. Not modelled: the pen-down
backfill (up to 3 points arrive in one frame -> live sees one classification where the replay sees up
to 3) and the pen-up tail drop (live: one extra classification of the shortened drawing).

Model: models/cnn_28_aug.pt through the ONNX fp32 backend (`backend="onnx"`, the live default),
batch 1 per prefix, 1 intra-op thread per worker process.

Sets:
  * air : the frozen air TEST set data/air (airdraw.ml.dataset.load_air with the model's classes,
          n = 90). Reported only; nothing is chosen on it. data/air_rounds (biased, the eval_air DEV
          set) is NOT used.
  * qd  : Quick, Draw! TEST split reference, `--qd-per-class` drawings per class, fixed seed
          (eval_early.load_qd_test, same sample as Day 5). QD ndjson is the SIMPLIFIED data: no time
          row and far fewer points per drawing (RDP eps 2 on 0..255) than raw air strokes, so one
          classification covers much more ink and "3 consecutive classifications" is a bigger
          fraction of the drawing. No time-in-seconds for QD.

Grid: threshold {0.5, 0.7, 0.9, 0.95, 0.99} x lock_frames {1, 3, 5}, plus the OLD rule exactly
(commit 459de12: only the TARGET builds a streak, top-1 == target and p >= 0.5 for 3 consecutive
classifications; wrong labels are never said), re-implemented in `old_rule_lock` because the new
Game says wrong words at 0.5 too.

Usage: .venv\\Scripts\\python.exe scripts/eval/eval_say_rule.py [--qd-per-class 50] [--workers N]
Outputs: results/calibration/say_rule_per_drawing.csv, results/calibration/say_rule.csv,
         results/calibration/say_rule.md
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # repo root: scripts/<stage>/<name>.py
sys.path.insert(0, str(ROOT))

from airdraw.game.rounds import PLAYING, Game  # noqa: E402
from airdraw.ml.prefix import n_points, prefix_strokes  # noqa: E402
from airdraw.paths import AIR, MODELS, RESULTS_CALIBRATION  # noqa: E402
from airdraw.stats import wilson  # noqa: E402

RESULTS = RESULTS_CALIBRATION
THRESHOLDS = (0.5, 0.7, 0.9, 0.95, 0.99)
LOCK_FRAMES = (1, 3, 5)
OLD_T, OLD_LF = 0.5, 3
TOPK = 3
CADENCE = ("one classification per new raw point (play.py classifies when the drawing changed, ~1 per "
           "camera frame while the pen is down); pen-up pauses add none; pen-down backfill / pen-up "
           "tail drop not modelled")


# ----------------------------------------------------------------------------- pure helpers (tested)
def point_times(strokes) -> list[float] | None:
    """t_ms of every raw point in drawing order, relative to the first point; None if any stroke has no t row."""
    ts = []
    for s in strokes:
        if s is None or len(s) < 2:
            continue
        m = min(len(r) for r in s)
        if m == 0:
            continue
        if len(s) < 3:
            return None
        ts.extend(float(t) for t in s[2][:m])
    if not ts:
        return None
    return [t - ts[0] for t in ts]


def topk(probs: np.ndarray, class_names, k: int = TOPK):
    """Same ordering as LiveClassifier.classify (stable argsort of -p)."""
    idx = np.argsort(-probs, kind="stable")[:k]
    return [(class_names[i], float(probs[i])) for i in idx]


def replay_game(probs: np.ndarray, class_names, target: str, threshold: float, lock_frames: int,
                times_ms=None) -> dict:
    """Drive the real `Game` with one classification per prefix (probs: (N, C), row k-1 = prefix k).

    Returns {"said": [{"label", "k", "t_ms", "p", "correct"}...], "k_target", "t_target_ms"}.
    `times_ms` (len N) are the classification times; None -> no time axis (t_ms = None).
    """
    g = Game(class_names, threshold=threshold, lock_frames=lock_frames)
    g.start(0.0, target=target)
    said = []
    for i in range(len(probs)):
        now = float(times_ms[i]) if times_ms is not None else float(i)
        g.update(now, topk(probs[i], class_names), i + 1)
        if len(g.ai_said) > len(said):
            e = g.ai_said[-1]
            said.append({"label": e["label"], "k": i + 1, "t_ms": e["t_ms"] if times_ms is not None else None,
                         "p": e["p"], "correct": e["correct"]})
        if g.state != PLAYING:
            break
    hit = next((e for e in said if e["correct"]), None)
    return {"said": said, "k_target": hit["k"] if hit else None,
            "t_target_ms": hit["t_ms"] if hit else None}


def old_rule_lock(probs: np.ndarray, class_names, target: str, threshold: float = OLD_T,
                  lock_frames: int = OLD_LF):
    """Day 3-6 rule (rounds.py at commit 459de12): streak of consecutive classifications with
    top-1 == target and p >= threshold; lock at streak >= lock_frames. Returns the 1-based prefix
    index k of the lock, or None."""
    streak = 0
    for i in range(len(probs)):
        name, p = topk(probs[i], class_names, 1)[0]
        streak = streak + 1 if (name == target and p >= threshold) else 0
        if streak >= lock_frames:
            return i + 1
    return None


def fmt_said(said, n: int, use_time: bool) -> str:
    """"house@1.2s>cat@3.4s" (time) or "house@12%>cat@40%" (fraction of points)."""
    if use_time:
        return ">".join(f"{e['label']}@{e['t_ms'] / 1000:.1f}s" for e in said)
    return ">".join(f"{e['label']}@{100 * e['k'] / n:.0f}%" for e in said)


# ----------------------------------------------------------------------------- classification (workers)
_W = {}


def _worker_init(path: str, backend: str):
    import torch
    torch.set_num_threads(1)
    from airdraw.ml.classifier import load_classifier
    _W["clf"] = load_classifier(path, backend=backend, threads=1)


def _worker_run(strokes) -> np.ndarray:
    """All one-point-step prefixes of one drawing -> (N, C) float32 softmax, via the live classify()."""
    clf = _W["clf"]
    n = n_points(strokes)
    out = np.empty((n, len(clf.class_names)), np.float32)
    for k in range(1, n + 1):
        clf.classify(prefix_strokes(strokes, k))
        out[k - 1] = clf.last_probs
    return out


# ----------------------------------------------------------------------------- summary
def q(vals, p):
    return float(np.percentile(vals, p)) if len(vals) else float("nan")


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    hit = [r for r in rows if r["said_target"]]
    k_hit = len(hit)
    fr = [r["frac_target"] for r in hit]
    ts = [r["t_target_s"] for r in hit if r["t_target_s"] != ""]
    nw = np.array([r["n_wrong"] for r in rows], float)
    k_any_wrong = int((nw >= 1).sum())
    k_wb = sum(r["wrong_before_target"] for r in rows)
    k_none = sum(r["said_nothing"] for r in rows)
    k_by50 = sum(1 for r in hit if r["frac_target"] <= 0.5 + 1e-9)
    k_final = sum(r["final_correct_conf"] for r in rows)
    pairs = Counter(p for r in rows for p in (r["wrong_pairs"].split(";") if r["wrong_pairs"] else []))
    out = {"n": n}
    for key, k in (("said_target", k_hit), ("said_target_by50", k_by50), ("any_wrong", k_any_wrong),
                   ("wrong_before_target", k_wb), ("said_nothing", k_none), ("final_correct_conf", k_final)):
        lo, hi = wilson(k, n)
        out[f"{key}_k"], out[key], out[f"{key}_lo"], out[f"{key}_hi"] = k, k / n, lo, hi
    out.update({"frac_median": q(fr, 50), "frac_q1": q(fr, 25), "frac_q3": q(fr, 75),
                "time_s_median": q(ts, 50), "time_s_q1": q(ts, 25), "time_s_q3": q(ts, 75),
                "wrong_mean": float(nw.mean()), "wrong_median": float(np.median(nw)), "wrong_max": int(nw.max()),
                "top_wrong_pairs": "; ".join(f"{p} x{c}" for p, c in pairs.most_common(5))})
    return out


def pct(v):
    return "-" if v != v else f"{100 * v:.1f}%"


def ci(s, key):
    return f"{pct(s[key])} [{pct(s[key + '_lo'])}, {pct(s[key + '_hi'])}]"


def iqr(s, key, scale=1.0, fmt="{:.0f}", unit=""):
    if s[f"{key}_median"] != s[f"{key}_median"]:
        return "-"
    f = lambda v: fmt.format(v * scale) + unit
    return f"{f(s[key + '_median'])} ({f(s[key + '_q1'])}-{f(s[key + '_q3'])})"


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(MODELS / "cnn_28_aug.pt"))
    ap.add_argument("--backend", default="onnx", help="live default: onnx (fp32)")
    ap.add_argument("--air", default=str(AIR), help="frozen air TEST set (report only)")
    ap.add_argument("--qd-per-class", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    args = ap.parse_args()
    T0 = time.perf_counter()

    from airdraw.ml.classifier import load_classifier
    from airdraw.ml.dataset import load_air
    from scripts.eval.eval_early import load_qd_test

    clf = load_classifier(args.model, backend=args.backend, threads=1)
    names = list(clf.class_names)
    air = [{"id": r["file"], "word": r["word"], "drawing": r["drawing"]} for r in load_air(Path(args.air), names)]
    qd = load_qd_test(args.qd_per_class, args.seed) if args.qd_per_class > 0 else []
    qd = [r for r in qd if r["word"] in names]
    sets = {"air": air, "qd": qd} if qd else {"air": air}
    for s, recs in sets.items():
        ns = [n_points(r["drawing"]) for r in recs]
        print(f"{s}: {len(recs)} drawings, {sum(ns)} classifications (median {np.median(ns):.0f} points/drawing)")

    probs, secs = {}, {}
    with Pool(args.workers, initializer=_worker_init, initargs=(args.model, args.backend)) as pool:
        for s, recs in sets.items():
            t = time.perf_counter()
            # longest first for load balance, results put back in order
            order = sorted(range(len(recs)), key=lambda i: -n_points(recs[i]["drawing"]))
            res = pool.map(_worker_run, [recs[i]["drawing"] for i in order], chunksize=1 if s == "air" else 4)
            probs[s] = [None] * len(recs)
            for i, p in zip(order, res):
                probs[s][i] = p
            secs[s] = time.perf_counter() - t
            print(f"{s}: classified in {secs[s]:.1f}s")

    # equivalence spot check: worker probs == a fresh classify() in this process (same backend)
    eq = []
    for s in sets:
        r, p = sets[s][0], probs[s][0]
        for k in sorted({1, len(p) // 2 + 1, len(p)}):
            clf.classify(prefix_strokes(r["drawing"], k))
            eq.append(float(np.abs(clf.last_probs - p[k - 1]).max()))
    print(f"replay vs direct classify(): max |dp| = {max(eq):.2e}")

    # ---- run the rules
    t_rules = time.perf_counter()
    per_rows = []
    groups: dict[tuple, list] = {}
    for s, recs in sets.items():
        for r, P in zip(recs, probs[s]):
            n = len(P)
            times = point_times(r["drawing"]) if s == "air" else None
            use_time = times is not None
            final = topk(P[-1], names, 1)[0]
            base = {"set": s, "id": r["id"], "target": r["word"], "n_points": n,
                    "duration_s": round(times[-1] / 1000, 3) if use_time else "",
                    "final_top1": final[0], "final_p": round(final[1], 5)}
            cells = [("say_any", t, lf) for t in THRESHOLDS for lf in LOCK_FRAMES] + [("old_target_only", OLD_T, OLD_LF)]
            for rule, t, lf in cells:
                if rule == "say_any":
                    out = replay_game(P, names, r["word"], t, lf, times)
                    said = out["said"]
                    k_t = out["k_target"]
                else:
                    k_t = old_rule_lock(P, names, r["word"], t, lf)
                    said = [] if k_t is None else [{"label": r["word"], "k": k_t, "correct": True,
                                                   "t_ms": times[k_t - 1] if use_time else None}]
                wrong = [e for e in said if not e["correct"]]
                row = {**base, "rule": rule, "threshold": t, "lock_frames": lf,
                       "said_seq": fmt_said(said, n, True) if use_time else "",
                       "said_seq_frac": fmt_said(said, n, False),
                       "said_target": int(k_t is not None),
                       "k_target": "" if k_t is None else k_t,
                       "frac_target": "" if k_t is None else round(k_t / n, 5),
                       "t_target_s": "" if (k_t is None or not use_time) else round(times[k_t - 1] / 1000, 3),
                       "n_said": len(said), "n_wrong": len(wrong),
                       "wrong_before_target": int(k_t is not None and len(wrong) > 0),
                       "said_nothing": int(len(said) == 0),
                       "wrong_pairs": ";".join(f"{r['word']}->{e['label']}" for e in wrong),
                       "final_correct_conf": int(final[0] == r["word"] and final[1] >= t)}
                per_rows.append(row)
                groups.setdefault((s, rule, t, lf), []).append(row)
    t_rules = time.perf_counter() - t_rules

    summ = []
    for (s, rule, t, lf), rows in groups.items():
        summ.append({"set": s, "rule": rule, "threshold": t, "lock_frames": lf, **summarize(rows)})

    # single-shot view at the last point (calibration.py style) for the sanity check
    single = {}
    for s in sets:
        P = np.stack([p[-1] for p in probs[s]])
        y = np.array([names.index(r["word"]) for r in sets[s]])
        conf, pred = P.max(1), P.argmax(1)
        for t in THRESHOLDS:
            m = conf >= t
            kc = int((pred[m] == y[m]).sum())
            single[(s, t)] = (int(m.sum()), kc, len(y))

    # ---- write CSVs
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "say_rule_per_drawing.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_rows[0]))
        w.writeheader()
        w.writerows(per_rows)
    with open(RESULTS / "say_rule.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]))
        w.writeheader()
        for r in summ:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})

    # ---- markdown
    S = {(r["set"], r["rule"], r["threshold"], r["lock_frames"]): r for r in summ}
    runtime = time.perf_counter() - T0
    md = ["## AI 'says a word' rule: point-by-point replay of finished drawings", "",
          f"Model `{Path(args.model).stem}`, backend `{args.backend}` (live default), driven through the real "
          "`airdraw.game.rounds.Game` (any label is said once top-1 at p >= t for L consecutive classifications, "
          "each label once, the target ends the round). "
          f"Cadence: {CADENCE}. Air = frozen TEST set data/air (n = {len(air)}, report only); "
          + (f"QD = Quick, Draw! test split, {args.qd_per_class}/class, seed {args.seed} (n = {len(qd)}; simplified "
             "strokes: no time, much sparser points than raw air, so one classification = more ink). " if qd else "")
          + "Wilson 95% CIs. Fraction = points drawn when the target is said / all points; time = seconds since "
          "the first point (pen-up pauses included). IQR in brackets (q1-q3) over the drawings where the target was said.", ""]

    def table(s, title):
        md.extend([f"**{title}**", "",
                   "| rule | t | L | says target [95% CI] | by 50% drawn | frac drawn at target, median (IQR) "
                   "| time s, median (IQR) | wrong words mean / median / max | >= 1 wrong [95% CI] "
                   "| wrong before target | says nothing | top wrong pairs |",
                   "|---|---|---|---|---|---|---|---|---|---|---|---|"])
        keys = [k for k in S if k[0] == s]
        keys.sort(key=lambda k: (k[1] != "say_any", k[3], k[2]))
        for k in keys:
            r = S[k]
            md.append(f"| {'new (say any)' if k[1] == 'say_any' else '**old (target only)**'} | {k[2]} | {k[3]} | "
                      f"{ci(r, 'said_target')} | {pct(r['said_target_by50'])} | {iqr(r, 'frac', 100, '{:.0f}', '%')} | "
                      f"{iqr(r, 'time_s', 1, '{:.1f}') if s == 'air' else '-'} | "
                      f"{r['wrong_mean']:.2f} / {r['wrong_median']:.0f} / {r['wrong_max']} | {ci(r, 'any_wrong')} | "
                      f"{pct(r['wrong_before_target'])} | {pct(r['said_nothing'])} | {r['top_wrong_pairs'] or '-'} |")
        md.append("")

    # headline: air, L = 3
    md.extend(["**Headline: air TEST, L = 3 (live default), new rule vs the old rule**", "",
               "| rule | t | says target [95% CI] | frac drawn median (IQR) | time s median (IQR) "
               "| wrong words mean | >= 1 wrong [95% CI] | wrong before target | says nothing |",
               "|---|---|---|---|---|---|---|---|---|"])
    for t in THRESHOLDS:
        r = S[("air", "say_any", t, 3)]
        md.append(f"| new | {t} | {ci(r, 'said_target')} | {iqr(r, 'frac', 100, '{:.0f}', '%')} | "
                  f"{iqr(r, 'time_s', 1, '{:.1f}')} | {r['wrong_mean']:.2f} | {ci(r, 'any_wrong')} | "
                  f"{pct(r['wrong_before_target'])} | {pct(r['said_nothing'])} |")
    r = S[("air", "old_target_only", OLD_T, OLD_LF)]
    md.extend([f"| old (target only) | 0.5 | {ci(r, 'said_target')} | {iqr(r, 'frac', 100, '{:.0f}', '%')} | "
               f"{iqr(r, 'time_s', 1, '{:.1f}')} | (never says wrong words) | - | - | {pct(r['said_nothing'])} |", ""])
    table("air", "Air TEST, full grid")
    if qd:
        table("qd", "Quick, Draw! test reference, full grid (fraction axis only)")

    # sanity check
    md.extend(["**Sanity check (L = 1, last point vs single-shot calibration view):** single-shot = the finished "
               "drawing classified once, top-1 == target with p >= t (= coverage x selective accuracy in "
               "`calibration.md`). The replay must say the target in at least those drawings (it may say it "
               "earlier, or say it at a prefix even if the finished drawing is wrong).", "",
               "| set | t | single-shot coverage | selective acc | single-shot correct & confident | replay L=1 says target "
               "| final correct & confident but NOT said (must be 0) |", "|---|---|---|---|---|---|---|"])
    sanity_ok = True
    for s in sets:
        for t in THRESHOLDS:
            m, kc, n = single[(s, t)]
            rows = groups[(s, "say_any", t, 1)]
            bad = sum(1 for r in rows if r["final_correct_conf"] and not r["said_target"])
            sanity_ok &= bad == 0
            md.append(f"| {s} | {t} | {m}/{n} = {pct(m / n)} | {pct(kc / m) if m else '-'} | {kc}/{n} | "
                      f"{sum(r['said_target'] for r in rows)}/{n} | {bad} |")
    md.append("")
    md.append(f"Replay probabilities vs a fresh `classify()` in the main process: max |dp| = {max(eq):.1e}. "
              f"Sanity {'PASS' if sanity_ok else 'FAIL'}.")
    md.append("")

    # plain-language reading (filled from the numbers)
    a95, a50 = S[("air", "say_any", 0.95, 3)], S[("air", "say_any", 0.5, 3)]
    old = S[("air", "old_target_only", OLD_T, OLD_LF)]
    md.extend(["**Plain-language reading (air TEST, L = 3):**", "",
               f"1. Old rule (target only, 0.5 x 3): the AI would have locked on {pct(old['said_target'])} of the "
               f"drawings, at a median {pct(old['frac_median'])} of the points ({old['time_s_median']:.1f} s).",
               f"2. New rule at 0.95 x 3: it says the target on {pct(a95['said_target'])} [{pct(a95['said_target_lo'])}, "
               f"{pct(a95['said_target_hi'])}], at a median {pct(a95['frac_median'])} of the points "
               f"({a95['time_s_median']:.1f} s) vs {pct(old['said_target'])} at {pct(old['frac_median'])} "
               f"({old['time_s_median']:.1f} s) for the old lock; it never says the target on "
               f"{a95['n'] - a95['said_target_k']}/{a95['n']} drawings.",
               f"3. On the way it blurts {a95['wrong_mean']:.2f} wrong words per drawing on average; "
               f"{pct(a95['any_wrong'])} of drawings get at least one, {pct(a95['wrong_before_target'])} get a wrong "
               f"word before the right one, and it says nothing at all on {pct(a95['said_nothing'])}.",
               f"4. The same say-anything rule at 0.5 x 3 would say the target on {pct(a50['said_target'])} but blurt "
               f"{a50['wrong_mean']:.2f} wrong words per drawing ({pct(a50['any_wrong'])} with >= 1): the threshold "
               "trades early, frequent wins for fewer false shouts.",
               "5. These are finished drawings replayed without a human racing: live rounds end earlier when the "
               "friend guesses, so these rates are an upper bound on AI wins and on wrong words heard.", "",
               "**Caveats:** (a) a replay of FINISHED drawings has no human racing and the drawer cannot react to "
               "the AI's wrong words (live, a drawer may add detail after a wrong shout); (b) live rounds end "
               "earlier when the human guesses, so the AI's win rate and wrong-word counts here are upper bounds "
               "for a given drawing; (c) the cadence is one classification per raw point (see above), the pen-down "
               "backfill (up to 3 points per classification) means live streaks can need slightly more ink than "
               "here; (d) the air test "
               "drawings were drawn without live feedback for this rule, and `data/air_rounds/` (biased: the "
               "player adapted to the live guesses) is deliberately not mixed in; (e) QD points are simplified and "
               "sparse, so QD fractions are not comparable 1:1 with air; (f) n = 90 air drawings: read the CIs.", "",
               f"Runtime: {runtime:.0f}s total (classification "
               + ", ".join(f"{s} {secs[s]:.0f}s" for s in secs)
               + f" on {args.workers} worker processes, 1 thread each; rules {t_rules:.0f}s).", ""])
    (RESULTS / "say_rule.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"wrote {RESULTS / 'say_rule_per_drawing.csv'}\n      {RESULTS / 'say_rule.csv'}\n      {RESULTS / 'say_rule.md'}")
    if not sanity_ok:
        raise SystemExit("sanity check FAILED")


if __name__ == "__main__":
    main()
