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

Reaction-delay axis (the optional `--ai-delay` reaction delay, independent of the difficulty levels, which
are models): the real `Game` with `say_delay_ms` in DELAYS_S at 0.95 x 3 on the air TEST set only, `tick(t)`
before every classification at the saved point times so a pending say fires at its due time (also across
pen-up pauses: it is stamped at the due time, not at the next point). A say still pending after the LAST
point is reported separately ("would say after the last point": live the drawer would still be there).
Written to results/calibration/difficulty<tag>.md / .csv; the say_rule.* outputs above are unchanged by it.

Output tag: `--tag` is appended to every output stem (say_rule<tag>.md, ...). With the default model and no
tag the documented files are written; with another `--model` and no `--tag` the tag defaults to
"_<model stem>", so a rung run never overwrites the documented files.

Usage: .venv\\Scripts\\python.exe scripts/eval/eval_say_rule.py [--qd-per-class 50] [--workers N] [--difficulty-only]
                                         [--model models/X.pt] [--tag _X] [--no-delay]
       .venv\\Scripts\\python.exe scripts/eval/eval_say_rule.py --levels-table   (combine the per-rung runs)
       .venv\\Scripts\\python.exe scripts/eval/eval_say_rule.py --matched-table  (REJECTED experiment, earlier models)
Outputs: results/calibration/say_rule_per_drawing<tag>.csv, results/calibration/say_rule<tag>.csv,
         results/calibration/say_rule<tag>.md, results/calibration/difficulty<tag>.csv,
         results/calibration/difficulty<tag>.md (--difficulty-only: air only, just the two difficulty files;
         --no-delay: no difficulty files); --levels-table: results/calibration/levels_say_rule.md / .csv;
         --matched-table: results/calibration/levels_say_rule_matched.md / .csv (REJECTED experiment: the
         EARLIER level models N = 26 / 70 + cnn_28_aug, scripts/eval/level_thresholds.py MODELS_REJECTED, at the
         thresholds of results/calibration/level_thresholds.csv, air only)
"""
from __future__ import annotations

import argparse
import csv
import os
import re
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
from airdraw.paths import AIR, MODELS, RESULTS_CALIBRATION, rel  # noqa: E402
from airdraw.stats import wilson  # noqa: E402

RESULTS = RESULTS_CALIBRATION
THRESHOLDS = (0.5, 0.7, 0.9, 0.95, 0.99)
LOCK_FRAMES = (1, 3, 5)
OLD_T, OLD_LF = 0.5, 3
TOPK = 3
DELAYS_S = (0, 1, 2, 3, 4, 6)  # reaction delays replayed (s)
DELAY_T, DELAY_LF = 0.95, 3     # the live say rule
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


def replay_delay(probs: np.ndarray, class_names, target: str, threshold: float, lock_frames: int,
                 delay_ms: float, times_ms) -> dict:
    """Drive the real `Game` with a reaction delay: before classification k (at times_ms[k-1]) `tick` fires
    any pending say that came due (stamped at its due time), then `update` feeds the classification.

    Returns {"said": [{"label", "t_ms", "t_decided_ms", "k_decided", "correct"}...], "target": the target
    entry or None, "n_cancelled", "pending_end": None or {"label", "correct", "t_decided_ms", "due_ms",
    "k_decided"} (a say still pending after the last point)}.
    """
    g = Game(class_names, threshold=threshold, lock_frames=lock_frames, say_delay_ms=delay_ms)
    g.start(0.0, target=target)
    said = []
    k_of = {}  # label -> prefix k at which its latest pending say was armed (one pending at a time, each
    #            label said once, so the latest arming of a label is the one that can fire)
    last_pending = None
    for i in range(len(probs)):
        now = float(times_ms[i])
        g.tick(now)
        if g.state == PLAYING:
            g.update(now, topk(probs[i], class_names), i + 1)
            if g.pending is not None and g.pending is not last_pending:
                k_of[g.pending["label"]] = i + 1
            last_pending = g.pending
        while len(g.ai_said) > len(said):
            e = g.ai_said[len(said)]
            delayed = "t_decided_ms" in e
            # delay 0: said in this very update (k = i + 1); delayed: the k at which it was armed
            said.append({"label": e["label"], "t_ms": e["t_ms"], "t_decided_ms": e.get("t_decided_ms", e["t_ms"]),
                         "k_decided": k_of.get(e["label"]) if delayed else i + 1, "correct": e["correct"]})
        if g.state != PLAYING:
            break
    pend = None
    if g.state == PLAYING and g.pending is not None:
        pd = g.pending
        pend = {"label": pd["label"], "correct": pd["label"] == target, "t_decided_ms": pd["t_decided_ms"],
                "due_ms": pd["due_ms"], "k_decided": k_of.get(pd["label"])}
    return {"said": said, "target": next((e for e in said if e["correct"]), None),
            "n_cancelled": g.n_say_cancelled, "pending_end": pend}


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


# ----------------------------------------------------------------------------- reaction-delay axis (--ai-delay)
def difficulty_rows(air, air_probs, names) -> list[dict]:
    """Per-drawing rows for every delay in DELAYS_S (air TEST, 0.95 x 3)."""
    rows = []
    for d in DELAYS_S:
        for r, P in zip(air, air_probs):
            times = point_times(r["drawing"])
            if times is None:
                continue
            n = len(P)
            out = replay_delay(P, names, r["word"], DELAY_T, DELAY_LF, 1000.0 * d, times)
            tg, pe = out["target"], out["pending_end"]
            wrong = [e for e in out["said"] if not e["correct"]]
            rows.append({
                "delay_s": d, "id": r["id"], "target": r["word"], "n_points": n,
                "duration_s": round(times[-1] / 1000, 3),
                "said_target": int(tg is not None),
                "t_target_s": "" if tg is None else round(tg["t_ms"] / 1000, 3),
                "t_decided_s": "" if tg is None else round(tg["t_decided_ms"] / 1000, 3),
                "frac_decided": "" if tg is None or tg["k_decided"] is None else round(tg["k_decided"] / n, 5),
                "n_wrong": len(wrong), "n_cancelled": out["n_cancelled"],
                "pending_end": int(pe is not None), "pending_end_target": int(pe is not None and pe["correct"]),
                "pending_end_due_after_last_s": "" if pe is None else round((pe["due_ms"] - times[-1]) / 1000, 3),
                # when the target is (or, pending at the end, would be) said: live-relevant if the drawer stays
                "t_say_or_due_s": (round(tg["t_ms"] / 1000, 3) if tg is not None else
                                   round(pe["due_ms"] / 1000, 3) if pe is not None and pe["correct"] else ""),
                "said_seq": fmt_said(out["said"], n, True),
            })
    return rows


def difficulty_summary(rows) -> list[dict]:
    out = []
    for d in DELAYS_S:
        rs = [r for r in rows if r["delay_s"] == d]
        n = len(rs)
        hit = [r for r in rs if r["said_target"]]
        k = len(hit)
        lo, hi = wilson(k, n)
        kp = sum(r["pending_end_target"] for r in rs)
        lo2, hi2 = wilson(k + kp, n)
        nw = np.array([r["n_wrong"] for r in rs], float)
        kw = int((nw >= 1).sum())
        wlo, whi = wilson(kw, n)
        ts = [r["t_target_s"] for r in hit]
        tsd = [r["t_say_or_due_s"] for r in rs if r["t_say_or_due_s"] != ""]
        tdec = [r["t_decided_s"] for r in hit]
        fr = [r["frac_decided"] for r in hit if r["frac_decided"] != ""]
        out.append({
            "delay_s": d, "threshold": DELAY_T, "lock_frames": DELAY_LF, "n": n,
            "said_target_k": k, "said_target": k / n, "said_target_lo": lo, "said_target_hi": hi,
            "pending_end_target_k": kp, "said_or_pending_target_k": k + kp, "said_or_pending_target": (k + kp) / n,
            "said_or_pending_target_lo": lo2, "said_or_pending_target_hi": hi2,
            "time_s_median": q(ts, 50), "time_s_q1": q(ts, 25), "time_s_q3": q(ts, 75),
            "decided_s_median": q(tdec, 50),
            "say_or_due_s_median": q(tsd, 50), "say_or_due_s_q1": q(tsd, 25), "say_or_due_s_q3": q(tsd, 75),
            "frac_decided_median": q(fr, 50), "frac_decided_q1": q(fr, 25), "frac_decided_q3": q(fr, 75),
            "wrong_mean": float(nw.mean()), "any_wrong_k": kw, "any_wrong": kw / n, "any_wrong_lo": wlo,
            "any_wrong_hi": whi,
            "cancelled_mean": float(np.mean([r["n_cancelled"] for r in rs])),
            "cancelled_total": int(sum(r["n_cancelled"] for r in rs)),
            "pending_end_k": int(sum(r["pending_end"] for r in rs)),
        })
    return out


def write_difficulty(summ, model, backend, n_air, ref95, results=RESULTS, tag: str = "") -> list[str]:
    """difficulty<tag>.csv (summary per delay) + difficulty<tag>.md. `ref95` = the say_any 0.95 x 3 air summary
    of the main grid (or None): the delay-0 row must reproduce it."""
    results.mkdir(parents=True, exist_ok=True)
    with open(results / f"difficulty{tag}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]))
        w.writeheader()
        for r in summ:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
    d0 = summ[0]
    md = ["## Optional AI reaction delay (`--ai-delay`): replay (air TEST)", "",
          f"Model `{model}`, backend `{backend}`. The real `airdraw.game.rounds.Game` with the live say rule "
          f"({DELAY_T} x {DELAY_LF}: top-1 at p >= {DELAY_T} for {DELAY_LF} consecutive classifications) and "
          "a reaction delay `say_delay_ms`: the AI decides, then says the word that much later; a new "
          "classification with another top-1 (or empty) cancels the pending say, a dip below the threshold of "
          "the same label does not. Driven point by point at the saved point times of the frozen air TEST set "
          f"(n = {n_air}, data/air, report only, nothing tuned on it), `tick(t)` before every classification so a "
          "pending say fires at its due time, also across pen-up pauses. "
          f"Cadence: {CADENCE}. Times in seconds since the first point; Wilson 95% CIs; IQR = q1-q3 over the "
          "drawings where the target was said.", "",
          "| delay s | says target [95% CI] | + pending at end (would say after the last point) "
          "| says or would say [95% CI] | time to target s, median (IQR) | says or would say at s, median (IQR) "
          "| decided at s, median "
          "| frac drawn at decision, median (IQR) | wrong words mean | >= 1 wrong [95% CI] "
          "| cancelled pending says / drawing | pending at end (any word) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in summ:
        dec = r["decided_s_median"]
        md.append(f"| {r['delay_s']} | {ci(r, 'said_target')} | {r['pending_end_target_k']} | "
                  f"{ci(r, 'said_or_pending_target')} | {iqr(r, 'time_s', 1, '{:.1f}')} | "
                  f"{iqr(r, 'say_or_due_s', 1, '{:.1f}')} | "
                  f"{'-' if dec != dec else f'{dec:.1f}'} | "
                  f"{iqr(r, 'frac_decided', 100, '{:.0f}', '%')} | {r['wrong_mean']:.2f} | {ci(r, 'any_wrong')} | "
                  f"{r['cancelled_mean']:.2f} | {r['pending_end_k']} |")
    md.append("")
    if ref95 is not None:
        same = (d0["said_target_k"] == ref95["said_target_k"] and abs(d0["wrong_mean"] - ref95["wrong_mean"]) < 1e-9
                and (d0["time_s_median"] == ref95["time_s_median"]
                     or (d0["time_s_median"] != d0["time_s_median"] and ref95["time_s_median"] != ref95["time_s_median"])))
        md.extend([f"Sanity: delay 0 = the say_any 0.95 x 3 air row of `say_rule.md` (says target "
                   f"{ref95['said_target_k']}/{ref95['n']}, time median {ref95['time_s_median']:.1f} s, wrong words "
                   f"{ref95['wrong_mean']:.2f}): {'PASS' if same else 'FAIL'}.", ""])
    md.extend([
        "Columns: 'says target' = said before the finished drawing ends; 'pending at end' = decided on the "
        "target but the drawing ended within the delay; 'time to target' is over the drawings where it was said "
        "in time only (survivor bias: long delays drop the drawings that end soon after the decision, so this "
        "median understates the delay's effect); 'says or would say at' adds the due time of the pending-at-end "
        "target (decided + delay), the live-relevant time if the drawer simply stays; 'decided at' = when the "
        "AI made up its mind (said-in-time drawings).", "",
        "**Reading:** a delay moves the AI's say later by about the delay itself, but not exactly: during the "
        "delay the drawing goes on, and a new top-1 cancels the decided word (the AI 'changes its mind'), which "
        "can cost it the target (if the target is cancelled and never re-armed) or save it a wrong word (a "
        "wrong word is cancelled before it is said). The time to target is measured from the first point, so "
        "it already includes the delay.", "",
        "**Caveats:** (a) FINISHED drawings, no human racing: live the human can win during the delay, which is "
        "the point of the delay, so these are the AI's upper bounds per drawing; (b) a say still pending after "
        "the last point is counted separately ('would say after the last point'): live the drawer would still "
        "be there (and might keep drawing), the replay just ends; (c) the drawer cannot react to the AI here "
        "(live a wrong word or the thinking dots may change how they draw); (d) n = 90 air drawings: read the "
        "CIs; (e) cadence as stated above (one classification per raw point); (f) the delay is an optional "
        "setting (`--ai-delay`), not a difficulty level; no live rounds with it, nothing here is verified live.", ""])
    (results / f"difficulty{tag}.md").write_text("\n".join(md), encoding="utf-8")
    return md


# ----------------------------------------------------------------------------- learning-curve levels
def levels_table(results=RESULTS):
    """One row per ladder rung (results/training/learning_curve.csv order) plus the copied level files:
    the say_any 0.95 x 3 air TEST row of each say_rule<tag>.csv. Written to levels_say_rule.md / .csv."""
    from airdraw.paths import RESULTS_TRAINING

    with open(RESULTS_TRAINING / "learning_curve.csv", encoding="utf-8") as f:
        curve = list(csv.DictReader(f))
    entries = [(r["model"], r["train_per_class"], r["level"], r["qd_val_top1"]) for r in curve]
    by_level = {r["level"]: r for r in curve if r["level"]}
    for lv in ("normal", "easy"):  # the copies must replay identically to their source rung
        if lv in by_level:
            entries.append((f"cnn_28_{lv}", by_level[lv]["train_per_class"], f"{lv} (copy)", by_level[lv]["qd_val_top1"]))
    rows = []
    for stem, npc, lv, val in entries:
        f = results / ("say_rule.csv" if stem == "cnn_28_aug" else f"say_rule_{stem}.csv")
        if not f.exists():
            print(f"missing {f}, skipped")
            continue
        with open(f, encoding="utf-8") as fh:
            s = next(r for r in csv.DictReader(fh) if r["set"] == "air" and r["rule"] == "say_any"
                     and float(r["threshold"]) == DELAY_T and int(r["lock_frames"]) == DELAY_LF)
        fl = {k: float(v) for k, v in s.items() if k not in ("set", "rule", "top_wrong_pairs")}
        head = f.with_suffix(".md").read_text(encoding="utf-8")
        m = re.search(r"backend `([^`]+)`", head)
        rows.append({"model": stem, "backend": m.group(1) if m else "?", "train_per_class": int(npc), "level": lv,
                     "qd_val_top1": float(val),
                     "n": int(fl["n"]), "said_target_k": int(fl["said_target_k"]), "said_target": fl["said_target"],
                     "said_target_lo": fl["said_target_lo"], "said_target_hi": fl["said_target_hi"],
                     "time_s_median": fl["time_s_median"], "frac_median": fl["frac_median"],
                     "wrong_mean": fl["wrong_mean"], "any_wrong_k": int(fl["any_wrong_k"]), "any_wrong": fl["any_wrong"],
                     "any_wrong_lo": fl["any_wrong_lo"], "any_wrong_hi": fl["any_wrong_hi"],
                     "wrong_before_target": fl["wrong_before_target"],
                     "said_nothing_k": int(fl["said_nothing_k"]), "said_nothing": fl["said_nothing"],
                     "said_nothing_lo": fl["said_nothing_lo"], "said_nothing_hi": fl["said_nothing_hi"],
                     "top_wrong_pairs": s["top_wrong_pairs"]})
    with open(results / "levels_say_rule.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
    md = ["## AI say rule per learning-curve rung (air TEST, 0.95 x 3)", "",
          "Each rung of `results/training/learning_curve.md` replayed point by point through the real "
          "`airdraw.game.rounds.Game` by `scripts/eval/eval_say_rule.py --model models/<rung>.pt`. Backend per row: "
          "the ladder rungs run on torch (they have no .onnx), the live files (cnn_28_aug = the documented "
          "`say_rule.csv`, cnn_28_normal / cnn_28_easy = copies of their rung) on ONNX fp32 as live; each "
          "'(copy)' row must equal its source rung, which doubles as a torch-vs-ONNX check of the whole replay. "
          "Rule: top-1 at p >= "
          f"{DELAY_T} for {DELAY_LF} consecutive classifications, any label, each once, the target ends the round. "
          f"Cadence: {CADENCE}. Frozen air TEST set data/air, report only (the levels were chosen on QD validation). "
          "Wilson 95% CIs; medians over the drawings where the target was said. FINISHED drawings, no human "
          "racing: upper bounds on AI wins and wrong words heard.", "",
          "| level | N / class | backend | QD val top-1 | says target [95% CI] | time to target s, median "
          "| frac drawn at target, median | wrong words / drawing | >= 1 wrong [95% CI] | wrong before target "
          "| says nothing [95% CI] | top wrong pairs |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        tm = r["time_s_median"]
        md.append(f"| {('**' + r['level'] + '**') if r['level'] else ''} | {r['train_per_class']} | {r['backend']} | "
                  f"{pct(r['qd_val_top1'])} | {ci(r, 'said_target')} | "
                  f"{'-' if tm != tm else f'{tm:.1f}'} | "
                  f"{pct(r['frac_median'])} | {r['wrong_mean']:.2f} | {ci(r, 'any_wrong')} | "
                  f"{pct(r['wrong_before_target'])} | {ci(r, 'said_nothing')} | {r['top_wrong_pairs'] or '-'} |")
    md.append("")
    (results / "levels_say_rule.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


# ----------------------------------------------------------------------------- per-level thresholds (matched)
def air_rule_rows(air, air_probs, names, t: float, lf: int) -> list[dict]:
    """Per-drawing say_any rows (the fields `summarize` reads) for one threshold x lock_frames on air."""
    rows = []
    for r, P in zip(air, air_probs):
        n = len(P)
        times = point_times(r["drawing"])
        out = replay_game(P, names, r["word"], t, lf, times)
        said, k_t = out["said"], out["k_target"]
        wrong = [e for e in said if not e["correct"]]
        final = topk(P[-1], names, 1)[0]
        rows.append({"id": r["id"], "target": r["word"], "n_points": n,
                     "said_seq": fmt_said(said, n, times is not None),
                     "said_target": int(k_t is not None),
                     "frac_target": "" if k_t is None else round(k_t / n, 5),
                     "t_target_s": "" if (k_t is None or times is None) else round(times[k_t - 1] / 1000, 3),
                     "n_wrong": len(wrong), "wrong_before_target": int(k_t is not None and len(wrong) > 0),
                     "said_nothing": int(len(said) == 0),
                     "wrong_pairs": ";".join(f"{r['word']}->{e['label']}" for e in wrong),
                     "final_correct_conf": int(final[0] == r["word"] and final[1] >= t)})
    return rows


def matched_table(air_path, backend: str, workers: int, results=RESULTS):
    """REJECTED experiment, kept as a negative result: each EARLIER level model (the rungs of
    scripts/eval/level_thresholds.py MODELS_REJECTED: N = 26 / 70 + cnn_28_aug, NOT difficulty.LEVELS) at the
    thresholds of results/calibration/level_thresholds.csv (matched eagerness, chosen on QD validation), plus
    the 50% / 60% coverage reference rows for easy / normal and a fixed-0.95 check row per level that must equal
    the existing say_rule[_<rung>].csv air row. Backend: `backend` when the model has that ONNX file, else torch
    (the rungs have no .onnx). Air TEST only, report only. Written to levels_say_rule_matched.md / .csv."""
    from airdraw.ml.classifier import load_classifier, onnx_path
    from airdraw.ml.dataset import load_air
    from scripts.eval.level_thresholds import MODELS_REJECTED

    lf = 3
    with open(results / "level_thresholds.csv", encoding="utf-8") as f:
        thr_rows = list(csv.DictReader(f))
    by = {(r["rule"], r["level"]): r for r in thr_rows}
    out_rows, checks = [], []
    t0 = time.perf_counter()
    for lv, pt in MODELS_REJECTED.items():
        if by[("matched", lv)]["model"] != pt.stem:
            raise SystemExit(f"{lv}: level_thresholds.csv was computed for {by[('matched', lv)]['model']}, "
                             f"not {pt.stem}: rerun scripts/eval/level_thresholds.py")
        mt = float(by[("matched", lv)]["threshold"])
        path = str(pt)
        be = backend if (backend == "torch" or onnx_path(pt, backend).exists()) else "torch"
        names = list(load_classifier(path, backend=be, threads=1).class_names)
        air = [{"id": r["file"], "word": r["word"], "drawing": r["drawing"]} for r in load_air(Path(air_path), names)]
        with Pool(workers, initializer=_worker_init, initargs=(path, be)) as pool:
            order = sorted(range(len(air)), key=lambda i: -n_points(air[i]["drawing"]))
            res = pool.map(_worker_run, [air[i]["drawing"] for i in order], chunksize=1)
        probs = [None] * len(air)
        for i, p in zip(order, res):
            probs[i] = p
        print(f"{lv}: {pt.name} ({be}) classified {len(air)} air drawings ({time.perf_counter() - t0:.0f}s)")
        cells = [("matched", mt, by[("matched", lv)])]
        if lv != "hard":
            cells += [(rule, float(by[(rule, lv)]["threshold"]), by[(rule, lv)]) for rule in ("ref50", "ref60")]
        cells += [("fixed 0.95 (check)", 0.95, None)]
        for rule, t, tr in cells:
            summ = summarize(air_rule_rows(air, probs, names, t, lf))
            row = {"level": lv, "model": Path(path).stem, "backend": be, "rule": rule, "threshold": t,
                   "lock_frames": lf,
                   "val_coverage": float(tr["coverage"]) if tr else float("nan"),
                   "val_selective_acc": float(tr["selective_acc"]) if tr else float("nan"), **summ}
            out_rows.append(row)
            if rule.startswith("fixed"):
                ref = results / ("say_rule.csv" if pt.stem == "cnn_28_aug" else f"say_rule_{pt.stem}.csv")
                with open(ref, encoding="utf-8") as fh:
                    e = next(r for r in csv.DictReader(fh) if r["set"] == "air" and r["rule"] == "say_any"
                             and float(r["threshold"]) == 0.95 and int(r["lock_frames"]) == lf)
                ok = (int(e["said_target_k"]) == summ["said_target_k"]
                      and abs(float(e["wrong_mean"]) - summ["wrong_mean"]) < 1e-4
                      and int(e["said_nothing_k"]) == summ["said_nothing_k"])
                checks.append((lv, ref.name, ok))

    with open(results / "levels_say_rule_matched.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
        w.writeheader()
        for r in out_rows:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
    n = out_rows[0]["n"]
    models = ", ".join(f"{r['level']} = `{r['model']}` ({r['backend']})" for r in out_rows
                       if r["rule"] == "matched")
    md = ["## REJECTED: AI say rule per level at its OWN threshold (matched eagerness), air TEST replay", "",
          f"**Negative result, not the current design.** Models: {models}: the EARLIER level models (rejected "
          "QD-accuracy-band choice, N = 26 / 70 per class), not the current `airdraw/game/difficulty.py` levels. "
          "Rejected because easy says several wrong words per drawing and both weak levels blurt words early and "
          "are never silent (rows below). Final design: 0.95 x 3 for every level, levels = other rungs "
          "(`results/training/learning_curve.md`, `results/calibration/levels_say_rule.md`).", "",
          "Replayed point by point (ONNX fp32 where the model has an .onnx, else torch) "
          "through the real `airdraw.game.rounds.Game` by `scripts/eval/eval_say_rule.py --matched-table`. "
          "Thresholds from `results/calibration/level_thresholds.md` (QD VALIDATION only: the largest 2-decimal t "
          "at which the level covers >= the hard model's validation coverage at 0.95, 74.7%); lock_frames 3, no "
          "delay. Reference rows: the same rule at 50% / 60% validation coverage (easy / normal). Fixed 0.95 rows "
          "= the same models at the common rule, must equal their rows in `levels_say_rule.md`. "
          f"Cadence: {CADENCE}. Frozen air TEST set data/air (n = {n}), report only: nothing was chosen on it. "
          "Wilson 95% CIs; medians / IQR over the drawings where the target was said. FINISHED drawings, no "
          "human racing: upper bounds on AI wins and wrong words heard.", "",
          "| level | rule | t | val coverage / sel. acc | says target [95% CI] | time to target s, median (IQR) "
          "| frac drawn at target, median (IQR) | wrong words / drawing (max) | >= 1 wrong [95% CI] "
          "| wrong before target | says nothing [95% CI] | top wrong pairs |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in out_rows:
        vc = "-" if r["val_coverage"] != r["val_coverage"] else f"{pct(r['val_coverage'])} / {pct(r['val_selective_acc'])}"
        bold = r["rule"] == "matched"
        md.append(f"| {('**' + r['level'] + '**') if bold else r['level']} | {r['rule']} | "
                  f"{('**' + format(r['threshold'], '.2f') + '**') if bold else format(r['threshold'], '.2f')} | {vc} | "
                  f"{ci(r, 'said_target')} | {iqr(r, 'time_s', 1, '{:.1f}')} | {iqr(r, 'frac', 100, '{:.0f}', '%')} | "
                  f"{r['wrong_mean']:.2f} ({r['wrong_max']}) | {ci(r, 'any_wrong')} | {pct(r['wrong_before_target'])} | "
                  f"{ci(r, 'said_nothing')} | {r['top_wrong_pairs'] or '-'} |")
    md += ["", "Check (fixed 0.95 x 3 rows reproduce the existing replays: says-target count, wrong words, says "
           "nothing): " + "; ".join(f"{lv} vs `{f}` {'PASS' if ok else 'FAIL'}" for lv, f, ok in checks) + ".", "",
           f"Runtime {time.perf_counter() - t0:.0f}s ({workers} worker processes, 1 thread each).", ""]
    (results / "levels_say_rule_matched.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    if not all(ok for *_, ok in checks):
        raise SystemExit("check FAILED: a fixed-0.95 row differs from the existing replay")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(MODELS / "cnn_28_aug.pt"))
    ap.add_argument("--backend", default="onnx", help="live default: onnx (fp32)")
    ap.add_argument("--air", default=str(AIR), help="frozen air TEST set (report only)")
    ap.add_argument("--qd-per-class", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    ap.add_argument("--difficulty-only", action="store_true",
                    help="only the reaction-delay axis on air (difficulty.md / .csv); say_rule.* are not written")
    ap.add_argument("--no-delay", action="store_true", help="skip the reaction-delay axis (no difficulty files)")
    ap.add_argument("--tag", default=None, help="output stem suffix (default: '' for the default model, "
                                                "else '_<model stem>')")
    ap.add_argument("--levels-table", action="store_true",
                    help="only combine the per-rung say_rule_<stem>.csv files into levels_say_rule.md / .csv")
    ap.add_argument("--matched-table", action="store_true",
                    help="REJECTED experiment: replay the earlier level models (N = 26 / 70 + cnn_28_aug) at "
                         "their matched thresholds (level_thresholds.csv) on air -> levels_say_rule_matched.md / .csv")
    args = ap.parse_args()
    if args.matched_table:
        matched_table(args.air, args.backend, args.workers)
        return
    if args.levels_table:
        levels_table()
        return
    if args.tag is None:
        args.tag = "" if Path(args.model).resolve() == (MODELS / "cnn_28_aug.pt").resolve() else f"_{Path(args.model).stem}"
    tag = args.tag
    T0 = time.perf_counter()

    from airdraw.ml.classifier import load_classifier
    from airdraw.ml.dataset import load_air
    from scripts.eval.eval_early import load_qd_test

    clf = load_classifier(args.model, backend=args.backend, threads=1)
    names = list(clf.class_names)
    air = [{"id": r["file"], "word": r["word"], "drawing": r["drawing"]} for r in load_air(Path(args.air), names)]
    qd = load_qd_test(args.qd_per_class, args.seed) if args.qd_per_class > 0 and not args.difficulty_only else []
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

    def run_difficulty(ref95):
        t = time.perf_counter()
        summ_d = difficulty_summary(difficulty_rows(air, probs["air"], names))
        md_d = write_difficulty(summ_d, Path(args.model).stem, args.backend, len(air), ref95, tag=tag)
        print("\n".join(md_d))
        print(f"wrote {rel(RESULTS / f'difficulty{tag}.csv')}\n      {rel(RESULTS / f'difficulty{tag}.md')}  "
              f"({time.perf_counter() - t:.0f}s)")

    if args.difficulty_only:
        run_difficulty(None)
        return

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
    with open(RESULTS / f"say_rule_per_drawing{tag}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_rows[0]))
        w.writeheader()
        w.writerows(per_rows)
    with open(RESULTS / f"say_rule{tag}.csv", "w", newline="", encoding="utf-8") as f:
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
    (RESULTS / f"say_rule{tag}.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"wrote {rel(RESULTS / f'say_rule_per_drawing{tag}.csv')}\n      {rel(RESULTS / f'say_rule{tag}.csv')}\n"
          f"      {rel(RESULTS / f'say_rule{tag}.md')}")
    if not args.no_delay:
        run_difficulty(S[("air", "say_any", DELAY_T, DELAY_LF)])
    if not sanity_ok:
        raise SystemExit("sanity check FAILED")


if __name__ == "__main__":
    main()
