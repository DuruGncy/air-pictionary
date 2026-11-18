"""Day 6 offline latency bench (README numbers). Replays data/air + data/air_rounds as growing raw prefixes
(5% steps, eval_early's prefix rule from airdraw.ml.prefix; helpers imported from profile_preprocess.py). Data is used for TIMING only.

  A. preprocess (prepare("air") + rasterize(28)) by raw-point bucket: reference (old) vs optimized (new)
  B. model forward only, batch 1: torch / onnx fp32 / int8 static / int8 dynamic x threads {1,2,4,default},
     plus the GRU (torch) at threads {1,default}, short (<=36 pts) and long (100 pts) sequences
  C. end-to-end LiveClassifier.classify() (preprocess + forward) per bucket, 5 configs, threads=1

Variants are interleaved/randomized (per call in A and C, per chunk in B) so thermal/turbo drift does not
bias one variant. First 30 samples of every cell/variant are warm-up and are discarded.

    .venv\\Scripts\\python.exe scripts\\bench\\bench_latency.py [--quick]
Outputs: results/latency/latency_bench.csv and results/latency/latency_bench.md
"""
from __future__ import annotations

import argparse
import csv
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]  # repo root: scripts/<stage>/<name>.py
sys.path.insert(0, str(ROOT))

from airdraw.metrics import StageTimer  # noqa: E402
from airdraw.ml import strokes as S  # noqa: E402
from airdraw.ml.classifier import load_classifier, make_ort_session, onnx_path, preprocess, preprocess_seq  # noqa: E402
from airdraw.ml.models import load_model  # noqa: E402
from airdraw.ml.prefix import n_points  # noqa: E402
from airdraw.paths import MODELS, RESULTS_LATENCY  # noqa: E402
from scripts.bench.profile_preprocess import BUCKETS, WARMUP, bucket_name, bucket_of, load_prefixes  # noqa: E402

CNN = MODELS / "cnn_28_aug.pt"
GRU = MODELS / "rnn_seq_aug.pt"
RESULTS = RESULTS_LATENCY  # results/latency
ROWS: list[tuple] = []  # section, variant, threads, bucket, n, median_ms, p95_ms


def add_row(section, variant, threads, bucket, vals):
    v = np.asarray(vals, float)
    ROWS.append((section, variant, threads, bucket, len(v), float(np.median(v)), float(np.percentile(v, 95))))
    return ROWS[-1]


def bucket_labels():
    return [bucket_name(lo, hi) for lo, hi in BUCKETS]


def cpu_name():
    for cmd in (["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                ["wmic", "cpu", "get", "name"]):
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=15).stdout.strip().splitlines()
            out = [l.strip() for l in out if l.strip() and l.strip().lower() != "name"]
            if out:
                return out[0]
        except Exception:
            pass
    return platform.processor() or "unknown"


def header():
    import onnx
    import onnxruntime as ort
    import os
    return [f"- CPU: {cpu_name()}",
            f"- Logical cores: {os.cpu_count()} (torch default threads: {DEFAULT_THREADS})",
            f"- OS: {platform.platform()}, Python {platform.python_version()}",
            f"- torch {torch.__version__}, onnxruntime {ort.__version__}, onnx {onnx.__version__}, numpy {np.__version__}"]


# ---------------------------------------------------------------- A
def bench_a(prefixes, repeat):
    per = {l: {b: [] for b in range(len(BUCKETS))} for l in ("old", "new")}
    calls = {"old": 0, "new": 0}
    rng = random.Random(0)
    for _ in range(repeat):
        order = list(prefixes)
        rng.shuffle(order)
        for pre in order:
            b = bucket_of(n_points(pre))
            variants = [("old", True), ("new", False)]
            rng.shuffle(variants)  # randomize which goes first on each prefix
            for label, ref in variants:
                t0 = time.perf_counter()
                S.rasterize(S.prepare(pre, "air", reference=ref), size=28, reference=ref)
                dt = (time.perf_counter() - t0) * 1e3
                calls[label] += 1
                if calls[label] > WARMUP:
                    per[label][b].append(dt)
    lines = ["| raw points | n | old median (ms) | old p95 | new median (ms) | new p95 | speedup (median) |",
             "|---|---|---|---|---|---|---|"]
    allo, alln = [], []
    for b, lab in enumerate(bucket_labels()):
        o, n = per["old"][b], per["new"][b]
        if not o:
            continue
        allo += o
        alln += n
        ro, rn = add_row("A_preprocess", "reference", "", lab, o), add_row("A_preprocess", "optimized", "", lab, n)
        lines.append(f"| {lab} | {len(o)} | {ro[5]:.3f} | {ro[6]:.3f} | {rn[5]:.3f} | {rn[6]:.3f} | {ro[5] / rn[5]:.2f}x |")
    ro, rn = add_row("A_preprocess", "reference", "", "all", allo), add_row("A_preprocess", "optimized", "", "all", alln)
    lines.append(f"| all | {len(allo)} | {ro[5]:.3f} | {ro[6]:.3f} | {rn[5]:.3f} | {rn[6]:.3f} | {ro[5] / rn[5]:.2f}x |")
    return lines


# ---------------------------------------------------------------- B
def bench_b(prefixes, timed, chunk, rng):
    live = [p for p in prefixes if n_points(p) >= 2]
    rng.shuffle(live)
    cnn_ckpt_size = load_model(CNN)[2]["size"]
    imgs = [preprocess(p, cnn_ckpt_size)[None, None] for p in live[:400]]
    timgs = [torch.from_numpy(x) for x in imgs]
    cnn_model = load_model(CNN)[0].eval()
    gru_model, _, gckpt = load_model(GRU)
    gru_model.eval()
    max_len = gckpt["seq"]["max_len"]
    seqs = [preprocess_seq(p, max_len) for p in live]
    short = [torch.from_numpy(s)[None] for s in seqs if 2 <= len(s) <= 36][:400]
    long_ = [torch.from_numpy(s)[None] for s in seqs if len(s) == max_len][:400]

    thread_opts = [1, 2, 4, "default"]
    cells = []  # (key, fn_factory args)
    sessions = {}
    for be in ("onnx", "onnx-int8", "onnx-int8dyn"):
        for t in thread_opts:
            sessions[(be, t)] = make_ort_session(onnx_path(CNN, be), None if t == "default" else t)
    for t in thread_opts:
        cells.append(("torch", t, "all", None))
    for be in ("onnx", "onnx-int8", "onnx-int8dyn"):
        for t in thread_opts:
            cells.append((be, t, "all", sessions[(be, t)]))
    for t in (1, "default"):
        cells.append(("gru-torch", t, "short<=36", None))
        cells.append(("gru-torch", t, "long=100", None))

    def run(cell, i):
        variant, t, bucket, sess = cell
        if variant == "torch":
            x = timgs[i % len(timgs)]
            with torch.inference_mode():
                t0 = time.perf_counter()
                cnn_model(x)
                return (time.perf_counter() - t0) * 1e3
        if variant == "gru-torch":
            pool = short if bucket.startswith("short") else long_
            x = pool[i % len(pool)]
            with torch.inference_mode():
                t0 = time.perf_counter()
                gru_model(x)
                return (time.perf_counter() - t0) * 1e3
        x = imgs[i % len(imgs)]
        name = sess.get_inputs()[0].name
        t0 = time.perf_counter()
        sess.run(None, {name: x})
        return (time.perf_counter() - t0) * 1e3

    samples = {(c[0], c[1], c[2]): [] for c in cells}
    done = {k: 0 for k in samples}
    n_rounds = -(-(WARMUP + timed) // chunk)
    for _ in range(n_rounds):
        order = list(cells)
        rng.shuffle(order)
        for cell in order:
            key = (cell[0], cell[1], cell[2])
            torch.set_num_threads(DEFAULT_THREADS if cell[1] == "default" else cell[1])
            for _j in range(chunk):
                dt = run(cell, done[key])
                done[key] += 1
                samples[key].append(dt)
    torch.set_num_threads(DEFAULT_THREADS)

    lines = ["| model | variant | threads | n | median (ms) | p95 (ms) |", "|---|---|---|---|---|---|"]
    for cell in cells:
        key = (cell[0], cell[1], cell[2])
        v = samples[key][WARMUP:]
        r = add_row("B_forward", cell[0], cell[1], cell[2], v)
        model = "GRU (" + cell[2] + ")" if cell[0] == "gru-torch" else "CNN"
        lines.append(f"| {model} | {cell[0]} | {cell[1]} | {r[4]} | {r[5]:.3f} | {r[6]:.3f} |")
    return lines


# ---------------------------------------------------------------- C
C_CONFIGS = [
    ("1 torch + reference preprocess (Day 3 baseline)", "torch", True),
    ("2 torch + optimized preprocess", "torch", False),
    ("3 onnx fp32 + reference preprocess", "onnx", True),
    ("4 onnx fp32 + optimized preprocess", "onnx", False),
    ("5 onnx-int8 + optimized preprocess", "onnx-int8", False),
]


def bench_c(prefixes, repeat, rng):
    clfs = []
    for name, be, ref in C_CONFIGS:
        clfs.append((name, load_classifier(CNN, k=3, threads=1, backend=be, reference_preprocess=ref)))
    torch.set_num_threads(1)
    live = [p for p in prefixes if n_points(p) >= 2]
    # warm-up per config (discarded), then fresh timers
    for _, c in clfs:
        for p in live[:WARMUP]:
            c.classify(p)
    res = {name: {b: [] for b in range(len(BUCKETS))} for name, _ in clfs}
    stage = {name: {"preprocess": {b: [] for b in range(len(BUCKETS))}, "cnn": {b: [] for b in range(len(BUCKETS))}}
             for name, _ in clfs}
    for _ in range(repeat):
        order = list(live)
        rng.shuffle(order)
        for pre in order:
            b = bucket_of(n_points(pre))
            cs = list(clfs)
            rng.shuffle(cs)
            for name, c in cs:
                c.timer = StageTimer()
                c.classify(pre)
                pp, fw = c.timer.samples["preprocess"][-1], c.timer.samples["cnn"][-1]
                res[name][b].append(pp + fw)
                stage[name]["preprocess"][b].append(pp)
                stage[name]["cnn"][b].append(fw)
    torch.set_num_threads(DEFAULT_THREADS)
    labels = bucket_labels()
    lines = ["| config | " + " | ".join(f"{l} med / p95" for l in labels) + " | all med / p95 |",
             "|---|" + "---|" * (len(labels) + 1)]
    base = None
    for name, _ in clfs:
        cells, allv = [], []
        for b, lab in enumerate(labels):
            v = res[name][b]
            if not v:
                cells.append("-")
                continue
            allv += v
            r = add_row("C_end_to_end", name, 1, lab, v)
            add_row("C_end_to_end_preprocess_stage", name, 1, lab, stage[name]["preprocess"][b])
            add_row("C_end_to_end_forward_stage", name, 1, lab, stage[name]["cnn"][b])
            cells.append(f"{r[5]:.2f} / {r[6]:.2f}")
        r = add_row("C_end_to_end", name, 1, "all", allv)
        cells.append(f"{r[5]:.2f} / {r[6]:.2f}")
        if base is None:
            base = r[5]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "Speedup vs config 1 (median, all prefixes): " + ", ".join(
        f"{n.split(' ')[0]}: {base / next(r for r in ROWS if r[0] == 'C_end_to_end' and r[1] == n and r[3] == 'all')[5]:.2f}x"
        for n, _ in clfs)]
    # stage split table (all buckets pooled)
    lines += ["", "Stage split (median ms, all prefixes pooled):", "",
              "| config | preprocess | forward |", "|---|---|---|"]
    for name, _ in clfs:
        pp = np.median(sum(stage[name]["preprocess"].values(), []))
        fw = np.median(sum(stage[name]["cnn"].values(), []))
        lines.append(f"| {name} | {pp:.3f} | {fw:.3f} |")
    return lines


def main():
    global DEFAULT_THREADS
    DEFAULT_THREADS = torch.get_num_threads()
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="short run (subsampled prefixes, few repeats)")
    ap.add_argument("--repeat", type=int, default=None)
    a = ap.parse_args()
    rng = random.Random(0)
    prefixes = load_prefixes()
    if a.quick:
        rng.shuffle(prefixes)
        prefixes = prefixes[:300]
    rep = a.repeat or (1 if a.quick else 3)
    timed, chunk = (100, 25) if a.quick else (600, 30)
    print(f"{len(prefixes)} prefixes, repeat {rep}, B timed calls/cell {timed}", flush=True)

    t0 = time.time()
    print("A ...", flush=True)
    A = bench_a(prefixes, rep)
    print(f"B ... ({time.time() - t0:.0f}s)", flush=True)
    B = bench_b(prefixes, timed, chunk, rng)
    print(f"C ... ({time.time() - t0:.0f}s)", flush=True)
    C = bench_c(prefixes, rep, rng)
    total = time.time() - t0

    suffix = "_quick" if a.quick else ""
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / f"latency_bench{suffix}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "variant", "threads", "bucket", "n", "median_ms", "p95_ms"])
        for r in ROWS:
            w.writerow([r[0], r[1], r[2], r[3], r[4], f"{r[5]:.4f}", f"{r[6]:.4f}"])

    md = ["# Day 6 latency bench (offline replay)", "", *header(), "",
          f"Data: {len(prefixes)} raw prefixes (data/air + data/air_rounds, 5% point steps), used for timing only. "
          f"Per-call perf_counter timing, first {WARMUP} samples of each variant/cell discarded. "
          f"Run {'--quick ' if a.quick else ''}(repeat {rep}), total {total:.0f} s.",
          "Order: variants are interleaved and randomized (A and C per call, B per chunk of "
          f"{chunk} calls with shuffled cell order) so thermal/turbo drift does not favour one variant. "
          "torch.set_num_threads is set explicitly per cell and restored; each ORT thread count has its own session.", "",
          "## A. Preprocess by raw-point bucket (prepare('air') + rasterize(28)): reference vs optimized", "", *A, "",
          f"## B. Model forward only (batch 1, real preprocessed inputs, >= {timed} timed calls per cell)", "", *B, "",
          "'default' = torch default thread count / ORT intra-op default (0).", "",
          "## C. End-to-end classify() (preprocess + forward), threads = 1 for every config", "",
          "Threads fixed to 1 because the live app also runs MediaPipe; thread count is evaluated live separately. "
          "Each change is isolated: 1->2 optimized preprocess, 1->3 ONNX, 3->4 / 2->4 combination, 4->5 int8. ", "", *C, ""]
    (RESULTS / f"latency_bench{suffix}.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
