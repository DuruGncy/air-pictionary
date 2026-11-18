"""Train the doodle CNN on the cached Quick, Draw! rasters (CPU).

Day 2 (default): clean baseline, no augmentation, input = x / 255.
Day 4 (--augment): identical model / optimizer / schedule / seed / batch order, but each TRAIN sample
is re-drawn from its strokes with air-style augmentation (airdraw.ml.augment) with probability --aug-p.
Validation and test stay clean. Augmented rasters are produced by DataLoader worker processes.

Usage: .venv\\Scripts\\python.exe scripts/train/train_cnn.py [--size 28] [--epochs 10] [--limit-per-class N]
       .venv\\Scripts\\python.exe scripts/train/train_cnn.py --augment [--aug-config configs/augment.json] [--aug-p 1.0]
                                         [--aug-set key=value ...] [--workers 8] --tag _aug
Outputs (Day 2): models/cnn_<size><tag>.pt, results/training/cnn_metrics<tag>.json,
                 results/training/cnn_curve<tag>.csv, results/training/confusion_<size><tag>.png/.csv
Outputs (--augment): models/cnn_<size>_aug<tag>.pt (or --out), results/training/cnn_metrics<rtag>.json,
                 results/training/cnn_curve<rtag>.csv, results/training/confusion_<size><rtag>.png/.csv
                 with rtag = tag if it starts with _aug, else "_aug" + tag (--tag _aug -> cnn_metrics_aug.json)
Learning curve (--train-per-class N): only the first N TRAIN images per class (cache order) are used,
validation and test stay FULL; everything else (recipe, seeds, batch order generator) is unchanged, so with
batch 256 a small N means few optimizer steps (N=5 -> 150 images -> 1 step per epoch). Recorded as
"train_subset" in the checkpoint and the metrics JSON. Ladder: --augment --aug-config configs/augment.json
--tag _n<N> --train-per-class N -> models/cnn_28_aug_n<N>.pt, results/training/cnn_metrics_aug_n<N>.json.
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]  # repo root: scripts/<stage>/<name>.py
sys.path.insert(0, str(ROOT))

from airdraw.ml.models import DoodleCNN, count_params  # noqa: E402
from airdraw.paths import MODELS, QUICKDRAW, RESULTS_TRAINING, rel  # noqa: E402

RESULTS = RESULTS_TRAINING  # results/training


def load_cache(path: Path, limit_per_class: int | None, return_rows: bool = False,
               train_per_class: int | None = None):
    z = np.load(path)
    images, labels, split = z["images"], z["labels"].astype(np.int64), z["split"]
    names = [str(n) for n in z["class_names"]]
    rows = np.arange(len(labels))
    if limit_per_class:  # smoke test: first N of each (class, split), scaled 6:1:1
        keep = np.zeros(len(labels), bool)
        quota = {0: limit_per_class, 1: max(1, limit_per_class // 6), 2: max(1, limit_per_class // 6)}
        for c in range(len(names)):
            for s, q in quota.items():
                keep[np.where((labels == c) & (split == s))[0][:q]] = True
        images, labels, split, rows = images[keep], labels[keep], split[keep], rows[keep]
    if train_per_class:  # learning curve: first N TRAIN images of each class (cache order); val/test stay FULL
        keep = split != 0
        for c in range(len(names)):
            idx = np.where((labels == c) & (split == 0))[0]
            if len(idx) < train_per_class:
                raise SystemExit(f"--train-per-class {train_per_class}: class {names[c]!r} has only {len(idx)}")
            keep[idx[:train_per_class]] = True
        images, labels, split, rows = images[keep], labels[keep], split[keep], rows[keep]
    t = lambda s: (torch.from_numpy(images[split == s]).unsqueeze(1), torch.from_numpy(labels[split == s]))
    if return_rows:  # Day 4: cache row numbers of the train split (to align the stroke cache)
        return t(0), t(1), t(2), names, rows[split == 0]
    return t(0), t(1), t(2), names


def load_train_strokes(cache: Path, train_rows: np.ndarray, xtr: torch.Tensor, check: int = 256):
    """Stroke store aligned 1:1 with the (possibly limited) train tensors, built on first use.

    Alignment is verified: re-rasterizing `check` random drawings must reproduce the cached rasters
    bit-exactly (same shared rasterizer), otherwise we refuse to train.
    """
    from airdraw.ml.augment import StrokeStore
    from airdraw.ml.strokes import rasterize
    from airdraw.ml.dataset import build_stroke_cache, stroke_cache_path

    sp = stroke_cache_path(cache, "train")
    if not sp.exists():
        print(f"building stroke cache {sp} (one-off, ~1 min)")
        build_stroke_cache(cache)
    store, z = StrokeStore.load(sp)
    pos = {int(r): i for i, r in enumerate(z["cache_index"])}
    if any(int(r) not in pos for r in train_rows):
        raise RuntimeError(f"{sp} does not match {cache}: rebuild with scripts/data/build_dataset.py --stroke-cache")
    sel = np.array([pos[int(r)] for r in train_rows])
    if not np.array_equal(sel, np.arange(len(store))):
        store = store.subset(sel)
    rng = np.random.default_rng(123)
    for i in rng.choice(len(store), size=min(check, len(store)), replace=False):
        img = np.round(rasterize(store.get(int(i)), size=xtr.shape[-1]) * 255).astype(np.uint8)
        if not np.array_equal(img, xtr[i, 0].numpy()):
            raise RuntimeError(f"stroke cache misaligned with raster cache at train row {i}")
    return store


class EpochBatchSampler:
    """Yields (epoch, batch_no, idx) with the SAME permutation draws as `batches(..., shuffle=True, gen)`,
    so augmented training sees the exact Day 2 batch order. Runs in the main process."""

    def __init__(self, n, bs, gen):
        self.n, self.bs, self.gen, self.epoch = n, bs, gen, 0

    def __len__(self):
        return math.ceil(self.n / self.bs)

    def __iter__(self):
        idx = torch.randperm(self.n, generator=self.gen).numpy()
        for b, i in enumerate(range(0, self.n, self.bs)):
            yield self.epoch, b, idx[i:i + self.bs]


def parse_overrides(pairs):
    """['jitter_sigma=0.5,3', 'p_hook=0.4'] -> {'jitter_sigma': [0.5, 3.0], 'p_hook': 0.4}"""
    out = {}
    for kv in pairs or []:
        k, v = kv.split("=", 1)
        vals = [float(x) for x in v.split(",")]
        out[k.strip()] = vals if len(vals) > 1 else vals[0]
    return out


class _AugIter:
    """Wraps the DataLoader: converts to float/255 like `batches`, counts augmented samples and data wait."""

    def __init__(self, loader):
        self.loader, self.n_aug, self.n_fail, self.wait = loader, 0, 0, 0.0

    def __iter__(self):
        t = time.perf_counter()
        for xb, yb, na, nf in self.loader:
            self.wait += time.perf_counter() - t
            self.n_aug += na
            self.n_fail += nf
            yield xb.float().div_(255.0), yb
            t = time.perf_counter()


def batches(x, y, bs, shuffle, gen=None):
    n = len(x)
    idx = torch.randperm(n, generator=gen) if shuffle else torch.arange(n)
    for i in range(0, n, bs):
        j = idx[i:i + bs]
        yield x[j].float().div_(255.0), y[j]


@torch.inference_mode()
def evaluate(model, x, y, bs=1024):
    model.eval()
    loss, logits_all = 0.0, []
    for xb, yb in batches(x, y, bs, False):
        lg = model(xb)
        loss += F.cross_entropy(lg, yb, reduction="sum").item()
        logits_all.append(lg)
    logits = torch.cat(logits_all)
    top3 = logits.topk(3, dim=1).indices
    top1 = (top3[:, 0] == y).float().mean().item()
    top3a = (top3 == y[:, None]).any(1).float().mean().item()
    return loss / len(y), top1, top3a, top3[:, 0].numpy()


@torch.inference_mode()
def latency(model, size, threads):
    torch.set_num_threads(threads)
    model.eval()
    x1 = torch.rand(1, 1, size, size)
    for _ in range(50):
        model(x1)
    ts = []
    for _ in range(500):
        t = time.perf_counter()
        model(x1)
        ts.append((time.perf_counter() - t) * 1000)
    xb = torch.rand(256, 1, size, size)
    for _ in range(5):
        model(xb)
    n, t = 20, time.perf_counter()
    for _ in range(n):
        model(xb)
    thr = n * 256 / (time.perf_counter() - t)
    return {"threads": threads, "batch1_median_ms": round(float(np.median(ts)), 4),
            "batch1_p95_ms": round(float(np.percentile(ts, 95)), 4), "batch256_images_per_s": round(thr, 1)}


def save_confusion(cm, names, size):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / f"confusion_{size}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["true\\pred"] + names)
        for n, row in zip(names, cm):
            w.writerow([n] + row.tolist())
    k = len(names)
    fig, ax = plt.subplots(figsize=(max(6, k * 0.32 + 2), max(5, k * 0.32 + 1.5)))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(k), names, rotation=90, fontsize=7)
    ax.set_yticks(range(k), names, fontsize=7)
    ax.set_xlabel("predicted"), ax.set_ylabel("true")
    ax.set_title(f"CNN {size}x{size} test confusion (row-normalized)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(RESULTS / f"confusion_{size}.png", dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=28)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--limit-per-class", type=int, default=None, help="smoke test: N train images per class")
    ap.add_argument("--train-per-class", type=int, default=None,
                    help="learning curve: keep only the first N TRAIN images per class; val/test stay full")
    ap.add_argument("--tag", default="", help="suffix for output files (e.g. _smoke)")
    # Day 4 augmentation
    ap.add_argument("--augment", action="store_true", help="air-style stroke augmentation on TRAIN only")
    ap.add_argument("--aug-config", default=None, help="JSON with AugmentConfig fields (defaults otherwise)")
    ap.add_argument("--aug-set", nargs="*", default=[], metavar="KEY=VAL",
                    help="override config fields, e.g. jitter_sigma=0.5,3 p_hook=0.4")
    ap.add_argument("--aug-p", type=float, default=1.0, help="fraction of train samples augmented per batch")
    ap.add_argument("--aug-seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8, help="DataLoader worker processes (augment only)")
    ap.add_argument("--train-threads", type=int, default=None,
                    help="torch threads for the training step (default: all cores; cores - workers with --augment)")
    ap.add_argument("--out", default=None, help="checkpoint path (default models/cnn_<size><tag>.pt, "
                                                "with --augment models/cnn_<size>_aug<tag>.pt)")
    args = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    threads = os.cpu_count()
    train_threads = args.train_threads or (max(1, threads - args.workers) if args.augment else threads)
    torch.set_num_threads(train_threads)
    RESULTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)

    cache = Path(args.cache) if args.cache else QUICKDRAW / f"cache_{args.size}.npz"
    (xtr, ytr), (xva, yva), (xte, yte), names, train_rows = load_cache(cache, args.limit_per_class, True,
                                                                       args.train_per_class)
    print(f"train {len(ytr)}  val {len(yva)}  test {len(yte)}  classes {len(names)}  size {args.size}")
    # learning-curve record (only with --train-per-class, so the documented runs' outputs are unchanged)
    subset_info = None
    if args.train_per_class:
        subset_info = {"train_per_class": args.train_per_class, "train_n": len(ytr),
                       "rule": "first N train images per class in cache order; val/test full"}

    aug_cfg, aug_info = None, None
    if args.augment:
        from airdraw.ml.augment import AugmentConfig, AugmentedBatches, worker_init
        aug_cfg = AugmentConfig.from_json(args.aug_config) if args.aug_config else AugmentConfig()
        if args.aug_set:
            aug_cfg = AugmentConfig.from_dict({**aug_cfg.to_dict(), **parse_overrides(args.aug_set)})
        t0 = time.perf_counter()
        store = load_train_strokes(cache, train_rows, xtr)
        print(f"stroke store ready ({len(store)} drawings, {time.perf_counter() - t0:.1f}s), aligned + verified")
        aug_info = {"config": aug_cfg.to_dict(), "config_file": args.aug_config, "p": args.aug_p,
                    "seed": args.aug_seed, "workers": args.workers, "train_threads": train_threads,
                    "applied_to": "train only (val/test clean)",
                    "where": "strokes, before simplify_like_quickdraw (same simplification as air drawings)"}
        print(f"augment p={args.aug_p}  workers={args.workers}  train threads={train_threads}\n  {aug_cfg.to_dict()}")

    model = DoodleCNN(len(names))
    n_params = count_params(model)
    print(f"DoodleCNN params: {n_params:,}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(ytr) / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr * 3, total_steps=args.epochs * steps_per_epoch,
                                                pct_start=0.2)
    gen = torch.Generator().manual_seed(0)
    aug_iter = None
    if args.augment:
        sampler = EpochBatchSampler(len(ytr), args.batch, gen)
        ds = AugmentedBatches(xtr[:, 0].numpy(), ytr.numpy(), store, aug_cfg, p=args.aug_p, seed=args.aug_seed)
        loader = torch.utils.data.DataLoader(
            ds, sampler=sampler, batch_size=None, num_workers=args.workers,
            persistent_workers=args.workers > 0, prefetch_factor=4 if args.workers else None,
            worker_init_fn=worker_init if args.workers else None)
        aug_iter = _AugIter(loader)

    tag = args.tag
    # results/training names: clean runs cnn_*<tag>, augmented runs carry "_aug" (the old day2_/day4_ prefix);
    # the documented --augment --tag _aug run keeps cnn_metrics_aug.json, an untagged --augment run cannot
    # overwrite the clean files.
    rtag = tag if (not args.augment or tag.startswith("_aug")) else "_aug" + tag
    if args.out:
        ckpt_path = Path(args.out)
    else:
        ckpt_path = MODELS / (f"cnn_{args.size}_aug{tag}.pt" if args.augment else f"cnn_{args.size}{tag}.pt")
    if args.augment and ckpt_path.resolve() == (MODELS / f"cnn_{args.size}.pt").resolve():
        raise SystemExit(f"refusing to overwrite the Day 2 baseline {ckpt_path}")
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    curve, best, best_epoch, bad = [], float("inf"), 0, 0
    t_train = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        tot, n = 0.0, 0
        if aug_iter is not None:
            sampler.epoch = ep
            aug_iter.n_aug = aug_iter.n_fail = 0
            aug_iter.wait = 0.0
        batch_iter = aug_iter if aug_iter is not None else batches(xtr, ytr, args.batch, True, gen)
        for xb, yb in batch_iter:
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(yb)
            n += len(yb)
        vl, va1, va3, _ = evaluate(model, xva, yva)
        sec = time.perf_counter() - t_ep
        row = {"epoch": ep, "train_loss": round(tot / n, 5), "val_loss": round(vl, 5),
               "val_acc": round(va1, 5), "seconds": round(sec, 2)}
        extra = ""
        if aug_iter is not None:
            row.update({"aug_samples": aug_iter.n_aug, "aug_failures": aug_iter.n_fail,
                        "data_wait_s": round(aug_iter.wait, 2)})
            extra = f"  aug {aug_iter.n_aug} (fail {aug_iter.n_fail}), waited on data {aug_iter.wait:.1f}s"
        curve.append(row)
        print(f"epoch {ep:2d}  train {tot / n:.4f}  val {vl:.4f}  val acc {va1:.4f}  top3 {va3:.4f}  {sec:.1f}s{extra}")
        if vl < best:
            best, best_epoch, bad = vl, ep, 0
            ck = {"state_dict": model.state_dict(), "class_names": names, "size": args.size,
                  "arch": model.arch, "params": n_params, "epoch": ep, "val_loss": vl,
                  "augmentation": aug_info,
                  "input": "float32 (B,1,H,W) = raster_uint8 / 255, white strokes on black; "
                           "rasters from airdraw.ml.strokes.rasterize"}
            if subset_info is not None:
                ck["train_subset"] = {**subset_info, "steps_per_epoch": steps_per_epoch}
            torch.save(ck, ckpt_path)
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop: no val-loss improvement for {args.patience} epochs")
                break
    train_sec = time.perf_counter() - t_train

    ckpt = torch.load(ckpt_path, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    _, va1, va3, _ = evaluate(model, xva, yva)
    _, te1, te3, pred = evaluate(model, xte, yte)
    yt = yte.numpy()
    k = len(names)
    cm = np.bincount(yt * k + pred, minlength=k * k).reshape(k, k)
    per_class = {names[c]: round(float(cm[c, c] / max(cm[c].sum(), 1)), 4) for c in range(k)}
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    pairs = []
    for i in range(k):
        for j in range(i + 1, k):
            pairs.append((cmn[i, j] + cmn[j, i], i, j))
    pairs.sort(reverse=True)
    top_pairs = [{"a": names[i], "b": names[j], "a_as_b": round(float(cmn[i, j]), 4),
                  "b_as_a": round(float(cmn[j, i]), 4), "sum": round(float(s), 4)} for s, i, j in pairs[:10]]

    aug_iter = loader = None  # release DataLoader workers before timing latency
    lat = latency(model, args.size, threads)
    lat1 = latency(model, args.size, 1)
    torch.set_num_threads(threads)

    metrics = {
        "size": args.size, "classes": k, "params": n_params, "arch": model.arch,
        "train_n": len(ytr), "val_n": len(yva), "test_n": len(yte),
        "augmentation": aug_info, "checkpoint": rel(ckpt_path), "epochs_run": len(curve), "best_epoch": best_epoch,
        "val_top1": round(va1, 4), "val_top3": round(va3, 4), "test_top1": round(te1, 4), "test_top3": round(te3, 4),
        "train_seconds": round(train_sec, 1), "seconds_per_epoch": round(train_sec / len(curve), 1),
        "latency_cpu": lat, "latency_cpu_1thread": lat1,
        "per_class_test_acc": per_class, "top_confused_pairs": top_pairs,
        "optimizer": f"AdamW wd={args.weight_decay}, OneCycle max_lr={args.lr * 3}, batch {args.batch}",
    }
    if subset_info is not None:
        metrics["train_subset"] = {**subset_info, "steps_per_epoch": steps_per_epoch,
                                   "optimizer_steps_run": steps_per_epoch * len(curve),
                                   "optimizer_steps_to_best": steps_per_epoch * best_epoch}
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / f"cnn_metrics{rtag}.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open(RESULTS / f"cnn_curve{rtag}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(curve[0]))
        w.writeheader()
        w.writerows(curve)
    save_confusion(cm, names, f"{args.size}{rtag}")

    print(f"\nbest epoch {best_epoch}/{len(curve)}  train {train_sec:.0f}s ({train_sec / len(curve):.1f}s/epoch)")
    print(f"val  top-1 {va1:.4f}  top-3 {va3:.4f}")
    print(f"test top-1 {te1:.4f}  top-3 {te3:.4f}")
    print(f"latency ({threads} threads): batch1 median {lat['batch1_median_ms']} ms, p95 {lat['batch1_p95_ms']} ms, "
          f"batch256 {lat['batch256_images_per_s']} img/s")
    print(f"latency (1 thread): batch1 median {lat1['batch1_median_ms']} ms, p95 {lat1['batch1_p95_ms']} ms, "
          f"batch256 {lat1['batch256_images_per_s']} img/s")
    print("\nTop-10 confused pairs (row-normalized test confusion):")
    for p in top_pairs:
        print(f"  {p['a']} <-> {p['b']}: {p['a']}->{p['b']} {p['a_as_b']:.3f}, {p['b']}->{p['a']} {p['b_as_a']:.3f}")
    print("\n| class | test acc |\n|---|---|")
    for n_, a in sorted(per_class.items(), key=lambda kv: kv[1]):
        print(f"| {n_} | {a:.3f} |")


if __name__ == "__main__":
    main()
