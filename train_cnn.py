"""Day 2: train the baseline doodle CNN on the cached Quick, Draw! rasters (CPU, no augmentation).

Clean baseline on purpose: no augmentation (Day 4 adds simulated shakiness), input = x / 255.

Usage: .venv\\Scripts\\python.exe train_cnn.py [--size 28] [--epochs 10] [--limit-per-class N]
Outputs: models/cnn_<size>.pt, results/day2_cnn_metrics.json, results/day2_cnn_curve.csv,
         results/day2_confusion_<size>.png/.csv
"""
import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from airdraw.models import DoodleCNN, count_params

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MODELS = ROOT / "models"


def load_cache(path: Path, limit_per_class: int | None):
    z = np.load(path)
    images, labels, split = z["images"], z["labels"].astype(np.int64), z["split"]
    names = [str(n) for n in z["class_names"]]
    if limit_per_class:  # smoke test: first N of each (class, split), scaled 6:1:1
        keep = np.zeros(len(labels), bool)
        quota = {0: limit_per_class, 1: max(1, limit_per_class // 6), 2: max(1, limit_per_class // 6)}
        for c in range(len(names)):
            for s, q in quota.items():
                keep[np.where((labels == c) & (split == s))[0][:q]] = True
        images, labels, split = images[keep], labels[keep], split[keep]
    t = lambda s: (torch.from_numpy(images[split == s]).unsqueeze(1), torch.from_numpy(labels[split == s]))
    return t(0), t(1), t(2), names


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
    with open(RESULTS / f"day2_confusion_{size}.csv", "w", newline="", encoding="utf-8") as f:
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
    fig.savefig(RESULTS / f"day2_confusion_{size}.png", dpi=120)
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
    ap.add_argument("--tag", default="", help="suffix for output files (e.g. _smoke)")
    args = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    threads = os.cpu_count()
    torch.set_num_threads(threads)
    RESULTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)

    cache = Path(args.cache) if args.cache else ROOT / "data" / "quickdraw" / f"cache_{args.size}.npz"
    (xtr, ytr), (xva, yva), (xte, yte), names = load_cache(cache, args.limit_per_class)
    print(f"train {len(ytr)}  val {len(yva)}  test {len(yte)}  classes {len(names)}  size {args.size}")

    model = DoodleCNN(len(names))
    n_params = count_params(model)
    print(f"DoodleCNN params: {n_params:,}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(ytr) / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr * 3, total_steps=args.epochs * steps_per_epoch,
                                                pct_start=0.2)
    gen = torch.Generator().manual_seed(0)

    tag = args.tag
    ckpt_path = MODELS / f"cnn_{args.size}{tag}.pt"
    curve, best, best_epoch, bad = [], float("inf"), 0, 0
    t_train = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        tot, n = 0.0, 0
        for xb, yb in batches(xtr, ytr, args.batch, True, gen):
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(yb)
            n += len(yb)
        vl, va1, va3, _ = evaluate(model, xva, yva)
        sec = time.perf_counter() - t_ep
        curve.append({"epoch": ep, "train_loss": round(tot / n, 5), "val_loss": round(vl, 5),
                      "val_acc": round(va1, 5), "seconds": round(sec, 2)})
        print(f"epoch {ep:2d}  train {tot / n:.4f}  val {vl:.4f}  val acc {va1:.4f}  top3 {va3:.4f}  {sec:.1f}s")
        if vl < best:
            best, best_epoch, bad = vl, ep, 0
            torch.save({"state_dict": model.state_dict(), "class_names": names, "size": args.size,
                        "arch": model.arch, "params": n_params, "epoch": ep, "val_loss": vl,
                        "input": "float32 (B,1,H,W) = raster_uint8 / 255, white strokes on black; "
                                 "rasters from airdraw.strokes.rasterize"}, ckpt_path)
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

    lat = latency(model, args.size, threads)
    lat1 = latency(model, args.size, 1)
    torch.set_num_threads(threads)

    metrics = {
        "size": args.size, "classes": k, "params": n_params, "arch": model.arch,
        "train_n": len(ytr), "val_n": len(yva), "test_n": len(yte),
        "augmentation": None, "epochs_run": len(curve), "best_epoch": best_epoch,
        "val_top1": round(va1, 4), "val_top3": round(va3, 4), "test_top1": round(te1, 4), "test_top3": round(te3, 4),
        "train_seconds": round(train_sec, 1), "seconds_per_epoch": round(train_sec / len(curve), 1),
        "latency_cpu": lat, "latency_cpu_1thread": lat1,
        "per_class_test_acc": per_class, "top_confused_pairs": top_pairs,
        "optimizer": f"AdamW wd={args.weight_decay}, OneCycle max_lr={args.lr * 3}, batch {args.batch}",
    }
    with open(RESULTS / f"day2_cnn_metrics{tag}.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open(RESULTS / f"day2_cnn_curve{tag}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(curve[0]))
        w.writeheader()
        w.writerows(curve)
    save_confusion(cm, names, f"{args.size}{tag}")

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
