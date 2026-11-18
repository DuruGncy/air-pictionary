"""Day 5: train the causal stroke-sequence model (DoodleGRU) on the SAME Quick, Draw! split as the CNN (CPU).

Data: the Day 2 split is taken from the raster cache (data/quickdraw/cache_28.npz: labels, split, key_ids);
the strokes come from the per-split stroke caches strokes_<split>_cache_28.npz (Day 4 train cache, Day 5
val/test caches built by `scripts/data/build_dataset.py --stroke-cache --stroke-splits val test`, looked up by key_id).
Before training, every split is verified against the raster cache: same rows, key_ids and labels, and
re-rasterizing a random sample of the strokes reproduces the cached rasters bit-exactly.

Input: airdraw.ml.seq.encode(prepare(record, "quickdraw")) -> (T, 5), T <= max_len (100, covers ~99% of QD).
Loss: cross-entropy on the LAST valid hidden state of the FULL drawing (no intermediate-step loss; the
early-guess replay evaluates prefixes later). Same seed (0), AdamW (wd 1e-4) + OneCycle (max lr = 3 x --lr,
pct_start 0.2) as train_cnn.py. Speed: length-bucketed batches (shuffle, then sort by length inside
chunks of 50 batches, then shuffle the batch order), packed sequences.

--augment (Day 5b): the SAME Day 4 air-style stroke augmentation as train_cnn.py --augment (same
configs/augment.json, p, seed scheme), applied to TRAIN only (val/test clean). Per drawing:
store strokes -> airdraw.ml.augment.augment (augment_raw + simplify_like_quickdraw, the air simplification)
-> seq.encode (instead of rasterize). Done in DataLoader worker processes (AugmentedSeqBatches), RNG seeded
per (aug seed, epoch, batch), failures fall back to the clean encoding (counted). Batching: the batch
COMPOSITION is identical to the clean run (bucket_batches on the CLEAN lengths with the same generator
draws), and padding is done per batch to the longest AUGMENTED length. Augmented length is strongly
correlated with clean length, so the buckets stay tight (measured: padding fraction logged per epoch).

Usage: .venv\\Scripts\\python.exe scripts/train/train_rnn.py [--epochs 12] [--batch 256] [--limit-per-class N --tag _smoke]
       .venv\\Scripts\\python.exe scripts/train/train_rnn.py --epochs 6 --augment --aug-config configs/augment.json --tag _aug
Outputs: models/rnn_seq<tag>.pt, results/training/rnn_metrics<tag>.json, results/training/rnn_curve<tag>.csv,
         results/training/rnn_confusion<tag>.csv/.png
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

from airdraw.ml.augment import StrokeStore  # noqa: E402
from airdraw.ml.models import DoodleGRU, count_params  # noqa: E402
from airdraw.ml.seq import MAX_LEN, N_FEATURES, SEQ_CONFIG, encode  # noqa: E402
from airdraw.ml.strokes import rasterize  # noqa: E402
from airdraw.paths import MODELS, QUICKDRAW, RESULTS_TRAINING, rel  # noqa: E402

RESULTS = RESULTS_TRAINING  # results/training
SPLITS = ("train", "val", "test")


# ----------------------------------------------------------------------------- data
class SeqSet:
    """Encoded drawings packed flat: feats (P, 5) float32, off (N+1,), len (N,), labels (N,)."""

    def __init__(self, seqs, labels):
        self.lens = np.array([len(s) for s in seqs], np.int64)
        self.off = np.concatenate([[0], np.cumsum(self.lens)])
        self.feats = np.concatenate(seqs).astype(np.float32) if seqs else np.zeros((0, N_FEATURES), np.float32)
        self.labels = np.asarray(labels, np.int64)

    def __len__(self):
        return len(self.labels)

    def batch(self, idx):
        idx = np.asarray(idx)
        L = self.lens[idx]
        x = np.zeros((len(idx), int(L.max()), N_FEATURES), np.float32)
        for k, i in enumerate(idx):
            x[k, :L[k]] = self.feats[self.off[i]:self.off[i + 1]]
        return torch.from_numpy(x), torch.from_numpy(L), torch.from_numpy(self.labels[idx])


def load_split(cache_z, split_name, data_dir: Path, cache_path: Path, check: int, rng):
    """Stroke store of one split + verification against the raster cache. Returns (store, labels, key_ids, info)."""
    from airdraw.ml.dataset import stroke_cache_path

    sp = stroke_cache_path(cache_path, split_name)
    if not sp.exists():
        raise SystemExit(f"{sp} missing: run scripts/data/build_dataset.py --stroke-cache --stroke-splits {split_name}")
    store, z = StrokeStore.load(sp)
    si = [str(s) for s in cache_z["split_names"]].index(split_name)
    rows = np.where(cache_z["split"] == si)[0]
    ok_rows = np.array_equal(z["cache_index"], rows)
    ok_keys = np.array_equal(z["key_ids"].astype(str), cache_z["key_ids"][rows].astype(str))
    ok_lab = np.array_equal(z["labels"], cache_z["labels"][rows])
    if not (ok_rows and ok_keys and ok_lab and len(store) == len(rows)):
        raise RuntimeError(f"{sp} does not match the raster cache split {split_name} "
                           f"(rows {ok_rows}, key_ids {ok_keys}, labels {ok_lab})")
    images = cache_z["images"]
    size = images.shape[-1]
    pick = rng.choice(len(store), size=min(check, len(store)), replace=False)
    for i in pick:
        img = np.round(rasterize(store.get(int(i)), size=size) * 255).astype(np.uint8)
        if not np.array_equal(img, images[rows[i]]):
            raise RuntimeError(f"{split_name} stroke {i} does not re-rasterize to cached raster row {rows[i]}")
    info = {"n": int(len(rows)), "rows_match": ok_rows, "key_ids_match": ok_keys, "labels_match": ok_lab,
            "raster_bitexact_checked": int(len(pick)), "first_key_ids": [str(k) for k in z["key_ids"][:3]],
            "stroke_cache": str(sp.relative_to(ROOT)) if sp.is_relative_to(ROOT) else str(sp)}
    return store, z["labels"].astype(np.int64), z["key_ids"].astype(str), info


def build_set(store, labels, max_len, limit_per_class=None, n_classes=None):
    idx = np.arange(len(store))
    if limit_per_class:
        idx = np.concatenate([np.where(labels == c)[0][:limit_per_class] for c in range(n_classes)])
    raw_lens = np.array([store.draw_ptr[i + 1] - store.draw_ptr[i] for i in idx])  # strokes (unused, info)
    seqs, n_pts = [], []
    for i in idx:
        d = store.get(int(i))
        n_pts.append(sum(len(s[0]) for s in d))
        seqs.append(encode(d, max_len=max_len))
    n_pts = np.array(n_pts)
    return SeqSet(seqs, labels[idx]), idx, {"n": int(len(idx)), "points_median": float(np.median(n_pts)),
                                       "points_p99": float(np.percentile(n_pts, 99)),
                                       "truncated_frac": float((n_pts > max_len).mean()),
                                       "strokes_median": float(np.median(raw_lens))}


def bucket_batches(lens, bs, gen, chunk_batches=50):
    """Shuffled, length-bucketed batches (deterministic given `gen`)."""
    n = len(lens)
    perm = torch.randperm(n, generator=gen).numpy()
    out = []
    step = bs * chunk_batches
    for i in range(0, n, step):
        c = perm[i:i + step]
        c = c[np.argsort(lens[c], kind="stable")]
        out += [c[j:j + bs] for j in range(0, len(c), bs)]
    order = torch.randperm(len(out), generator=gen).numpy()
    return [out[k] for k in order]


class BucketBatchSampler:
    """Yields (epoch, batch_no, idx) from `bucket_batches(lens, bs, gen)`: the SAME generator draws and batch
    composition as the clean loop, so augmented training sees the clean run's batch order."""

    def __init__(self, lens, bs, gen, max_batches=None):
        self.lens, self.bs, self.gen, self.max_batches, self.epoch = lens, bs, gen, max_batches, 0

    def __len__(self):
        n = math.ceil(len(self.lens) / self.bs)
        return min(n, self.max_batches) if self.max_batches else n

    def __iter__(self):
        for b, idx in enumerate(bucket_batches(self.lens, self.bs, self.gen)):
            if self.max_batches and b >= self.max_batches:
                break  # generator draws already consumed in full, exactly like the clean loop
            yield self.epoch, b, idx


def eval_batches(lens, bs):
    o = np.argsort(lens, kind="stable")
    return [o[i:i + bs] for i in range(0, len(o), bs)]


@torch.inference_mode()
def evaluate(model, ds: SeqSet, bs=1024):
    model.eval()
    n = len(ds)
    logits = torch.zeros(n, model.arch["num_classes"])
    loss = 0.0
    for idx in eval_batches(ds.lens, bs):
        x, L, y = ds.batch(idx)
        lg = model(x, L)
        loss += F.cross_entropy(lg, y, reduction="sum").item()
        logits[torch.from_numpy(idx)] = lg
    y = torch.from_numpy(ds.labels)
    top3 = logits.topk(3, dim=1).indices
    top1 = (top3[:, 0] == y).float().mean().item()
    top3a = (top3 == y[:, None]).any(1).float().mean().item()
    return loss / n, top1, top3a, top3[:, 0].numpy()


@torch.inference_mode()
def latency(model, threads, seq_len, n_feat=N_FEATURES):
    """Same protocol as train_cnn.latency (50 warm-up, 500 timed batch-1 calls; batch 256 throughput),
    at a fixed sequence length. Batch 1 runs WITHOUT packing (lengths=None), as in the live classifier."""
    torch.set_num_threads(threads)
    model.eval()
    x1 = torch.rand(1, seq_len, n_feat)
    for _ in range(50):
        model(x1)
    ts = []
    for _ in range(500):
        t = time.perf_counter()
        model(x1)
        ts.append((time.perf_counter() - t) * 1000)
    xb = torch.rand(256, seq_len, n_feat)
    for _ in range(3):
        model(xb)
    n, t = 10, time.perf_counter()
    for _ in range(n):
        model(xb)
    thr = n * 256 / (time.perf_counter() - t)
    return {"threads": threads, "seq_len": seq_len, "batch1_median_ms": round(float(np.median(ts)), 4),
            "batch1_p95_ms": round(float(np.percentile(ts, 95)), 4), "batch256_seqs_per_s": round(thr, 1)}


def save_confusion(cm, names, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / f"rnn_confusion{tag}.csv", "w", newline="", encoding="utf-8") as f:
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
    ax.set_title("Stroke GRU test confusion (row-normalized)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(RESULTS / f"rnn_confusion{tag}.png", dpi=120)
    plt.close(fig)


def _clean_batches(tr: SeqSet, bs, gen, max_batches):
    for b, idx in enumerate(bucket_batches(tr.lens, bs, gen)):
        if max_batches and b >= max_batches:
            break
        yield tr.batch(idx)


def _aug_batches(loader, st):
    t = time.perf_counter()
    for x, L, y, na, nf, nt, npts in loader:
        st["wait"] += time.perf_counter() - t
        st["aug"] += int(na)
        st["fail"] += int(nf)
        st["trunc"] += int(nt)
        st["pts"] += int(npts)
        yield x, L, y
        t = time.perf_counter()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(QUICKDRAW / "cache_28.npz"))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--clip", type=float, default=1.0, help="gradient-norm clip (RNN safety)")
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--max-len", type=int, default=MAX_LEN)
    ap.add_argument("--limit-per-class", type=int, default=None, help="smoke: N train (N//6 val/test) per class")
    ap.add_argument("--max-batches", type=int, default=None, help="timing: stop each epoch after N batches")
    ap.add_argument("--check", type=int, default=256, help="drawings per split re-rasterized for verification")
    ap.add_argument("--train-threads", type=int, default=None)
    ap.add_argument("--tag", default="")
    # Day 5b augmentation (same flags / semantics as train_cnn.py --augment)
    ap.add_argument("--augment", action="store_true", help="air-style stroke augmentation on TRAIN only")
    ap.add_argument("--aug-config", default=None, help="JSON with AugmentConfig fields (defaults otherwise)")
    ap.add_argument("--aug-p", type=float, default=1.0, help="fraction of train samples augmented per batch")
    ap.add_argument("--aug-seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8, help="DataLoader worker processes (augment only)")
    ap.add_argument("--out", default=None, help="checkpoint (default models/rnn_seq<tag>.pt)")
    args = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    threads = os.cpu_count()
    train_threads = args.train_threads or (max(1, threads - args.workers) if args.augment else threads)
    torch.set_num_threads(train_threads)
    RESULTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    tag = args.tag
    ckpt_path = Path(args.out) if args.out else MODELS / f"rnn_seq{tag}.pt"
    if ckpt_path.resolve().name.startswith("cnn_"):
        raise SystemExit(f"refusing to overwrite a CNN checkpoint {ckpt_path}")
    if args.augment and ckpt_path.resolve() == (MODELS / "rnn_seq.pt").resolve():
        raise SystemExit(f"refusing to overwrite the clean GRU {ckpt_path}: pass --tag _aug (or --out)")

    t0 = time.perf_counter()
    cache = Path(args.cache)
    cz = np.load(cache)
    names = [str(n) for n in cz["class_names"]]
    rng = np.random.default_rng(123)
    sets, split_info, data_info, stores = {}, {}, {}, {}
    for sp in SPLITS:
        store, labels, _, info = load_split(cz, sp, cache.parent, cache, args.check, rng)
        lim = None
        if args.limit_per_class:
            lim = args.limit_per_class if sp == "train" else max(1, args.limit_per_class // 6)
        sets[sp], used, data_info[sp] = build_set(store, labels, args.max_len, lim, len(names))
        stores[sp] = store if len(used) == len(store) else store.subset(used)
        split_info[sp] = info
        print(f"{sp}: {info['n']} in split (rows/key_ids/labels match, {info['raster_bitexact_checked']} re-rasterized "
              f"bit-exact; first key_ids {info['first_key_ids']}); using {data_info[sp]['n']}, points median "
              f"{data_info[sp]['points_median']:.0f}, p99 {data_info[sp]['points_p99']:.0f}, truncated at "
              f"{args.max_len}: {100 * data_info[sp]['truncated_frac']:.2f}%")
    print(f"data ready in {time.perf_counter() - t0:.1f}s")
    tr, va, te = sets["train"], sets["val"], sets["test"]

    seq_cfg = {**SEQ_CONFIG, "max_len": args.max_len}
    aug_info, aug_loader, sampler = None, None, None
    if args.augment:
        from airdraw.ml.augment import AugmentConfig, AugmentedSeqBatches, worker_init
        aug_cfg = AugmentConfig.from_json(args.aug_config) if args.aug_config else AugmentConfig()
        aug_info = {"config": aug_cfg.to_dict(), "config_file": args.aug_config, "p": args.aug_p,
                    "seed": args.aug_seed, "workers": args.workers, "train_threads": train_threads,
                    "applied_to": "train only (val/test clean)",
                    "where": "strokes -> augment (incl. simplify_like_quickdraw, same as air) -> seq.encode",
                    "batching": "batch composition from bucket_batches on CLEAN lengths (same generator draws as "
                                "the clean run); padding per batch to the longest AUGMENTED length"}
        print(f"augment p={args.aug_p}  workers={args.workers}  train threads={train_threads}\n  {aug_cfg.to_dict()}")
    model = DoodleGRU(len(names), n_features=N_FEATURES)
    n_params = count_params(model)
    print(f"DoodleGRU params: {n_params:,}  arch {model.arch}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(tr) / args.batch)
    if args.max_batches:
        steps_per_epoch = min(steps_per_epoch, args.max_batches)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr * 3, total_steps=args.epochs * steps_per_epoch,
                                                pct_start=0.2)
    gen = torch.Generator().manual_seed(0)
    if args.augment:
        sampler = BucketBatchSampler(tr.lens, args.batch, gen, args.max_batches)
        ds = AugmentedSeqBatches(stores["train"], tr.labels, aug_cfg, p=args.aug_p, seed=args.aug_seed,
                                 max_len=args.max_len)
        aug_loader = torch.utils.data.DataLoader(
            ds, sampler=sampler, batch_size=None, num_workers=args.workers,
            persistent_workers=args.workers > 0, prefetch_factor=4 if args.workers else None,
            worker_init_fn=worker_init if args.workers else None)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    curve, best, best_epoch, bad = [], float("inf"), 0, 0
    t_train = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        tot, n = 0.0, 0
        st = {"aug": 0, "fail": 0, "trunc": 0, "pts": 0, "wait": 0.0, "steps": 0, "padded": 0}
        if aug_loader is not None:
            sampler.epoch = ep
            batch_iter = _aug_batches(aug_loader, st)
        else:
            batch_iter = _clean_batches(tr, args.batch, gen, args.max_batches)
        for x, L, y in batch_iter:
            st["steps"] += int(L.sum())
            st["padded"] += x.shape[0] * x.shape[1]
            loss = F.cross_entropy(model(x, L), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            opt.step()
            sched.step()
            tot += loss.item() * len(y)
            n += len(y)
        t_tr = time.perf_counter() - t_ep
        vl, va1, va3, _ = evaluate(model, va)
        sec = time.perf_counter() - t_ep
        row = {"epoch": ep, "train_loss": round(tot / n, 5), "val_loss": round(vl, 5), "val_acc": round(va1, 5),
               "val_top3": round(va3, 5), "seconds": round(sec, 2), "train_seconds": round(t_tr, 2),
               "mean_len": round(st["steps"] / n, 2), "pad_frac": round(1 - st["steps"] / max(st["padded"], 1), 4)}
        extra = ""
        if aug_loader is not None:
            row.update({"aug_samples": st["aug"], "aug_failures": st["fail"],
                        "aug_mean_points": round(st["pts"] / max(st["aug"] - st["fail"], 1), 2),
                        "aug_truncated_frac": round(st["trunc"] / max(st["aug"] - st["fail"], 1), 4),
                        "data_wait_s": round(st["wait"], 2)})
            extra = (f"  aug {st['aug']} (fail {st['fail']}, pts {row['aug_mean_points']:.1f}, trunc "
                     f"{100 * row['aug_truncated_frac']:.1f}%), waited on data {st['wait']:.1f}s")
        curve.append(row)
        print(f"epoch {ep:2d}  train {tot / n:.4f}  val {vl:.4f}  val acc {va1:.4f}  top3 {va3:.4f}  "
              f"{sec:.1f}s ({n} samples, {n / t_tr:.0f}/s, mean len {row['mean_len']:.1f}, pad "
              f"{100 * row['pad_frac']:.1f}%){extra}", flush=True)
        if vl < best:
            best, best_epoch, bad = vl, ep, 0
            torch.save({"state_dict": model.state_dict(), "class_names": names, "arch": model.arch,
                        "seq": seq_cfg, "params": n_params, "epoch": ep, "val_loss": vl,
                        "augmentation": aug_info,
                        "input": "float32 (B,T,5) = airdraw.ml.seq.encode(airdraw.ml.strokes.prepare(...)); "
                                 "logits from the last valid step"}, ckpt_path)
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop: no val-loss improvement for {args.patience} epochs")
                break
    train_sec = time.perf_counter() - t_train
    aug_loader = None  # release DataLoader workers before timing latency

    ckpt = torch.load(ckpt_path, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    _, va1, va3, _ = evaluate(model, va)
    _, te1, te3, pred = evaluate(model, te)
    yt = te.labels
    k = len(names)
    cm = np.bincount(yt * k + pred, minlength=k * k).reshape(k, k)
    per_class = {names[c]: round(float(cm[c, c] / max(cm[c].sum(), 1)), 4) for c in range(k)}
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    pairs = sorted(((cmn[i, j] + cmn[j, i], i, j) for i in range(k) for j in range(i + 1, k)), reverse=True)
    top_pairs = [{"a": names[i], "b": names[j], "a_as_b": round(float(cmn[i, j]), 4),
                  "b_as_a": round(float(cmn[j, i]), 4), "sum": round(float(s), 4)} for s, i, j in pairs[:10]]

    med_len = int(np.median(te.lens))
    lat = {"median_len": latency(model, threads, med_len), "max_len": latency(model, threads, args.max_len)}
    lat1 = {"median_len": latency(model, 1, med_len), "max_len": latency(model, 1, args.max_len)}
    torch.set_num_threads(threads)

    metrics = {
        "model": "DoodleGRU", "classes": k, "params": n_params, "arch": model.arch, "seq": seq_cfg,
        "train_n": len(tr), "val_n": len(va), "test_n": len(te), "split_verification": split_info,
        "augmentation": aug_info, "train_threads": train_threads,
        "data": data_info, "checkpoint": rel(ckpt_path), "epochs_run": len(curve), "best_epoch": best_epoch,
        "val_top1": round(va1, 4), "val_top3": round(va3, 4), "test_top1": round(te1, 4), "test_top3": round(te3, 4),
        "train_seconds": round(train_sec, 1), "seconds_per_epoch": round(train_sec / len(curve), 1),
        "latency_cpu": lat, "latency_cpu_1thread": lat1,
        "latency_note": "model forward only, batch 1, no packing, random input of the given length; "
                        "50 warm-up + 500 timed calls (same protocol as train_cnn.py)",
        "per_class_test_acc": per_class, "top_confused_pairs": top_pairs,
        "optimizer": f"AdamW wd={args.weight_decay}, OneCycle max_lr={args.lr * 3} pct_start 0.2, batch {args.batch}, "
                     f"grad clip {args.clip}, length-bucketed batches",
        "loss": "cross-entropy on the last valid state of full drawings (no intermediate-step loss)",
        "limit_per_class": args.limit_per_class, "max_batches": args.max_batches,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / f"rnn_metrics{tag}.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open(RESULTS / f"rnn_curve{tag}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(curve[0]))
        w.writeheader()
        w.writerows(curve)
    save_confusion(cm, names, tag)

    print(f"\nbest epoch {best_epoch}/{len(curve)}  train {train_sec:.0f}s ({train_sec / len(curve):.1f}s/epoch)")
    print(f"val  top-1 {va1:.4f}  top-3 {va3:.4f}")
    print(f"test top-1 {te1:.4f}  top-3 {te3:.4f}")
    for nm, d in (("default", lat), ("1 thread", lat1)):
        for key, v in d.items():
            print(f"latency {nm} ({v['threads']} thr, T={v['seq_len']}): batch1 median {v['batch1_median_ms']} ms, "
                  f"p95 {v['batch1_p95_ms']} ms, batch256 {v['batch256_seqs_per_s']} seq/s")
    print("\nTop-10 confused pairs (row-normalized test confusion):")
    for p in top_pairs:
        print(f"  {p['a']} <-> {p['b']}: {p['a']}->{p['b']} {p['a_as_b']:.3f}, {p['b']}->{p['a']} {p['b_as_a']:.3f}")
    print("\n| class | test acc |\n|---|---|")
    for n_, a in sorted(per_class.items(), key=lambda kv: kv[1]):
        print(f"| {n_} | {a:.3f} |")


if __name__ == "__main__":
    main()
