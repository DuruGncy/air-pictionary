"""Day 2: build the Quick, Draw! raster dataset cache with the SHARED rasterizer (airdraw.strokes).

Reads configs/categories.txt, loads data/quickdraw/<name>.ndjson (simplified records), splits each
class deterministically by a hash of key_id (6000 train / 1000 val / 1000 test), rasterizes with
the same code path air drawings will use, and caches to data/quickdraw/cache_<size>.npz.

Usage: .venv\\Scripts\\python.exe build_dataset.py [--size 28] [--limit-per-class N] [--workers 16]
Day 4: .venv\\Scripts\\python.exe build_dataset.py --stroke-cache   (train-split strokes for augmentation,
       aligned by key_id with the existing cache; train_cnn.py --augment builds it on demand too)
Day 5: .venv\\Scripts\\python.exe build_dataset.py --stroke-cache --stroke-splits val test   (val/test strokes for
       the stroke-sequence model, same construction; the existing train stroke cache is untouched)
"""
import argparse
import hashlib
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from airdraw.categories import read_categories
from airdraw.strokes import load_ndjson, prepare, rasterize

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "quickdraw"
SPLITS = ("train", "val", "test")


def ndjson_path(name: str, data_dir: Path = DATA) -> Path:
    return data_dir / f"{name.replace(' ', '_')}.ndjson"


def key_hash(key_id) -> str:
    return hashlib.md5(str(key_id).encode()).hexdigest()


def split_records(recs: list[dict], n_train: int, n_val: int, n_test: int):
    """Deterministic split: sort by md5(key_id), then take train/val/test in that order.

    Independent of file order and of how many records were downloaded, so the test set stays
    fixed across reruns (as long as the same records are present).
    """
    recs = sorted(recs, key=lambda r: key_hash(r["key_id"]))
    a, b, c = n_train, n_train + n_val, n_train + n_val + n_test
    return {"train": recs[:a], "val": recs[a:b], "test": recs[b:c]}


def _rasterize_chunk(args):
    drawings, size = args
    return np.stack([np.round(rasterize(prepare({"drawing": d}, "quickdraw"), size=size) * 255).astype(np.uint8)
                     for d in drawings]) if drawings else np.zeros((0, size, size), np.uint8)


def save_samples(images, labels, split, names, out: Path, per_class=8, seed=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)
    n = len(names)
    fig, axes = plt.subplots(n, per_class, figsize=(per_class * 0.9 + 1.6, n * 0.9))
    axes = np.atleast_2d(axes)
    tr = np.where(split == 0)[0]
    for ci, name in enumerate(names):
        idx = tr[labels[tr] == ci]
        pick = rng.choice(idx, size=min(per_class, len(idx)), replace=False) if len(idx) else []
        for j in range(per_class):
            ax = axes[ci, j]
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if j < len(pick):
                ax.imshow(images[pick[j]], cmap="gray", vmin=0, vmax=255)
        axes[ci, 0].set_ylabel(name, rotation=0, ha="right", va="center", fontsize=8)
    fig.suptitle(f"Training rasters ({images.shape[1]}x{images.shape[2]}), {per_class} random per class")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.6 / fig.get_figheight()))  # leave room for the suptitle
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)


def stroke_cache_path(cache_path: Path, split_name: str = "train") -> Path:
    cache_path = Path(cache_path)
    return cache_path.with_name(f"strokes_{split_name}_{cache_path.stem}.npz")


def build_stroke_cache(cache_path: Path, data_dir: Path = DATA, split_name: str = "train",
                       out: Path | None = None) -> Path:
    """Day 4: cache the normalized STROKES of one split, aligned 1:1 with the raster cache.

    Train-time augmentation needs strokes, but cache_<size>.npz only stores rasters + key_ids. Instead
    of re-deriving the split (which depends on the exact records present), we look up each cached
    key_id in the ndjson files, so the split is by construction IDENTICAL to Day 2. Output order =
    the order of that split's rows in the raster cache; `cache_index` stores those row numbers.
    The raster cache itself is not modified.
    """
    from airdraw.augment import StrokeStore

    z = np.load(cache_path)
    names = [str(n) for n in z["class_names"]]
    si = [str(s) for s in z["split_names"]].index(split_name)
    rows = np.where(z["split"] == si)[0]
    labels, key_ids = z["labels"][rows], z["key_ids"][rows]
    t0 = time.perf_counter()
    found: dict[tuple[int, str], list] = {}
    for ci, name in enumerate(names):
        need = set(key_ids[labels == ci].tolist())
        for r in load_ndjson(ndjson_path(name, Path(data_dir))):
            k = str(r["key_id"])
            if k in need:
                found[(ci, k)] = r["drawing"]
    missing = [(int(c), str(k)) for c, k in zip(labels, key_ids) if (int(c), str(k)) not in found]
    if missing:
        raise RuntimeError(f"{len(missing)} cached key_ids not found in ndjson (e.g. {missing[:3]})")
    store = StrokeStore.pack(prepare({"drawing": found[(int(c), str(k))]}, "quickdraw")
                             for c, k in zip(labels, key_ids))
    out = Path(out) if out else stroke_cache_path(cache_path, split_name)
    store.save(out, cache_index=rows, labels=labels, key_ids=key_ids, split_name=split_name)
    print(f"stroke cache: {len(store)} {split_name} drawings, {len(store.coords)} points -> {out} "
          f"({out.stat().st_size / 1e6:.1f} MB, {time.perf_counter() - t0:.1f}s)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=28)
    ap.add_argument("--categories", default=str(ROOT / "configs" / "categories.txt"))
    ap.add_argument("--n-train", type=int, default=6000)
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--n-test", type=int, default=1000)
    ap.add_argument("--limit-per-class", type=int, default=None,
                    help="smoke test: use only N records per class (split scaled 6:1:1)")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--data-dir", default=str(DATA))
    ap.add_argument("--out", default=None)
    ap.add_argument("--samples", default=str(ROOT / "results" / "day2_samples.png"))
    ap.add_argument("--stroke-cache", action="store_true",
                    help="Day 4: only build strokes_train_<cache>.npz from an EXISTING raster cache (no re-rasterizing)")
    ap.add_argument("--stroke-splits", nargs="+", default=["train"], choices=list(SPLITS),
                    help="Day 5: which splits --stroke-cache builds (default train; e.g. val test)")
    args = ap.parse_args()

    if args.stroke_cache:
        cache = Path(args.out) if args.out else Path(args.data_dir) / f"cache_{args.size}.npz"
        for sp in args.stroke_splits:
            build_stroke_cache(cache, Path(args.data_dir), split_name=sp)
        return

    names = read_categories(Path(args.categories))
    n_tr, n_va, n_te = args.n_train, args.n_val, args.n_test
    if args.limit_per_class:
        L = args.limit_per_class
        n_va = n_te = max(1, L // 8)
        n_tr = L - n_va - n_te
    print(f"{len(names)} categories, per class {n_tr}/{n_va}/{n_te}, size {args.size}")

    t0 = time.perf_counter()
    jobs, meta = [], []  # one job per (class, split)
    for ci, name in enumerate(names):
        p = ndjson_path(name, Path(args.data_dir))
        if not p.exists():
            raise FileNotFoundError(p)
        recs = [r for r in load_ndjson(p) if r.get("recognized", True)]
        if args.limit_per_class:
            recs = recs[:args.limit_per_class * 2]  # a superset, then the hash split picks
        parts = split_records(recs, n_tr, n_va, n_te)
        short = [s for s, want in zip(SPLITS, (n_tr, n_va, n_te)) if len(parts[s]) < want]
        if short:
            print(f"  WARNING {name}: only {len(recs)} records, short in {short}")
        for si, s in enumerate(SPLITS):
            rs = parts[s]
            # chunk so all workers stay busy
            for k in range(0, len(rs), 500):
                chunk = rs[k:k + 500]
                jobs.append(([r["drawing"] for r in chunk], args.size))
                meta.append((ci, si, [str(r["key_id"]) for r in chunk]))
    t_load = time.perf_counter() - t0
    print(f"loaded + split in {t_load:.1f}s, {len(jobs)} chunks")

    t1 = time.perf_counter()
    with Pool(args.workers) as pool:
        results = pool.map(_rasterize_chunk, jobs, chunksize=1)
    t_rast = time.perf_counter() - t1

    images = np.concatenate(results)
    labels = np.concatenate([np.full(len(m[2]), m[0], np.int16) for m in meta])
    split = np.concatenate([np.full(len(m[2]), m[1], np.int8) for m in meta])
    key_ids = np.array([k for m in meta for k in m[2]])
    out = Path(args.out) if args.out else Path(args.data_dir) / f"cache_{args.size}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, images=images, labels=labels, split=split, split_names=np.array(SPLITS),
                        class_names=np.array(names), key_ids=key_ids, size=args.size)
    print(f"rasterized {len(images)} drawings in {t_rast:.1f}s "
          f"({len(images) / max(t_rast, 1e-9):.0f}/s, {args.workers} workers)")
    for si, s in enumerate(SPLITS):
        print(f"  {s}: {(split == si).sum()}")
    print(f"saved {out} ({out.stat().st_size / 1e6:.1f} MB), total {time.perf_counter() - t0:.1f}s")

    save_samples(images, labels, split, names, Path(args.samples))
    print(f"saved {args.samples}")


if __name__ == "__main__":
    main()
