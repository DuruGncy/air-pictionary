"""Dataset helpers shared by several scripts (moved verbatim from build_dataset.py and eval_air.py).

* Quick, Draw! stroke cache: `ndjson_path`, `stroke_cache_path`, `build_stroke_cache` (Day 4/5,
  used by build_dataset, train_cnn, train_rnn, eval_air).
* Air drawings: `load_air` (all records of a folder of ndjson files) and `predict` (batched CNN
  softmax), used by eval_air, export_onnx and calibration.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from airdraw.ml.strokes import load_ndjson, prepare
from airdraw.paths import QUICKDRAW

DATA = QUICKDRAW  # default Quick, Draw! ndjson folder (data/quickdraw)


def ndjson_path(name: str, data_dir: Path = DATA) -> Path:
    return data_dir / f"{name.replace(' ', '_')}.ndjson"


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
    from airdraw.ml.augment import StrokeStore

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


def load_air(folder: Path, class_names: list[str]) -> list[dict]:
    """All records of all *.ndjson in `folder` (a file may hold several records, e.g. repeated round targets)."""
    out = []
    for f in sorted(folder.glob("*.ndjson")):
        recs = load_ndjson(f)
        for i, r in enumerate(recs):
            if r["word"] not in class_names:
                print(f"  skip {f.name}#{i}: word {r['word']!r} not a model class")
                continue
            name = f.name if len(recs) == 1 else f"{f.name}#{i}"
            out.append({"file": name, "word": r["word"], "drawing": r["drawing"]})
    return out


@torch.inference_mode()
def predict(model, x: np.ndarray, bs: int = 1024) -> np.ndarray:
    """(N, H, W) float32 in [0, 1] -> softmax probs (N, C)."""
    probs = []
    for i in range(0, len(x), bs):
        lg = model(torch.from_numpy(x[i:i + bs]).unsqueeze(1))
        probs.append(torch.softmax(lg, dim=1).numpy())
    return np.concatenate(probs)
