"""Download a subset of Quick, Draw! (simplified ndjson) by streaming.

For each category in configs/categories.txt, stream
https://storage.googleapis.com/quickdraw_dataset/full/simplified/<category>.ndjson
line by line (no full-file download), keep only records with "recognized": true,
stop after --per-class kept records and write them to
<out>/<category with spaces replaced by _>.ndjson.

Simplified format: strokes aligned to the top-left, scaled to 0-255, resampled at
1 px spacing, then simplified with RDP (epsilon 2.0). There are no timestamps.
Each record keeps the original fields: word, countrycode, timestamp, recognized,
key_id, drawing.

Known bias: records are taken in file order (the first N recognized drawings).
The files are not sorted by quality, so this is fine, but it is not a random sample.

Resumable: a category whose output file already has >= N lines is skipped.
Output goes to a temp file that is renamed on completion, so an interrupted
download never leaves a half file that looks complete.

Usage:
    python scripts/data/download_quickdraw.py --per-class 8000
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # repo root: scripts/<stage>/<name>.py
sys.path.insert(0, str(ROOT))

from airdraw.categories import read_categories  # noqa: E402
from airdraw.paths import CONFIGS, QUICKDRAW  # noqa: E402

BASE = "https://storage.googleapis.com/quickdraw_dataset/full/simplified/"
RETRIES = 3


def count_lines(path):
    with open(path, "rb") as f:
        return sum(1 for _ in f)


def stream_category(cat, n, tmp_path):
    """Stream one category into tmp_path. Returns (kept, scanned)."""
    url = BASE + urllib.parse.quote(cat) + ".ndjson"
    kept = scanned = 0
    with urllib.request.urlopen(url, timeout=30) as resp, \
            open(tmp_path, "w", encoding="utf-8", newline="\n") as out:
        for raw in resp:
            raw = raw.strip()
            if not raw:
                continue
            scanned += 1
            rec = json.loads(raw)
            if rec.get("recognized") is True:
                out.write(json.dumps(rec, separators=(",", ":")) + "\n")
                kept += 1
                if kept >= n:
                    break
    return kept, scanned


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--categories", default=str(CONFIGS / "categories.txt"))
    ap.add_argument("--per-class", type=int, default=8000)
    ap.add_argument("--out", default=str(QUICKDRAW))
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    cats = read_categories(args.categories)
    total_mb = 0.0
    for cat in cats:
        fname = cat.replace(" ", "_") + ".ndjson"
        final = os.path.join(args.out, fname)
        tmp = final + ".part"
        if os.path.exists(final) and count_lines(final) >= args.per_class:
            print(f"{cat:12s} skip (already has >= {args.per_class})")
            total_mb += os.path.getsize(final) / 1e6
            continue
        t0 = time.time()
        result = None
        for attempt in range(1, RETRIES + 1):
            try:
                result = stream_category(cat, args.per_class, tmp)
                break
            except (urllib.error.URLError, OSError, TimeoutError) as e:
                print(f"{cat:12s} attempt {attempt}/{RETRIES} failed: {e}")
                time.sleep(2 * attempt)
        if result is None:
            print(f"{cat:12s} FAILED")
            if os.path.exists(tmp):
                os.remove(tmp)
            continue
        kept, scanned = result
        os.replace(tmp, final)
        mb = os.path.getsize(final) / 1e6
        total_mb += mb
        note = "" if kept >= args.per_class else "  WARNING: fewer than requested"
        print(f"{cat:12s} kept={kept} scanned={scanned} "
              f"{time.time() - t0:.1f}s {mb:.1f} MB{note}", flush=True)
    print(f"total {total_mb:.1f} MB")


if __name__ == "__main__":
    main()
