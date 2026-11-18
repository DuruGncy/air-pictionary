"""Day 5 speech-to-text benchmark: which Whisper size is accurate AND fast enough for the race?

1) Record (interactive): you are prompted to say each of the 30 category words plus a few
   guess-like phrases. Each answer is cut by the same energy VAD as the live game and saved to
   data/stt_bench/NN_<prompt>.wav (+ manifest.json). Stay quiet for the first 2 s (noise floor).
2) Transcribe every WAV with each model in --sizes (same settings as the game: int8, greedy,
   English, category prompt) and report per size:
     match acc  = matcher category == expected category (what the game needs)
     raw acc    = normalised transcript == normalised prompt (Whisper alone, no matcher help)
     stt ms     = median / p95 per utterance (warm-up call excluded), model load + warm-up time,
     RSS        = process memory after loading (psutil only if installed; cumulative over sizes).
   First run of a size downloads it from Hugging Face into models/whisper/
   (tiny.en ~75 MB, base.en ~145 MB, small.en ~480 MB).

No camera/MediaPipe runs here, so latencies are lower than in-game (no CPU contention).

Usage:
  .venv\\Scripts\\python.exe scripts\\bench\\bench_stt.py                # record, then transcribe
  .venv\\Scripts\\python.exe scripts\\bench\\bench_stt.py --from-wavs    # reuse data/stt_bench
  .venv\\Scripts\\python.exe scripts\\bench\\bench_stt.py --from-wavs --sizes tiny.en,base.en
Writes results/stt/stt_bench<tag>.csv and .md.
"""
import argparse
import csv
import json
import queue
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # repo root: scripts/<stage>/<name>.py
sys.path.insert(0, str(ROOT))

from airdraw.categories import read_categories  # noqa: E402
from airdraw.game.matching import GuessMatcher, normalize  # noqa: E402
from airdraw.game.speech import FRAME, SR, EnergyVAD, VoiceListener, resample, write_wav  # noqa: E402
from airdraw.paths import DATA, RESULTS_STT, rel  # noqa: E402

PHRASES = [("is it a duck", "duck"), ("I think it's a smiley face", "smiley face"),
           ("glasses", "eyeglasses"), ("maybe a cat", "cat"), ("dog, no, cat", "cat"),
           ("coffee mug", "mug"), ("lightning bolt", "lightning"), ("I think it's a car", "car")]


def items(categories):
    """[(file stem, prompt, expected category)] in a fixed order."""
    out = [(p, p) for p in categories] + PHRASES
    return [(f"{i:02d}_{re.sub('[^a-zA-Z]+', '_', p)}", p, e) for i, (p, e) in enumerate(out)]


def rss_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2 ** 20
    except ImportError:
        return None


def record(wav_dir: Path, its, mic=None, timeout_s=8.0):
    import sounddevice as sd
    q = queue.Queue()
    sr = SR

    def cb(indata, frames, t, status):
        q.put((time.perf_counter(), indata[:, 0].copy()))

    try:
        stream = sd.InputStream(samplerate=SR, channels=1, dtype="float32", blocksize=FRAME,
                                device=mic, callback=cb)
    except Exception:
        sr = int(sd.query_devices(mic, "input")["default_samplerate"])
        stream = sd.InputStream(samplerate=sr, channels=1, dtype="float32",
                                blocksize=int(round(FRAME * sr / SR)), device=mic, callback=cb)
    vad = EnergyVAD()
    manifest = []
    buf = np.zeros(0, np.float32)

    def frames_until(deadline, want_utt=True):
        nonlocal buf
        while time.perf_counter() < deadline:
            try:
                t, block = q.get(timeout=0.1)
            except queue.Empty:
                continue
            block = resample(block, sr) if sr != SR else block
            buf = np.concatenate([buf, block])
            n = len(buf) // FRAME
            for i in range(n):
                for utt in vad.feed(buf[i * FRAME:(i + 1) * FRAME], t):
                    if want_utt:
                        buf = buf[n * FRAME:]
                        return utt
            buf = buf[n * FRAME:]
        return None

    wav_dir.mkdir(parents=True, exist_ok=True)
    with stream:
        print("Stay quiet for 2 s (measuring the noise floor)...")
        frames_until(time.perf_counter() + 2.0, want_utt=False)
        print(f"noise rms {vad.noise:.4f} -> start threshold {vad.start_thr:.4f}\n")
        for k, (stem, prompt, expected) in enumerate(its):
            for attempt in range(2):
                vad.reset()
                while not q.empty():  # ignore what was said while reading the prompt line
                    q.get_nowait()
                buf = np.zeros(0, np.float32)
                print(f"[{k + 1}/{len(its)}] say: \"{prompt}\"" + ("   (again)" if attempt else ""))
                utt = frames_until(time.perf_counter() + timeout_s)
                if utt is not None:
                    break
                print("  ...nothing heard")
            if utt is None:
                print("  skipped")
                continue
            write_wav(wav_dir / f"{stem}.wav", utt["audio"])
            manifest.append(dict(file=f"{stem}.wav", prompt=prompt, expected=expected,
                                 speech_ms=round(utt["speech_ms"]), rms=round(utt["rms"], 4)))
            print(f"  ok: {utt['speech_ms']:.0f} ms speech, rms {utt['rms']:.3f}")
            time.sleep(0.3)
    (wav_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nSaved {len(manifest)} recordings to {wav_dir}")


def load_manifest(wav_dir: Path, its):
    mpath = wav_dir / "manifest.json"
    if mpath.exists():
        return json.loads(mpath.read_text())
    # no manifest (e.g. synthesized test audio): match the fixed file names
    return [dict(file=f"{stem}.wav", prompt=p, expected=e) for stem, p, e in its
            if (wav_dir / f"{stem}.wav").exists()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", default="tiny.en,base.en,small.en")
    ap.add_argument("--from-wavs", action="store_true", help="skip recording, use the WAVs in --wav-dir")
    ap.add_argument("--wav-dir", type=Path, default=DATA / "stt_bench")
    ap.add_argument("--results", type=Path, default=RESULTS_STT, help="output folder (default results/stt)")
    ap.add_argument("--tag", default="", help="suffix for the output files (e.g. _sapi)")
    ap.add_argument("--threads", type=int, default=2, help="CTranslate2 cpu_threads (same default as the game)")
    ap.add_argument("--beam", type=int, default=1)
    ap.add_argument("--mic", type=int, default=None, help="sounddevice input index (default device)")
    args = ap.parse_args()

    cats = read_categories()
    its = items(cats)
    if not args.from_wavs:
        record(args.wav_dir, its, mic=args.mic)
    entries = load_manifest(args.wav_dir, its)
    if not entries:
        sys.exit(f"no WAVs in {args.wav_dir}")
    matcher = GuessMatcher.from_config(cats)
    sizes = [s.strip() for s in args.sizes.split(",") if s.strip()]
    rows, summary = [], []
    for size in sizes:
        print(f"\n== {size} ==")
        vl = VoiceListener(size, cats, cpu_threads=args.threads, beam_size=args.beam, verbose=False)
        t = time.perf_counter()
        vl.load()
        total_load = (time.perf_counter() - t) * 1000.0
        mem = rss_mb()
        ms, ok_match, ok_raw = [], 0, 0
        for e in entries:
            r = vl.transcribe_file(args.wav_dir / e["file"])
            m = matcher.match(r["text"])
            good = m.category == e["expected"]
            raw = normalize(r["text"]) == normalize(e["prompt"])
            ok_match += good
            ok_raw += raw
            ms.append(r["stt_ms"])
            rows.append(dict(size=size, file=e["file"], prompt=e["prompt"], expected=e["expected"],
                             text=r["text"], matched=m.category or "", how=m.how or "",
                             match_ok=int(good), raw_ok=int(raw), stt_ms=f"{r['stt_ms']:.1f}",
                             audio_ms=f"{r['audio_ms']:.0f}"))
            flag = "ok " if good else "XX "
            print(f"  {flag}{e['prompt']!r:32} -> {r['text']!r:40} {m.category or '-':12} {r['stt_ms']:6.0f} ms")
        n = len(entries)
        summary.append(dict(size=size, n=n, match_acc=ok_match / n, raw_acc=ok_raw / n,
                            stt_median=float(np.median(ms)), stt_p95=float(np.percentile(ms, 95)),
                            load_ms=vl.load_ms, warmup_ms=vl.warmup_ms, total_load_ms=total_load,
                            rss_mb=mem))
        del vl

    args.results.mkdir(parents=True, exist_ok=True)
    csv_path = args.results / f"stt_bench{args.tag}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = [f"# Day 5 STT benchmark{args.tag}", "",
             f"WAVs: `{rel(args.wav_dir)}` ({len(entries)} utterances); cpu_threads={args.threads}, "
             f"beam={args.beam}, int8, language=en, category initial_prompt, no camera running.", "",
             "| Model | n | Match acc | Raw acc | STT median (ms) | STT p95 (ms) | Load (ms) | Warm-up (ms) | RSS after load (MB) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for s in summary:
        rss = "n/a" if s["rss_mb"] is None else f"{s['rss_mb']:.0f}"
        lines.append(f"| {s['size']} | {s['n']} | {s['match_acc']:.1%} | {s['raw_acc']:.1%} | "
                     f"{s['stt_median']:.0f} | {s['stt_p95']:.0f} | {s['load_ms']:.0f} | "
                     f"{s['warmup_ms']:.0f} | {rss} |")
    lines += ["", "Match acc = matcher category == expected; raw acc = normalised transcript == prompt.",
              "Load includes the first-run download if the model was not cached. RSS is cumulative "
              "(models loaded in sequence in one process).", "", "## Misses", ""]
    for r in rows:
        if not r["match_ok"]:
            lines.append(f"- {r['size']}: \"{r['prompt']}\" -> \"{r['text']}\" (matched: {r['matched'] or '-'})")
    md_path = args.results / f"stt_bench{args.tag}.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines[4:4 + len(summary) + 2]))
    print(f"\n{csv_path}\n{md_path}")


if __name__ == "__main__":
    main()
