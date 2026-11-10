"""Synthesise the game sounds (numpy only, deterministic) into assets/sounds/<name>.wav.

16-bit mono 44.1 kHz, peak normalised to about -6 dBFS, short fades so nothing clicks.
Example: python scripts/tools/make_sounds.py [--out DIR]
"""
import argparse
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # repo root: scripts/<stage>/<name>.py
sys.path.insert(0, str(ROOT))

from airdraw.paths import SOUNDS  # noqa: E402

SR = 44100
PEAK = 10 ** (-6 / 20)  # -6 dBFS
FADE_MS = 4.0


def osc(kind, freq, dur, phase=0.0):
    """Waveform of `dur` seconds. freq may be a scalar or a per-sample array (glide)."""
    n = int(round(dur * SR))
    f = np.full(n, float(freq)) if np.isscalar(freq) else np.asarray(freq, float)
    ph = 2 * np.pi * np.cumsum(f) / SR + phase
    if kind == "sine":
        return np.sin(ph)
    if kind == "square":
        return np.sign(np.sin(ph)) * 0.6
    if kind == "triangle":
        return 2 / np.pi * np.arcsin(np.sin(ph))
    raise ValueError(kind)


def adsr(n, a=0.005, d=0.03, s=0.7, r=0.05):
    """ADSR envelope over n samples (times in seconds)."""
    na, nd, nr = int(a * SR), int(d * SR), int(r * SR)
    ns = max(n - na - nd - nr, 0)
    env = np.concatenate([
        np.linspace(0, 1, na, endpoint=False),
        np.linspace(1, s, nd, endpoint=False),
        np.full(ns, s),
        np.linspace(s, 0, nr),
    ])
    return np.resize(env, n) if len(env) != n else env


def note(freq, dur, kinds=(("sine", 1.0),), **env):
    """One enveloped note: a mix of waveforms at the same pitch."""
    x = sum(w * osc(k, freq, dur) for k, w in kinds)
    return x * adsr(len(x), **env)


def seq(notes, gap=0.0):
    parts = []
    for n in notes:
        parts.append(n)
        if gap:
            parts.append(np.zeros(int(gap * SR)))
    return np.concatenate(parts)


def overlay(*layers):
    n = max(len(x) for x in layers)
    out = np.zeros(n)
    for x in layers:
        out[:len(x)] += x
    return out


def at(x, start, total):
    """Place x starting at `start` seconds in a buffer of `total` seconds."""
    out = np.zeros(int(total * SR))
    i = int(start * SR)
    seg = x[:max(len(out) - i, 0)]
    out[i:i + len(seg)] += seg
    return out


def finish(x):
    """Fade in/out a few ms, normalise the peak to -6 dBFS."""
    x = np.asarray(x, float).copy()
    nf = int(FADE_MS / 1000 * SR)
    x[:nf] *= np.linspace(0, 1, nf)
    x[-nf:] *= np.linspace(1, 0, nf)
    return x / np.max(np.abs(x)) * PEAK


MIX = (("sine", 0.7), ("triangle", 0.3))
BRIGHT = (("triangle", 0.6), ("square", 0.25), ("sine", 0.3))
ROBOT = (("square", 0.5), ("triangle", 0.4))


def midi(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def build():
    s = {}
    # round_start: rising two-note chirp (C5 -> G5), ~250 ms
    s["round_start"] = seq([note(midi(72), 0.11, MIX, r=0.03), note(midi(79), 0.14, MIX, r=0.08)])
    # tick: short sine blip A5, ~80 ms
    s["tick"] = note(880, 0.08, (("sine", 1.0),), a=0.003, d=0.03, s=0.4, r=0.03)
    # go: higher bright blip with a small upward glide, ~150 ms
    glide = np.linspace(1175, 1568, int(0.15 * SR))
    s["go"] = osc("sine", glide, 0.15) * 0.8 * adsr(int(0.15 * SR), a=0.004, d=0.05, s=0.6, r=0.06) \
        + 0.3 * osc("triangle", glide, 0.15) * adsr(int(0.15 * SR), a=0.004, d=0.05, s=0.6, r=0.06)
    # wrong: soft low buzz, square+triangle sliding down 196 -> 130 Hz, ~180 ms
    g = np.linspace(196, 130, int(0.18 * SR))
    s["wrong"] = (0.6 * osc("triangle", g, 0.18) + 0.4 * osc("square", g, 0.18)) \
        * adsr(int(0.18 * SR), a=0.008, d=0.05, s=0.6, r=0.08)
    # correct: bright ascending arpeggio C5 E5 G5 C6, ~350 ms
    s["correct"] = overlay(*[at(note(midi(m), 0.14 if i < 3 else 0.2, BRIGHT, a=0.004, d=0.05, s=0.6, r=0.08),
                                i * 0.05, 0.35) for i, m in enumerate((72, 76, 79, 84))])
    # ai_wins: descending robotic square/triangle motif with slight detune buzz, ~400 ms
    s["ai_wins"] = seq([note(midi(m), d, ROBOT, a=0.004, d=0.03, s=0.7, r=0.03)
                        for m, d in ((79, 0.09), (74, 0.09), (70, 0.09), (62, 0.133))], gap=0.0)
    # match_win: major fanfare, C5 C5 E5 G5 then held C6 + chord, ~900 ms
    fan = seq([note(midi(72), 0.11, BRIGHT, r=0.03), note(midi(72), 0.11, BRIGHT, r=0.03),
               note(midi(76), 0.11, BRIGHT, r=0.03), note(midi(79), 0.11, BRIGHT, r=0.03)])
    hold = overlay(*[note(midi(m), 0.46, BRIGHT, a=0.008, d=0.1, s=0.7, r=0.25) for m in (72, 76, 79, 84)])
    s["match_win"] = overlay(fan, at(hold, 0.44, 0.9))
    # match_lose: minor descending fanfare in low triangle/square, ending on a held minor chord, ~900 ms
    fan = seq([note(midi(m), 0.13, ROBOT, r=0.04) for m in (67, 63, 60)])
    hold = overlay(*[note(midi(m), 0.5, (("triangle", 0.8), ("square", 0.2)), a=0.01, d=0.1, s=0.7, r=0.3)
                     for m in (48, 51, 55)])
    s["match_lose"] = overlay(fan, at(hold, 0.4, 0.9))
    return {k: finish(v) for k, v in s.items()}


def write_wav(path, x):
    pcm = np.round(np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def main(out_dir=None):
    out = Path(out_dir) if out_dir else SOUNDS
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, x in build().items():
        p = out / f"{name}.wav"
        write_wav(p, x)
        paths.append(p)
        print(f"{p}  ({len(x) / SR * 1000:.0f} ms)")
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=None, help="output directory (default assets/sounds)")
    main(ap.parse_args().out)
