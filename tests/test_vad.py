"""Plain-assert tests for the energy VAD and WAV helpers in airdraw/game/speech.py (no mic, no model).
Run: .venv\\Scripts\\python.exe tests\\test_vad.py (or pytest)."""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airdraw.game.speech import FRAME, SR, EnergyVAD, read_wav, resample, write_wav  # noqa: E402


def _signal(parts, seed=0):
    """parts: [(seconds, amplitude)], amplitude 0 = background noise only."""
    rng = np.random.default_rng(seed)
    chunks = []
    for sec, amp in parts:
        n = int(sec * SR)
        x = rng.normal(0, 0.001, n)
        if amp:
            x += amp * np.sin(2 * np.pi * 220 * np.arange(n) / SR)
        chunks.append(x)
    return np.concatenate(chunks).astype(np.float32)


def _run(x, vad=None):
    vad = vad or EnergyVAD()
    out = []
    for i in range(len(x) // FRAME):
        out += vad.feed(x[i * FRAME:(i + 1) * FRAME], (i + 1) * FRAME / SR)
    return out, vad


def test_two_words():
    utts, vad = _run(_signal([(1.0, 0), (0.6, 0.1), (1.0, 0), (0.8, 0.1), (1.0, 0)]))
    assert len(utts) == 2, len(utts)
    a, b = utts
    assert abs(a["t_start"] - 1.0) < 0.1 and abs(a["t_end"] - 1.6) < 0.1, (a["t_start"], a["t_end"])
    assert abs(b["t_start"] - 2.6) < 0.1 and abs(b["t_end"] - 3.4) < 0.1
    # pre-roll (300 ms) + speech + hangover (400 ms)
    assert 1.1 < len(a["audio"]) / SR < 1.5, len(a["audio"]) / SR
    assert not a["cut"] and a["rms"] > 0.05
    assert vad.noise < 0.003 and not vad.in_speech


def test_short_click_dropped():
    utts, _ = _run(_signal([(1.0, 0), (0.09, 0.2), (1.0, 0)]))
    assert utts == []


def test_long_speech_is_cut():
    utts, _ = _run(_signal([(0.5, 0), (6.0, 0.1), (1.0, 0)]))
    assert len(utts) == 2 and utts[0]["cut"] and not utts[1]["cut"]
    assert abs(len(utts[0]["audio"]) / SR - 4.0) < 0.05


def test_adaptive_floor_ignores_steady_hum():
    # steady loud background (fan) at 0.01 rms: after adapting, it is not speech; a louder word is
    x = _signal([(3.0, 0)]) + 0.0
    rng = np.random.default_rng(1)
    hum = (0.014 * np.sin(2 * np.pi * 50 * np.arange(len(x)) / SR)).astype(np.float32)
    vad = EnergyVAD(noise_init=0.01)
    utts, vad = _run(x + hum, vad)
    assert utts == [] and vad.noise > 0.005
    word = _signal([(0.6, 0.15), (1.0, 0)], seed=2)
    hum2 = (0.014 * np.sin(2 * np.pi * 50 * np.arange(len(word)) / SR)).astype(np.float32)
    utts2, _ = _run(word + hum2 + rng.normal(0, 0.0001, len(word)).astype(np.float32), vad)
    assert len(utts2) == 1


def test_wav_roundtrip_and_resample():
    x = _signal([(0.5, 0.3)])
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "a.wav"
        write_wav(p, x)
        y = read_wav(p)
        assert len(y) == len(x) and np.max(np.abs(y - x)) < 1e-3
        write_wav(p, resample(x, SR, 48000), sr=48000)
        z = read_wav(p)
        assert abs(len(z) - len(x)) <= 1
    assert resample(np.zeros(0, np.float32), 48000).shape == (0,)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(tests)} tests passed")
