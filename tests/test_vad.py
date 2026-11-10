"""Plain-assert tests for the energy VAD and WAV helpers in airdraw/game/speech.py (no mic, no model).
Run: .venv\\Scripts\\python.exe tests\\test_vad.py (or pytest)."""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airdraw.game.speech import (FRAME, SR, EnergyVAD, VoiceListener, read_wav, resample,  # noqa: E402
                                 write_wav)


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


# --------------------------------------------------------------------------- duck (sound-effect mute)
class _Clock:
    """Injected clock: no sleeping, time only moves when the test says so."""

    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


def _listener(clock=None):
    """A VoiceListener that never opens audio hardware: frames go in through _process_block."""
    v = VoiceListener(verbose=False, clock=clock or _Clock())
    v.listening = True
    return v


def _listen(v, x, t0=0.0, upto=None):
    """Feed `x` (16 kHz) to the listener's VAD path in 30 ms blocks, block i ending at t0 + (i+1)*30 ms.
    Returns the utterances it queued."""
    buf = np.zeros(0, np.float32)
    n = len(x) // FRAME if upto is None else int(round(upto * SR / FRAME))
    for i in range(n):
        buf = v._process_block(buf, t0 + (i + 1) * FRAME / SR, x[i * FRAME:(i + 1) * FRAME], v.gen)
    out = []
    while not v._utt_q.empty():
        out.append(v._utt_q.get_nowait())
    return out


BURST = [(1.0, 0), (0.6, 0.1), (1.0, 0)]  # loud 1.0-1.6 s, like a 600 ms beep


def test_duck_control_burst_is_an_utterance():
    v = _listener()
    utts = _listen(v, _signal(BURST))
    assert len(utts) == 1 and utts[0]["ducked_ms"] == 0.0
    assert v.duck_count == 0 and v.ducked_frames == 0


def test_duck_burst_inside_window_is_muted():
    v = _listener()
    s, e = v.duck(600, now=0.95)  # window 0.95 .. 0.95 + 0.6 + 0.12 tail
    assert s == 0.95 and abs(e - 1.67) < 1e-9
    x = _signal(BURST)
    _listen(v, x, upto=0.93)
    noise_before = v.vad.noise
    # feed the rest frame by frame from where we stopped: continue with the same timeline
    buf = np.zeros(0, np.float32)
    i0 = int(round(0.93 * SR / FRAME))
    utts = []
    for i in range(i0, len(x) // FRAME):
        t = (i + 1) * FRAME / SR
        buf = v._process_block(buf, t, x[i * FRAME:(i + 1) * FRAME], v.gen)
        if t <= e:
            assert v.vad.noise == noise_before, (t, v.vad.noise, noise_before)  # floor frozen
            assert not v.vad.in_speech
    while not v._utt_q.empty():
        utts.append(v._utt_q.get_nowait())
    assert utts == []
    assert v.duck_count == 1
    n_win = sum(1 for i in range(len(x) // FRAME) if 0.95 <= (i + 1) * FRAME / SR <= e)
    assert v.ducked_frames == n_win and abs(v.ducked_ms - n_win * 30.0) < 1e-6


def test_speech_after_window_and_tail_is_detected():
    v = _listener()
    s, e = v.duck(300, now=0.5)
    assert abs(e - 0.92) < 1e-9  # 300 ms + 120 ms default tail
    utts = _listen(v, _signal(BURST))
    assert len(utts) == 1 and abs(utts[0]["t_start"] - 1.0) < 0.1
    assert utts[0]["ducked_ms"] == 0.0


def test_burst_inside_tail_is_still_muted():
    v = _listener()
    v.duck(400, now=0.6)  # sound ends at 1.0, tail covers until 1.12: an echo there is not speech
    x = _signal([(1.0, 0), (0.1, 0.1), (1.0, 0)])  # 100 ms echo at 1.0-1.1
    x_click = _signal([(1.0, 0), (0.3, 0.1), (1.0, 0)])  # control: same onset, 300 ms, no duck -> 1 utt
    assert _listen(v, x) == []
    assert len(_listen(_listener(), x_click)) == 1


def test_overlapping_ducks_extend_never_shorten():
    v = _listener()
    v.duck(500, now=1.0)                      # 1.0 .. 1.62
    s, e = v.duck(100, now=1.1)               # inside: must not shorten
    assert (s, round(e, 9)) == (1.0, 1.62) and len(v._duck_windows) == 1
    s, e = v.duck(1000, now=1.5)              # overlaps and extends
    assert (s, round(e, 9)) == (1.0, 2.62) and len(v._duck_windows) == 1
    v.duck(100, now=3.0)                      # disjoint: a second window
    assert len(v._duck_windows) == 2
    assert v.is_ducked(2.0) and not v.is_ducked(2.8) and v.is_ducked(3.1)
    assert v.duck_count == 4


def test_duck_duration_is_capped_and_expires():
    v = _listener()
    s, e = v.duck(1e9, now=10.0)
    assert e - s <= (v.max_duck_ms + v.duck_tail_ms) / 1000.0 + 1e-9
    assert not v.is_ducked(e + 0.01)
    s, e = v.duck(-50, now=20.0)  # negative = tail only
    assert abs(e - s - v.duck_tail_ms / 1000.0) < 1e-9
    v.duck(100, now=100.0)  # old windows (> 2 s in the past) are pruned
    assert len(v._duck_windows) == 1


def test_utterance_in_progress_is_frozen_not_lost():
    # a 1 s word (1.0 - 2.0 s); our beep is ducked 1.3 .. 1.72 in the middle of it
    v = _listener()
    v.duck(300, now=1.3)
    x = _signal([(1.0, 0), (1.0, 0.1), (1.0, 0)])
    utts = _listen(v, x)
    assert len(utts) == 1, len(utts)  # one utterance, not split by the beep
    u = utts[0]
    assert abs(u["t_start"] - 1.0) < 0.1 and abs(u["t_end"] - 2.0) < 0.1, (u["t_start"], u["t_end"])
    # all audio kept: pre-roll 0.3 + word 1.0 + hangover 0.4
    assert 1.6 < len(u["audio"]) / SR < 1.8, len(u["audio"]) / SR
    assert 390 <= u["ducked_ms"] <= 450, u["ducked_ms"]
    # voiced count excludes the muted frames
    assert u["speech_ms"] < 1000 - 350, u["speech_ms"]


def test_short_word_cut_by_beep_is_not_dropped():
    # 150 ms of speech (< min_speech_ms 250) right before a 500 ms beep: without the duck the speech+beep
    # would be one utterance anyway; with the duck the muted frames count towards min_speech_ms, so the
    # partner's word still reaches Whisper.
    v = _listener()
    v.duck(500, now=1.15)
    x = _signal([(1.0, 0), (0.15, 0.1), (0.5, 0.1), (1.0, 0)], seed=3)
    utts = _listen(v, x)
    assert len(utts) == 1 and utts[0]["ducked_ms"] > 0
    assert abs(utts[0]["t_end"] - 1.15) < 0.07


def test_in_speech_and_level_hidden_while_ducked():
    clock = _Clock(0.0)
    v = _listener(clock)
    x = _signal([(1.0, 0), (1.0, 0.1)])
    _listen(v, x, upto=1.3)  # in the middle of the word
    assert v.in_speech and v.level > 0.05
    v.duck(200, now=1.3)
    clock.t = 1.35
    assert not v.in_speech and v.level == 0.0
    assert v.vad.in_speech  # internally the utterance is only frozen
    clock.t = 1.7
    assert v.in_speech and v.level > 0.05


def test_duck_window_survives_resume_and_set_source_but_expires():
    v = _listener()
    v.listening = False
    v.duck(400, now=0.9)  # beep played just before the round starts
    gen = v.gen
    v.resume()
    assert v.gen == gen + 1 and v.listening and v.is_ducked(1.0)
    # set_source without hardware: capture open / workers stubbed
    v._open_capture = lambda: True
    v._start_workers = lambda: None
    assert v.set_source("loopback") and v.gen == gen + 2
    assert v.is_ducked(1.0) and not v.is_ducked(1.5)
    v.vad.reset(keep_noise=False)  # what the VAD thread does after set_source
    utts = _listen(v, _signal(BURST))  # beep at 1.0-1.6: only its part after 1.42 is audible
    # the burst's audible part (1.42-1.6, 180 ms) is below min_speech_ms; a real word later is heard
    later = _listen(v, _signal([(0.5, 0), (0.6, 0.1), (1.0, 0)]), t0=3.0)
    assert utts == []
    assert len(later) == 1 and later[0]["ducked_ms"] == 0.0


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(tests)} tests passed")
