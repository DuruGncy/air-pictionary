"""Plain-assert test of the loopback block-feeding path of VoiceListener (no audio device, no model).
A synthetic 48 kHz stereo tone burst + silence is fed block by block like the loopback thread does
(downmix -> queue -> resample to 16 kHz -> 30 ms frames -> EnergyVAD): exactly one utterance expected.
Run: .venv\\Scripts\\python.exe tests\\test_loopback.py (or pytest)."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airdraw.game.speech import SR, VoiceListener  # noqa: E402

NATIVE = 48000
BLOCK = 1440  # 30 ms at 48 kHz, like the loopback recorder


def _stereo(parts):
    """parts: [(seconds, amplitude)] -> (n, 2) float32 at 48 kHz; left/right carry the same tone."""
    chunks = []
    for sec, amp in parts:
        n = int(sec * NATIVE)
        x = amp * np.sin(2 * np.pi * 220 * np.arange(n) / NATIVE) if amp else np.zeros(n)
        chunks.append(np.stack([x, 0.5 * x], axis=1))
    return np.concatenate(chunks).astype(np.float32)


def test_downmix_and_feed():
    v = VoiceListener(source="loopback", verbose=False)
    v.listening, v.mic_sr = True, NATIVE
    v._feed_native(np.ones((BLOCK, 2), np.float32))
    t, block, gen = v._audio_q.get_nowait()
    assert block.shape == (BLOCK,) and block.dtype == np.float32 and np.allclose(block, 1.0)
    v.listening = False  # paused: dropped
    v._feed_native(np.ones((BLOCK, 2), np.float32))
    assert v._audio_q.empty()


def test_one_utterance_from_stereo_48k():
    v = VoiceListener(source="loopback", verbose=False)
    v.mic_sr, v.listening = NATIVE, True
    x = _stereo([(1.0, 0), (0.7, 0.2), (1.0, 0)])
    import threading
    th = threading.Thread(target=v._segment_loop, daemon=True)
    th.start()
    for i in range(len(x) // BLOCK):
        v._feed_native(x[i * BLOCK:(i + 1) * BLOCK], t=(i + 1) * BLOCK / NATIVE)
    t0 = time.time()
    while v._utt_q.empty() and time.time() - t0 < 5:
        time.sleep(0.02)
    time.sleep(0.2)
    v._stop.set()
    th.join(timeout=3)
    assert not th.is_alive()
    utts = []
    while not v._utt_q.empty():
        utts.append(v._utt_q.get_nowait())
    assert len(utts) == 1, len(utts)
    u = utts[0]
    assert abs(u["t_start"] - 1.0) < 0.15 and abs(u["t_end"] - 1.7) < 0.15, (u["t_start"], u["t_end"])
    assert u["audio"].dtype == np.float32 and 0.6 * SR < len(u["audio"]) < 1.8 * SR, len(u["audio"])
    # mono mix of (x, 0.5x) has amplitude 0.15 -> rms ~0.106
    assert 0.08 < u["rms"] < 0.13, u["rms"]


def test_bad_source():
    try:
        VoiceListener(source="radio")
    except ValueError:
        return
    raise AssertionError("expected ValueError")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
