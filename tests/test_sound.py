"""Tests for airdraw/ui/sound.py and scripts/tools/make_sounds.py (no real audio)."""
import importlib.util
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from airdraw.paths import SOUNDS  # noqa: E402
from airdraw.ui import sound as sound_mod  # noqa: E402
from airdraw.ui.sound import SoundPlayer  # noqa: E402

RANGES_MS = {
    "round_start": (200, 300), "tick": (60, 100), "go": (120, 180), "wrong": (150, 220),
    "correct": (300, 400), "ai_wins": (350, 450), "match_win": (800, 1000), "match_lose": (800, 1000),
}


class FakeWinsound:
    SND_FILENAME, SND_ASYNC, SND_NODEFAULT, SND_PURGE = 1, 2, 4, 8

    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def PlaySound(self, *a):
        if self.fail:
            raise RuntimeError("boom")
        self.calls.append(a)


@pytest.fixture
def fake(monkeypatch):
    f = FakeWinsound()
    monkeypatch.setattr(sound_mod, "winsound", f)
    return f


def _read(name):
    with wave.open(str(SOUNDS / f"{name}.wav"), "rb") as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 44100)
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(float) / 32768
    return x


@pytest.mark.parametrize("name", sorted(RANGES_MS))
def test_wav_properties(name):
    assert (SOUNDS / f"{name}.wav").exists()
    x = _read(name)
    lo, hi = RANGES_MS[name]
    assert lo <= len(x) / 44.1 <= hi
    assert np.max(np.abs(x)) < 1.0
    assert abs(x[0]) < 0.01 and abs(x[-1]) < 0.01


def test_names_and_duration(fake):
    p = SoundPlayer()
    assert set(RANGES_MS) <= set(p.names)
    d = p.play("tick", now_ms=0)
    lo, hi = RANGES_MS["tick"]
    assert lo <= d <= hi
    assert len(fake.calls) == 1


def test_disabled_and_unknown(fake):
    assert SoundPlayer(enabled=False).play("tick") == 0.0
    assert fake.calls == []
    p = SoundPlayer()
    assert p.play("nope") == 0.0
    assert fake.calls == []


def test_backend_exception_swallowed(monkeypatch):
    monkeypatch.setattr(sound_mod, "winsound", FakeWinsound(fail=True))
    p = SoundPlayer()
    assert p.play("tick", now_ms=0) == 0.0
    p.close()


def test_no_backend(monkeypatch):
    monkeypatch.setattr(sound_mod, "winsound", None)
    p = SoundPlayer()
    assert p.play("tick") == 0.0
    p.close()


def test_priority(fake):
    p = SoundPlayer()
    d = p.play("correct", now_ms=0)
    assert p.play("wrong", now_ms=d - 10) == 0.0      # outranked while playing
    assert len(fake.calls) == 1
    assert p.play("wrong", now_ms=d + 1) > 0           # after it ended
    assert len(fake.calls) == 2
    p.play("tick", now_ms=1000)
    assert p.play("correct", now_ms=1010) > 0          # higher replaces lower
    assert p.play("correct", now_ms=1020) > 0          # equal replaces


def test_make_sounds_deterministic(tmp_path):
    spec = importlib.util.spec_from_file_location("make_sounds", ROOT / "scripts" / "tools" / "make_sounds.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    a, b = tmp_path / "a", tmp_path / "b"
    m.main(a)
    m.main(b)
    files = sorted(f.name for f in a.glob("*.wav"))
    assert set(RANGES_MS) <= {f[:-4] for f in files}
    for f in files:
        assert (a / f).read_bytes() == (b / f).read_bytes()
    assert (a / "tick.wav").read_bytes() == (SOUNDS / "tick.wav").read_bytes()
