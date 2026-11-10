"""Tiny non-blocking sound player (stdlib winsound, no dependencies).

winsound plays ONE sound at a time: starting a new one cuts the previous one. To stop a minor sound
(tick, wrong) from cutting an important one (correct, ai_wins, match_*) that is still playing, each
sound has a priority: a sound is skipped when a strictly higher-priority one started less than its
duration ago. Equal or higher priority always replaces.

`play()` never blocks and never raises: unavailable backend / missing file / playback error -> silent no-op.
It returns the sound's duration in ms so the caller can mute the voice-activity detector meanwhile.
"""
import time
import wave
from pathlib import Path

from airdraw.paths import SOUNDS

try:
    import winsound
except ImportError:  # non-Windows
    winsound = None

PRIORITY = {
    "tick": 1, "wrong": 1,
    "go": 2, "round_start": 2,
    "correct": 3, "ai_wins": 3,
    "match_win": 4, "match_lose": 4,
}


def _wav_ms(path):
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / w.getframerate() * 1000.0


class SoundPlayer:
    def __init__(self, enabled=True, sound_dir=SOUNDS):
        self.enabled = bool(enabled)
        self.sound_dir = Path(sound_dir)
        self._paths = {}
        self._dur = {}
        self._warned = False
        self._cur_prio = 0
        self._cur_end = -1.0  # ms on the player's clock
        if not self.enabled:
            return
        if winsound is None:
            self._warn("winsound unavailable (non-Windows): sounds off")
            self.enabled = False
            return
        for p in sorted(self.sound_dir.glob("*.wav")):
            try:
                self._dur[p.stem] = _wav_ms(p)
                self._paths[p.stem] = p
            except Exception as e:  # unreadable header
                self._warn(f"cannot read {p.name}: {e}")
        if not self._paths:
            self._warn(f"no sounds found in {self.sound_dir}")

    @property
    def names(self):
        return sorted(self._paths)

    def _warn(self, msg):
        if not self._warned:
            self._warned = True
            print(f"[sound] {msg}")

    def play(self, name, now_ms=None):
        """Start `name` asynchronously. Returns its duration in ms (0.0 if nothing was started)."""
        if not self.enabled or name not in self._paths:
            return 0.0
        now = time.monotonic() * 1000.0 if now_ms is None else float(now_ms)
        prio = PRIORITY.get(name, 1)
        if now < self._cur_end and prio < self._cur_prio:
            return 0.0  # a more important sound is still playing
        try:
            winsound.PlaySound(str(self._paths[name]),
                               winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
        except Exception as e:
            self._warn(f"playback failed: {e}")
            return 0.0
        dur = self._dur[name]
        self._cur_prio = prio
        self._cur_end = now + dur
        return dur

    def close(self):
        """Stop anything still playing."""
        if winsound is None:
            return
        try:
            winsound.PlaySound(None, winsound.SND_PURGE)
        except Exception:
            pass
