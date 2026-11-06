"""Round logic for the human-vs-AI race (Day 3). Pure Python: no cv2, no torch, easy to unit test.

A round: a random target word is shown, the player air-draws it, and both the friend (key `y`
for now, voice on Day 5) and the AI race to guess it within `duration_ms`.

AI win rule ("only guess when reasonably sure"): the target must be the top-1 guess with
p >= `threshold` for `lock_frames` CONSECUTIVE classifications. Any classification that does not
qualify resets the streak. One lucky frame is not enough; this is the simple, pre-calibration
version of the Day 5/6 confidence work.

All times are in ms on the caller's clock (the app passes frame time).

Two-screen mode: the drawer's screen uses `info()` (knows the word); the guesser's window must use
`public_round_info()`, which never carries the target or the AI's live guesses while PLAYING.
`ai_history` (the AI's top-1 over time, compressed to label changes) is revealed only in RESULT.
"""
from __future__ import annotations

import random

IDLE, PLAYING, RESULT = "idle", "playing", "result"
OUTCOMES = ("ai", "friend", "time_up", "skipped")


def _pick_index(rng, n: int) -> int:
    """Index in [0, n) from a random.Random or a numpy Generator."""
    if hasattr(rng, "integers"):  # numpy Generator
        return int(rng.integers(n))
    return rng.randrange(n)


def format_ai_history(history) -> str:
    """Compact one-line form of `ai_history` for CSV: "house@1.2s>cat@3.4s" ("" if empty/None)."""
    return ">".join(f"{e['label']}@{e['t_ms'] / 1000:.1f}s" for e in (history or []))


class Game:
    def __init__(self, class_names, duration_ms: float = 20000, threshold: float = 0.5,
                 lock_frames: int = 3, result_show_ms: float = 3000):
        if not class_names:
            raise ValueError("need at least one class name")
        self.class_names = list(class_names)
        self.duration_ms = float(duration_ms)
        self.threshold = float(threshold)
        self.lock_frames = max(1, int(lock_frames))
        self.result_show_ms = float(result_show_ms)

        self.state = IDLE
        self.target: str | None = None
        self.prev_target: str | None = None
        self.result: str | None = None
        self.score_ai = 0
        self.score_friend = 0
        self.rounds: list[dict] = []    # every finished round, in order
        self._finished: list[dict] = []  # finished since the last pop_finished()
        self._reset_round(0.0)

    def _reset_round(self, now_ms: float):
        self.t_start = now_ms
        self.t_end: float | None = None
        self.streak = 0
        self.ai_locked = False
        self.t_first_correct_ms: float | None = None  # relative to round start
        self.n_points_first_correct: int | None = None
        self.t_lock_ms: float | None = None
        self.n_points = 0  # from the latest update()
        self.last_guesses: list = []
        self.history: list = []  # (t_ms since round start, top-k)
        # AI top-1 over time, one entry per label CHANGE: {"t_ms", "label", "p", "p_max"}.
        # t_ms/p = when the label became top-1 and its prob then; p_max = highest top-1 prob while
        # that label stayed top-1. Empty classifications (nothing drawn) are not recorded, so a
        # label that comes back after a clear is not a new entry.
        self.ai_history: list[dict] = []

    # ------------------------------------------------------------------ control
    def start(self, now_ms: float, rng=None):
        """Start a new round with a random target (never the previous target if there is a choice).

        Starting while a round is still PLAYING ends that round as "skipped" first.
        """
        if self.state == PLAYING:
            self._finish(now_ms, "skipped")
        rng = rng or random
        choices = [c for c in self.class_names if c != self.prev_target] or self.class_names
        self.target = choices[_pick_index(rng, len(choices))]
        self.prev_target = self.target
        self.result = None
        self.state = PLAYING
        self._reset_round(now_ms)
        return self.target

    def update(self, now_ms: float, guesses, n_points: int):
        """Feed one NEW classification (top-k [(name, prob)], best first) while PLAYING."""
        if self.state != PLAYING:
            return
        t = now_ms - self.t_start
        self.n_points = int(n_points)
        self.last_guesses = [(n, float(p)) for n, p in (guesses or [])]
        self.history.append((round(t, 1), self.last_guesses))
        top1 = self.last_guesses[0] if self.last_guesses else None
        if top1 is not None:
            last = self.ai_history[-1] if self.ai_history else None
            if last is None or last["label"] != top1[0]:
                p = round(top1[1], 3)
                self.ai_history.append({"t_ms": round(t, 1), "label": top1[0], "p": p, "p_max": p})
            elif top1[1] > last["p_max"]:
                last["p_max"] = round(top1[1], 3)
        is_top1 = top1 is not None and top1[0] == self.target
        if is_top1 and self.t_first_correct_ms is None:
            self.t_first_correct_ms = t
            self.n_points_first_correct = self.n_points
        if is_top1 and top1[1] >= self.threshold:
            self.streak += 1
        else:
            self.streak = 0
        if self.streak >= self.lock_frames:
            self.ai_locked = True
            self.t_lock_ms = t
            self.score_ai += 1
            self._finish(now_ms, "ai")

    def tick(self, now_ms: float):
        """Call every frame: ends the round on timeout; RESULT returns to IDLE after result_show_ms."""
        if self.state == PLAYING and now_ms - self.t_start >= self.duration_ms:
            self._finish(self.t_start + self.duration_ms, "time_up")
        if self.state == RESULT and now_ms - self.t_end >= self.result_show_ms:
            self.state = IDLE

    def friend_guessed(self, now_ms: float) -> bool:
        if self.state != PLAYING:
            return False
        self.score_friend += 1
        self._finish(now_ms, "friend")
        return True

    def skip(self, now_ms: float) -> bool:
        """End the round without scoring."""
        if self.state != PLAYING:
            return False
        self._finish(now_ms, "skipped")
        return True

    # ------------------------------------------------------------------ results
    def _finish(self, now_ms: float, outcome: str):
        assert outcome in OUTCOMES, outcome
        self.state, self.result, self.t_end = RESULT, outcome, now_ms
        top1 = self.last_guesses[0] if self.last_guesses else (None, None)
        rec = dict(
            target=self.target, outcome=outcome, duration_ms=round(now_ms - self.t_start, 1),
            t_first_correct_ms=None if self.t_first_correct_ms is None else round(self.t_first_correct_ms, 1),
            t_lock_ms=None if self.t_lock_ms is None else round(self.t_lock_ms, 1),
            n_points_first_correct=self.n_points_first_correct,
            frac_points_first_correct=self.frac_points_first_correct(),
            n_points=self.n_points, top3_final=list(self.last_guesses[:3]),
            top1_final=top1[0], p_top1_final=top1[1],
            n_classifications=len(self.history), guess_history=list(self.history),
            threshold=self.threshold, lock_frames=self.lock_frames,
            ai_history=[dict(e) for e in self.ai_history],
        )
        self.rounds.append(rec)
        self._finished.append(rec)

    def frac_points_first_correct(self) -> float | None:
        """Points drawn when the target first became top-1, over the points at the end of the round.

        None if the target was never top-1 or nothing was drawn. Capped at 1.0: if the drawing was
        partly undone/cleared after the first correct guess, the final count can be smaller.
        """
        if self.n_points_first_correct is None or self.n_points <= 0:
            return None
        return min(1.0, self.n_points_first_correct / self.n_points)

    def pop_finished(self) -> list[dict]:
        """Rounds finished since the last call (the app saves their drawings)."""
        out, self._finished = self._finished, []
        return out

    def info(self, now_ms: float) -> dict:
        if self.state == PLAYING:
            left = max(0.0, self.duration_ms - (now_ms - self.t_start))
        elif self.state == RESULT:
            left = max(0.0, self.duration_ms - (self.t_end - self.t_start))
        else:
            left = self.duration_ms
        return {
            "state": self.state,
            "target": self.target if self.state != IDLE else None,
            "time_left": left / 1000.0,
            "duration": self.duration_ms / 1000.0,
            "result": self.result if self.state == RESULT else None,
            "score_ai": self.score_ai,
            "score_friend": self.score_friend,
            "ai_locked": self.ai_locked and self.state == RESULT,
        }

    def public_round_info(self, now_ms: float) -> dict:
        """Round info that is safe for the GUESSER's screen (two-screen mode).

        Always present (all states):
          state         "idle" | "playing" | "result"
          time_left     seconds left (frozen at the end time in RESULT, full duration in IDLE)
          duration      round length in seconds
          timer_frac    time_left / duration in [0, 1] (1.0 in IDLE)
          result        outcome in RESULT ("ai" | "friend" | "time_up" | "skipped"), else None
          score_ai, score_friend   ints
          ai_locked     True only in RESULT when the AI won
        Only in RESULT (the keys are ABSENT otherwise, not None):
          target        the word
          ai_label      the AI's locked label if result == "ai", else None
          ai_history    copy of `ai_history` (list of {"t_ms", "label", "p", "p_max"})

        While PLAYING there is no target key, no value equal to the target, and nothing from the
        AI's live guesses (no labels, no probabilities). IDLE reveals nothing either.
        """
        base = self.info(now_ms)
        dur = base["duration"]
        out = {
            "state": base["state"],
            "time_left": base["time_left"],
            "duration": dur,
            "timer_frac": min(1.0, max(0.0, base["time_left"] / dur)) if dur > 0 else 0.0,
            "result": base["result"],
            "score_ai": base["score_ai"],
            "score_friend": base["score_friend"],
            "ai_locked": base["ai_locked"],
        }
        if self.state == RESULT:
            out["target"] = self.target
            out["ai_label"] = self.target if self.result == "ai" else None
            out["ai_history"] = [dict(e) for e in self.ai_history]
        return out
