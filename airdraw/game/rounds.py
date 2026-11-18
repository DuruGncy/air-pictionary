"""Round logic for the human-vs-AI race (Day 3). Pure Python: no cv2, no torch, easy to unit test.

Game rule (default, UNTIMED): one human draws a random target word in the air; the other human
(key `y` or voice) and the AI race to guess it. The FIRST correct guess wins the point: an AI lock
scores for the AI, a correct human guess scores for the Humans team (`score_friend`, alias
`score_humans` in the info dicts). There is no timer: a stuck round ends only with `skip()` (nobody
scores). Then the other human draws (see `airdraw/game/turns.py` / `airdraw/game/call.py`).

Timed mode (Day 3-5 reproducibility): pass a positive `duration_ms` (e.g. 20000) and the round also
ends as "time_up" (nobody scores) when the time runs out. With a positive duration the behaviour is
the same as before the untimed rule; only the extra keys `timed`, `elapsed`, `score_humans` (info)
and `timed` (round record) were added.

AI "says a word" like a real player: a label is SAID once it is the top-1 guess with
p >= `threshold` (inclusive, default 0.95) for `lock_frames` CONSECUTIVE classifications, for ANY
label. The streak follows the current top-1 label: same label at p >= threshold -> +1; a different
top-1 label at p >= threshold -> restarts at 1 for that label; p < threshold or an empty
classification -> 0. Each label is said at most once per round (a wrong word is not repeated while
the AI keeps believing it). A said word is recorded in `ai_said` as
{"label", "t_ms" (since round start), "p", "correct"}. Saying the TARGET is the AI lock: the round
ends with outcome "ai" and the AI scores. A wrong said word scores nothing and the round goes on.
With threshold 0.5 and only target labels this is exactly the Day 3-6 lock rule.

Reaction delay (play.py `--ai-delay`, OFF by default; the difficulty levels in `airdraw/game/difficulty.py`
now switch MODELS and all use delay 0): with `say_delay_ms` > 0 the AI DECIDES
exactly as above but says the word only `say_delay_ms` later ("thinking"). Deciding creates ONE pending say
(label, p at decision, decided time, due = decided + delay); while one is pending no other is armed. It is
CANCELLED when a newer classification has a different top-1 label (at any probability) or is empty (drawing
cleared); NOT when the same label merely dips below the threshold. After a cancel the normal streak logic
can arm a new one. It FIRES when the clock reaches `due`: in `tick(now)` and at the start of
`update(now, ...)` / `friend_guessed(now)`, always stamped at the DUE time (`t_ms` = due, plus
`t_decided_ms` in the said entry; that key only exists with a delay > 0, so delay-0 entries are unchanged).
Saying the target then ends the round as "ai" at the due time (`t_lock_ms` = due). Earlier event wins: a
human guess at `now` loses to a pending say that was due at or before `now`; otherwise the human wins and
the pending say is dropped. Any round end (friend, skip, time_up, a new start) drops it. With
`say_delay_ms` == 0 (the default, every level) behaviour is exactly the rule above.

All times are in ms on the caller's clock (the app passes frame time).

Two-screen mode: the drawer's screen uses `info()` (knows the word); the guesser's window must use
`public_round_info()`, which never carries the target or the AI's live guesses while PLAYING.
`ai_history` (the AI's top-1 over time, compressed to label changes) is revealed only in RESULT.
Public on purpose: `ai_said` (the words the AI said out loud) and `ai_conf` (a bare top-1 prob).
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


def format_ai_said(said) -> str:
    """Compact one-line form of `ai_said` for CSV: "house@1.2s>cat@3.4s" ("" if empty/None)."""
    return format_ai_history(said)


class Game:
    def __init__(self, class_names, duration_ms: float = 0, threshold: float = 0.95,
                 lock_frames: int = 3, result_show_ms: float = 3000, say_delay_ms: float = 0,
                 difficulty: str | None = None, model: str | None = None):
        """`duration_ms` <= 0 (default): untimed rounds; > 0: rounds end as "time_up" after it.
        `say_delay_ms`: the AI's reaction delay between deciding and saying a word (0 = says at once).
        `difficulty` / `model`: the level name and the label (checkpoint stem) of the model that classifies,
        labels for the round records only (the Game never sees the classifier)."""
        if not class_names:
            raise ValueError("need at least one class name")
        self.class_names = list(class_names)
        self.duration_ms = float(duration_ms)
        self.threshold = float(threshold)
        self.lock_frames = max(1, int(lock_frames))
        self.result_show_ms = float(result_show_ms)
        self.say_delay_ms = max(0.0, float(say_delay_ms))
        self.difficulty = difficulty
        self.model = model

        self.state = IDLE
        self.target: str | None = None
        self.prev_target: str | None = None
        self.card_no: int | None = None
        self.result: str | None = None
        self.score_ai = 0
        self.score_friend = 0
        self.rounds: list[dict] = []    # every finished round, in order
        self._finished: list[dict] = []  # finished since the last pop_finished()
        self._reset_round(0.0)

    @property
    def timed(self) -> bool:
        """True when rounds have a time limit (`duration_ms` > 0)."""
        return self.duration_ms > 0

    def _reset_round(self, now_ms: float):
        self.t_start = now_ms
        self.t_end: float | None = None
        self.streak = 0
        self.streak_label: str | None = None  # top-1 label the current streak counts
        # Words the AI said this round, in order: {"label", "t_ms", "p", "correct"}; each label once.
        self.ai_said: list[dict] = []
        self.ai_conf: float | None = None  # top-1 prob of the latest classification (None if empty)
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
        # Delay > 0: the say the AI decided on but has not said yet (never public; only `ai_thinking` is).
        # {"label", "p", "t_decided_ms" (round clock), "due_ms" (caller's clock)} or None.
        self.pending: dict | None = None
        self.n_say_cancelled = 0  # pending says cancelled this round (label change / empty classification)

    # ------------------------------------------------------------------ control
    def start(self, now_ms: float, rng=None, target: str | None = None, card_no: int | None = None):
        """Start a new round with a random target (never the previous target if there is a choice).

        `target` (optional) forces the word (e.g. dealt from a `Deck`); `card_no` is the matching card
        number shown to the guesser instead of the word (None when no deck is used).

        Starting while a round is still PLAYING ends that round as "skipped" first.
        """
        if self.state == PLAYING:
            self._finish(now_ms, "skipped")
        if target is not None:
            self.target = target
        else:
            rng = rng or random
            choices = [c for c in self.class_names if c != self.prev_target] or self.class_names
            self.target = choices[_pick_index(rng, len(choices))]
        self.card_no = card_no
        self.prev_target = self.target
        self.result = None
        self.state = PLAYING
        self._reset_round(now_ms)
        return self.target

    def set_level(self, threshold: float, lock_frames: int, say_delay_ms: float,
                  difficulty: str | None = None, model: str | None = None) -> bool:
        """Change the AI's say rule and level / model labels between rounds. Refused (returns False, nothing
        changes) while PLAYING, so every round is classified and recorded under one model."""
        if self.state == PLAYING:
            return False
        self.threshold = float(threshold)
        self.lock_frames = max(1, int(lock_frames))
        self.say_delay_ms = max(0.0, float(say_delay_ms))
        self.difficulty = difficulty
        self.model = model
        return True

    def update(self, now_ms: float, guesses, n_points: int):
        """Feed one NEW classification (top-k [(name, prob)], best first) while PLAYING."""
        if self.state != PLAYING:
            return
        if self._fire_pending(now_ms):  # a say that came due before this classification ended the round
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
        self.ai_conf = None if top1 is None else top1[1]
        if top1 is not None and top1[1] >= self.threshold:
            if top1[0] == self.streak_label:
                self.streak += 1
            else:
                self.streak_label, self.streak = top1[0], 1
        else:
            self.streak_label, self.streak = None, 0
        if self.pending is not None and (top1 is None or top1[0] != self.pending["label"]):
            self.pending = None  # the AI changed its mind (or the drawing was cleared) before saying it
            self.n_say_cancelled += 1
        if self.streak >= self.lock_frames and not any(e["label"] == self.streak_label
                                                       for e in self.ai_said):
            if self.say_delay_ms <= 0:
                self._say(self.streak_label, t, top1[1], None, now_ms)
            elif self.pending is None:
                self.pending = {"label": self.streak_label, "p": top1[1], "t_decided_ms": t,
                                "due_ms": now_ms + self.say_delay_ms}

    def _say(self, label: str, t: float, p: float, t_decided: float | None, now_ms: float):
        """The AI says `label` at round time t (caller's clock now_ms); the target ends the round."""
        correct = label == self.target
        e = {"label": label, "t_ms": round(t, 1), "p": round(p, 3), "correct": correct}
        if t_decided is not None:  # delayed say only: delay-0 entries keep exactly the old keys
            e["t_decided_ms"] = round(t_decided, 1)
        self.ai_said.append(e)
        if correct:
            self.ai_locked = True
            self.t_lock_ms = t
            self.score_ai += 1
            self._finish(now_ms, "ai")

    def _fire_pending(self, now_ms: float) -> bool:
        """Say the pending word if it is due at or before now_ms (stamped at its DUE time). In timed mode a
        say due at or after the time limit never fires (time_up comes first). True if the round ended."""
        pd = self.pending
        if pd is None or self.state != PLAYING or now_ms < pd["due_ms"]:
            return False
        if self.timed and pd["due_ms"] >= self.t_start + self.duration_ms:
            return False
        self.pending = None
        self._say(pd["label"], pd["due_ms"] - self.t_start, pd["p"], pd["t_decided_ms"], pd["due_ms"])
        return self.state != PLAYING

    @property
    def ai_thinking(self) -> bool:
        """True while PLAYING with a decided-but-unsaid word (the only public trace of a pending say)."""
        return self.state == PLAYING and self.pending is not None

    def tick(self, now_ms: float):
        """Call every frame: ends the round on timeout (timed mode only); RESULT returns to IDLE after
        result_show_ms. An untimed round never ends here. A pending say fires here once it is due."""
        if self.state == PLAYING:
            self._fire_pending(now_ms)
        if self.timed and self.state == PLAYING and now_ms - self.t_start >= self.duration_ms:
            self._finish(self.t_start + self.duration_ms, "time_up")
        if self.state == RESULT and now_ms - self.t_end >= self.result_show_ms:
            self.state = IDLE

    def friend_guessed(self, now_ms: float) -> bool:
        """The human guessed the word at now_ms. A pending say due at or before now_ms is said first (the
        earlier event wins; if it is the target the AI has won and this returns False)."""
        if self.state != PLAYING:
            return False
        if self._fire_pending(now_ms):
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
        self.pending = None  # any round end drops a say that was not due yet
        top1 = self.last_guesses[0] if self.last_guesses else (None, None)
        rec = dict(
            target=self.target, card_no=self.card_no, outcome=outcome,
            duration_ms=round(now_ms - self.t_start, 1),
            t_first_correct_ms=None if self.t_first_correct_ms is None else round(self.t_first_correct_ms, 1),
            t_lock_ms=None if self.t_lock_ms is None else round(self.t_lock_ms, 1),
            n_points_first_correct=self.n_points_first_correct,
            frac_points_first_correct=self.frac_points_first_correct(),
            n_points=self.n_points, top3_final=list(self.last_guesses[:3]),
            top1_final=top1[0], p_top1_final=top1[1],
            n_classifications=len(self.history), guess_history=list(self.history),
            threshold=self.threshold, lock_frames=self.lock_frames, timed=self.timed,
            ai_history=[dict(e) for e in self.ai_history],
            ai_said=[dict(e) for e in self.ai_said],
            say_delay_ms=self.say_delay_ms, difficulty=self.difficulty, model=self.model,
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

    def elapsed_ms(self, now_ms: float) -> float:
        """Time since the round start (ms): live while PLAYING, frozen at t_end in RESULT, 0 in IDLE."""
        if self.state == PLAYING:
            return max(0.0, now_ms - self.t_start)
        if self.state == RESULT:
            return max(0.0, self.t_end - self.t_start)
        return 0.0

    def info(self, now_ms: float) -> dict:
        """Drawer-side round info (knows the target). Untimed: time_left and duration are None."""
        if not self.timed:
            left = None
        elif self.state == PLAYING:
            left = max(0.0, self.duration_ms - (now_ms - self.t_start))
        elif self.state == RESULT:
            left = max(0.0, self.duration_ms - (self.t_end - self.t_start))
        else:
            left = self.duration_ms
        return {
            "state": self.state,
            "target": self.target if self.state != IDLE else None,
            "time_left": None if left is None else left / 1000.0,
            "duration": self.duration_ms / 1000.0 if self.timed else None,
            "timed": self.timed,
            "elapsed": self.elapsed_ms(now_ms) / 1000.0,
            "result": self.result if self.state == RESULT else None,
            "score_ai": self.score_ai,
            "score_friend": self.score_friend,
            "score_humans": self.score_friend,
            "ai_locked": self.ai_locked and self.state == RESULT,
            "ai_said": self._said_public(),
            "ai_conf": self.ai_conf if self.state == PLAYING else None,
            "ai_thinking": self.ai_thinking,
        }

    def _said_public(self) -> list[dict]:
        """Copies of `ai_said` without p: [{"label", "t_ms", "correct"}] ([] in IDLE)."""
        if self.state == IDLE:
            return []
        return [{"label": e["label"], "t_ms": e["t_ms"], "correct": e["correct"]} for e in self.ai_said]

    def public_round_info(self, now_ms: float) -> dict:
        """Round info that is safe for the GUESSER's screen (two-screen mode).

        Always present (all states):
          state         "idle" | "playing" | "result"
          timed         True when rounds have a time limit
          elapsed       seconds since the round start (frozen at the end in RESULT, 0.0 in IDLE)
          time_left     seconds left (frozen at the end time in RESULT, full duration in IDLE);
                        None when untimed
          duration      round length in seconds; None when untimed
          timer_frac    time_left / duration in [0, 1] (1.0 in IDLE); None when untimed
          result        outcome in RESULT ("ai" | "friend" | "time_up" | "skipped"), else None
          score_ai, score_friend, score_humans   ints (score_humans == score_friend, the team score)
          ai_locked     True only in RESULT when the AI won
          card_no       card number to look up on the card sheet (None when no deck is used);
                        a number only, never the word
          ai_said       words the AI said this round: [{"label", "t_ms", "correct"}] (copies, no p);
                        [] in IDLE. Deliberately public: the guesser hears what the AI says. While
                        PLAYING every entry has correct=False (saying the target ends the round in
                        the same update, so a correct entry only exists in RESULT).
          ai_conf       top-1 probability of the latest classification while PLAYING (float, no
                        label); None in IDLE/RESULT or when nothing was classified (or it was empty)
          ai_thinking   bool: the AI has decided on a word and will say it after its reaction delay
                        (--ai-delay > 0); True only while PLAYING. Never the pending label, its p
                        or its due time.
        Only in RESULT (the keys are ABSENT otherwise, not None):
          target        the word
          ai_label      the AI's locked label if result == "ai", else None
          ai_history    copy of `ai_history` (list of {"t_ms", "label", "p", "p_max"})

        While PLAYING there is no target key, no value equal to the target, and nothing from the
        AI's live guesses except the two public fields above (said wrong words, a bare top-1
        confidence, the bare ai_thinking flag). IDLE reveals nothing either.
        """
        base = self.info(now_ms)
        dur = base["duration"]
        if dur is None:
            frac = None
        else:
            frac = min(1.0, max(0.0, base["time_left"] / dur)) if dur > 0 else 0.0
        out = {
            "state": base["state"],
            "timed": base["timed"],
            "elapsed": base["elapsed"],
            "time_left": base["time_left"],
            "duration": dur,
            "timer_frac": frac,
            "result": base["result"],
            "score_ai": base["score_ai"],
            "score_friend": base["score_friend"],
            "score_humans": base["score_humans"],
            "ai_locked": base["ai_locked"],
            "card_no": self.card_no if self.state != IDLE else None,
            "ai_said": base["ai_said"],
            "ai_conf": base["ai_conf"],
            "ai_thinking": base["ai_thinking"],
        }
        if self.state == RESULT:
            out["target"] = self.target
            out["ai_label"] = self.target if self.result == "ai" else None
            out["ai_history"] = [dict(e) for e in self.ai_history]
        return out
