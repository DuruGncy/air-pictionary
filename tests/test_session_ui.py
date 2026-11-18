"""Plain-assert tests for the --ui game glue (airdraw/game/session_ui.py + the play.py helpers that use it).

No camera, no windows, no audio: the match flow is driven through GameFlow with real Game / Match /
CallSession / Turns objects and the pure equivalents of play.py's start_round / swap_roles / request_next /
auto_next (same order of calls as the main loop).

Run: .venv\\Scripts\\python.exe tests\\test_session_ui.py (or pytest).
"""
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from airdraw.categories import read_categories  # noqa: E402
from airdraw.game.call import DRAW, GUESS, CallSession  # noqa: E402
from airdraw.game.deck import Deck  # noqa: E402
from airdraw.game.match import INTRO, MATCH_END, PLAYING as M_PLAYING, RESULT as M_RESULT, TITLE, Match  # noqa: E402
from airdraw.game.rounds import PLAYING, Game  # noqa: E402
from airdraw.game.session_ui import (LOCAL, STRIP_H, CallViews, GameFlow, GuesserTile, SoundCues,  # noqa: E402
                                     call_names, compose_call_views, human_entry, human_said_view,
                                     place_word_window, tile_frame, tile_source, word_owner)
from airdraw.game.turns import Turns  # noqa: E402
from airdraw.ui.game_view import render_word_strip  # noqa: E402
from play import GAME_KEY_BAR, KEY_ACTIONS, KEY_BAR, key_bar, play_sounds  # noqa: E402

CATS = read_categories()


# ------------------------------------------------------------------ a tiny app (play.py's order of calls)
class App:
    def __init__(self, call=None, turns=None, first_to=2, intro_ms=3000.0):
        self.g = Game(CATS, threshold=0.5, lock_frames=1)
        if call is not None and call.auto:
            self.g.result_show_ms = max(self.g.result_show_ms, call.auto_next_ms)
        self.m = Match(first_to=first_to, intro_ms=intro_ms)
        self.call, self.turns = call, turns
        self.flow = GameFlow(self.g, self.m, call=call, turns=turns)
        self.rng = random.Random(0)
        self.cues = SoundCues()
        self.sounds = []
        self.human_log = []

    def flush(self, now):
        for r in self.g.pop_finished():
            if self.call is not None:
                self.call.record(r)
                self.call.round_ended(self.g.t_end, self.g)
            elif self.turns is not None:
                r.update(drawer=self.turns.drawer, guesser=self.turns.guesser)
            self.flow.finished(r, now)

    def start_round(self, now, auto=False):
        if self.call is not None:
            self.call.deal(self.g, now, self.rng, auto=auto)
        else:
            self.g.start(now, self.rng)  # rotate=False: GameFlow.request rotated already
        self.flush(now)
        self.human_log.clear()

    def swap(self, now):
        if self.g.state == PLAYING or not self.call.swap(self.g, now):
            return False
        self.flow.swapped()
        return True

    def request_next(self, now, auto=False):
        if self.g.skip(now):
            self.flush(now)
        return self.flow.request(now, auto=auto)

    def auto_next(self, now, early=False):
        return self.call.run_auto(lambda: self.swap(now), lambda: self.request_next(now, auto=not early))

    def key_n(self, now):
        if self.flow.n_starts_auto():
            return self.auto_next(now, early=True)
        return self.request_next(now)

    def key_x(self, now):
        if not self.flow.cancel(now):
            self.g.skip(now)

    def frame(self, now):
        self.flush(now)
        if self.flow.auto_due(now) == "auto":
            self.auto_next(now)
        else:
            self.flow.match_end_due(now)
        if self.flow.intro_due(now):
            self.start_round(now, auto=self.flow.pending_auto)
            self.flow.started(now)
        self.sounds += self.cues.update(now, self.m.public(now), self.g.public_round_info(now),
                                        sum(1 for e in self.human_log if not e["correct"]))


def test_local_flow_intro_rotation_cancel_and_match_end():
    app = App(turns=Turns(["Anna", "Ben"]), first_to=1)
    m = app.m
    assert m.phase == TITLE and (m.drawer_name, m.guesser_name) == ("Anna", "Ben")
    assert app.key_n(0.0) == "intro" and m.phase == INTRO
    app.frame(1000.0)
    assert app.g.state != PLAYING  # the round starts only when the intro is over
    app.frame(3000.0)
    assert app.g.state == PLAYING and m.phase == M_PLAYING and app.g.t_start == 3000.0
    app.key_x(4000.0)  # skip: nobody scores, result
    app.frame(4000.0)
    assert m.phase == M_RESULT and m.rounds[-1]["outcome"] == "skipped" and m.rounds[-1]["drawer"] == "Anna"
    assert app.key_n(5000.0) == "intro" and (m.drawer_name, m.guesser_name) == ("Ben", "Anna")  # rotated first
    app.key_x(5500.0)  # x during the intro cancels it, no round
    assert m.phase == M_RESULT and app.g.state != PLAYING
    assert app.key_n(6000.0) == "intro" and app.turns.drawer == "Ben"  # no second rotation
    app.frame(9000.0)
    assert app.g.state == PLAYING and app.g.rounds[-1]["drawer"] == "Anna"
    app.g.friend_guessed(10_000.0)
    app.frame(10_000.0)
    assert m.score_humans == 1 and m.decided and m.rounds[-1]["drawer"] == "Ben"
    assert app.key_n(11_000.0) == "match_end" and m.phase == MATCH_END and app.turns.drawer == "Ben"
    assert app.key_n(12_000.0) == "new_match" and m.match_no == 2 and m.score_humans == 0
    assert app.turns.drawer == "Anna"  # the drawer rotates into match 2 too
    app.frame(15_000.0)
    assert app.g.state == PLAYING
    # n while playing: skipped + flushed first, then the next intro
    assert app.key_n(16_000.0) == "intro" and app.g.rounds[-1]["outcome"] == "skipped"
    assert m.rounds[-1]["outcome"] == "skipped" and app.turns.drawer == "Ben"
    assert [s["match_no"] for s in m.all_summaries()] == [1, 2]


def test_local_deciding_round_goes_to_match_end_by_itself():
    app = App(turns=Turns(["Anna", "Ben"]), first_to=1)
    app.key_n(0.0)
    app.frame(3000.0)
    app.g.friend_guessed(4000.0)
    app.frame(4000.0)
    assert app.m.phase == M_RESULT and app.m.decided
    app.frame(6999.0)
    assert app.m.phase == M_RESULT
    app.frame(7000.0)
    assert app.m.phase == MATCH_END and app.g.state != PLAYING
    app.frame(60_000.0)
    assert app.m.phase == MATCH_END  # waits for n
    assert app.key_n(60_001.0) == "new_match" and app.turns.drawer == "Ben"
    # a non-deciding result never moves on by itself
    app2 = App(turns=Turns(["A", "B"]), first_to=3)
    app2.key_n(0.0)
    app2.frame(3000.0)
    app2.g.friend_guessed(4000.0)
    app2.frame(4000.0)
    app2.frame(1e6)
    assert app2.m.phase == M_RESULT


def test_n_during_intro_starts_at_once_and_intro_zero():
    app = App(turns=Turns(["A", "B"]), intro_ms=3000.0)
    app.key_n(0.0)
    assert app.key_n(500.0) == "start"  # second n: skip the countdown
    app.frame(500.0)
    assert app.g.state == PLAYING and app.g.t_start == 500.0
    app0 = App(turns=Turns(["A", "B"]), intro_ms=0.0)
    assert app0.key_n(0.0) == "start"
    app0.frame(0.0)
    assert app0.g.state == PLAYING and app0.sounds == ["go"]  # no ticks without an intro


def test_call_auto_next_stops_at_match_end_and_n_resumes():
    call = CallSession(DRAW, partner_name="Anna", my_name="Mathias", deck=Deck("s", CATS), auto_next_s=5)
    app = App(call=call, first_to=2)
    m, g = app.m, app.g
    assert (m.drawer_name, m.guesser_name) == ("Mathias", "Anna")
    app.key_n(0.0)
    for t in (0.0, 1000.0, 2000.0, 3000.0):
        app.frame(t)
    assert g.state == PLAYING and call.role == DRAW and g.rounds == []
    g.friend_guessed(4000.0)
    app.frame(4000.0)
    assert m.score_humans == 1 and call.next_at == 9000.0
    app.frame(9000.0)  # countdown over: swap, then the intro (the card is dealt only at its end)
    assert call.role == GUESS and m.phase == INTRO and call.deck.dealt == 0 and app.flow.pending_auto
    assert (m.drawer_name, m.guesser_name) == ("Anna", "Mathias")
    app.frame(12_000.0)
    assert g.state == PLAYING and g.card_no == 1 and call.n_auto_rounds == 1
    g.friend_guessed(13_000.0)
    app.frame(13_000.0)
    # deciding round: no countdown at all ("next round in 5" is not shown), the swap stays pending
    assert m.decided and m.winner == "humans" and not call.counting_down and call.countdown(13_000.0) is None
    from play import game_view_args
    from airdraw.tracking.drawing import Drawing
    assert game_view_args(g, m, Drawing(), None, [], 13_500.0, call)["countdown"] is None
    app.frame(15_999.0)
    assert m.phase == M_RESULT  # the result splash ...
    app.frame(16_000.0)  # ... then the match end by itself: no key, no swap
    assert m.phase == MATCH_END and call.role == GUESS and not call.counting_down and not call.paused
    assert call.n_pauses == 0 and call.swap_pending
    for t in (19_000.0, 60_000.0, 1e6):
        app.frame(t)
    assert m.phase == MATCH_END and g.state != PLAYING and call.n_swaps == 1  # stays there
    assert app.key_n(1e6 + 1) == "started"  # n: the pending swap first, then match 2's intro
    assert call.role == DRAW and m.match_no == 2 and m.phase == INTRO and not app.flow.pending_auto
    app.frame(1e6 + 3001)
    assert g.state == PLAYING and call.role == DRAW and g.card_no is None
    recs = [r for r in g.rounds]
    assert [r["auto"] for r in recs] == [False, True]
    # ticks only on the frames this test runs: 3 in intro 1 (0 / 1 / 2 s), 1 in intro 2, none in intro 3
    assert "match_win" in app.sounds and app.sounds.count("go") == 3 and app.sounds.count("tick") == 4
    assert app.sounds.count("correct") == 1  # the deciding point plays match_win instead


def test_call_r_during_intro_updates_names_and_p_pause_keeps_match():
    call = CallSession(DRAW, partner_name="Anna", my_name="Mathias", deck=Deck("s", CATS), auto_next_s=5)
    app = App(call=call, first_to=3)
    app.key_n(0.0)
    assert app.swap(1000.0) and call.role == GUESS
    assert (app.m.drawer_name, app.m.guesser_name) == ("Anna", "Mathias")
    app.frame(3000.0)
    assert app.g.state == PLAYING and app.g.card_no == 1  # dealt in the role chosen during the intro
    assert not app.swap(3500.0)  # refused while playing


def test_human_said_view_whitelist():
    log = [dict(human_entry("is it a cat", 1234.56, False), secret="house"),
           human_entry("house!", 2000.0, True)]
    v = human_said_view(log, PLAYING)
    assert v == [{"text": "is it a cat", "t_ms": 1234.6, "correct": False}]  # correct dropped while playing
    v = human_said_view(log, "result")
    assert [set(e) for e in v] == [{"text", "t_ms", "correct"}] * 2 and v[1]["correct"] is True
    assert human_said_view(None, None) == []


def test_sound_cues_no_duplicate_wrong_and_rate_limit():
    c = SoundCues(wrong_gap_ms=700)
    mp = dict(phase=INTRO, match_no=1, round_no=1, intro_seconds_left=3, rounds=[], winner=None)
    assert c.update(0, mp, None) == ["tick"]
    assert c.update(100, mp, None) == []
    assert c.update(1000, dict(mp, intro_seconds_left=2), None) == ["tick"]
    play = dict(mp, phase=M_PLAYING, intro_seconds_left=None)
    pub = dict(state="playing", ai_said=[])
    assert c.update(3000, play, pub) == ["go"]
    said = [dict(label="cat", t_ms=1, correct=False)]
    assert c.update(3100, play, dict(pub, ai_said=said)) == ["wrong"]
    for t in (3200, 5000, 9000):  # the same said word never again
        assert c.update(t, play, dict(pub, ai_said=said)) == []
    said2 = said + [dict(label="dog", t_ms=2, correct=False)]
    assert c.update(9100, play, dict(pub, ai_said=said2)) == ["wrong"]
    assert c.update(9200, play, dict(pub, ai_said=said2), human_wrong=1) == []  # rate-limited
    assert c.suppressed == 1
    assert c.update(9300, play, dict(pub, ai_said=said2), human_wrong=1) == []  # not replayed later
    assert c.update(10_000, play, dict(pub, ai_said=said2), human_wrong=2) == ["wrong"]
    res = dict(play, phase=M_RESULT, rounds=[dict(outcome="ai")])
    assert c.update(11_000, res, dict(pub, state="result")) == ["ai_wins"]
    assert c.update(11_100, res, None) == []
    res2 = dict(res, rounds=[dict(outcome="ai"), dict(outcome="friend")])
    assert c.update(12_000, res2, None) == ["correct"]
    res3 = dict(res, rounds=res2["rounds"] + [dict(outcome="ai")], winner="ai")
    assert c.update(13_000, res3, None) == ["match_lose"]
    # match 2 starts with an empty round list: no sound for the reset
    assert c.update(14_000, dict(mp, match_no=2, intro_seconds_left=3), None) == ["tick"]


class FakePlayer:
    def __init__(self, dur=250.0):
        self.dur, self.played = dur, []

    def play(self, name, now_ms=None):
        self.played.append(name)
        return self.dur


class FakeVoice:
    def __init__(self):
        self.ducks = []

    def duck(self, ms):
        self.ducks.append(ms)


def test_play_sounds_ducks_and_off_plays_nothing():
    p, v, counts = FakePlayer(), FakeVoice(), {}
    assert play_sounds(p, ["tick", "go"], v, counts) == 500.0
    assert p.played == ["tick", "go"] and v.ducks == [250.0, 250.0] and counts == {"tick": 1, "go": 1}
    assert play_sounds(None, ["tick"], v, counts) == 0.0 and v.ducks == [250.0, 250.0]  # --sound off
    silent = FakePlayer(dur=0.0)  # skipped by the priority rule / missing file: no duck, no count
    play_sounds(silent, ["wrong"], v, counts)
    assert "wrong" not in counts and len(v.ducks) == 2
    play_sounds(p, ["correct"], None, counts)  # no voice: plays, nothing to duck
    assert counts["correct"] == 1


class FakeSource:
    def __init__(self, frame, t):
        self.frame, self.t, self.peeks = frame, t, 0

    def peek(self):
        self.peeks += 1
        return None if self.frame is None else (self.frame, self.t)


def test_tile_source_by_mode_and_role():
    cam, scr = object(), object()
    assert tile_source(None, cam, scr) == (None, False)
    call = CallSession(DRAW, deck=Deck("s", CATS))
    assert tile_source(call, cam, scr, remote_mirror=True) == (scr, True)
    assert tile_source(call, cam, None, remote_mirror=False) == (None, False)
    call.swap(None)
    assert tile_source(call, cam, scr) == (cam, True)
    assert call_names(call) == ("partner", "Host")


def test_tile_frame_staleness_black_and_mirror():
    img = np.zeros((480, 640, 3), np.uint8)
    img[:, :320] = 200  # left half bright
    assert tile_frame(None, 10.0) is None
    assert tile_frame((img, 7.0), 10.0) is None  # 3 s old: avatar
    assert tile_frame((np.zeros_like(img), 9.9), 10.0) is None  # black: avatar
    out = tile_frame((img, 9.5), 10.0)
    assert out.shape == (360, 480, 3) and out[0, 0, 0] == 200 and out is not img
    out = tile_frame((img, 9.5), 10.0, mirror=True)
    assert out[0, 0, 0] == 0 and out[0, -1, 0] == 200
    small = img[:200, :300].copy()
    out = tile_frame((small, 9.5), 10.0)
    assert out.shape == small.shape and out is not small


def test_guesser_tile_throttle_and_source_change():
    img = np.full((120, 160, 3), 128, np.uint8)
    src = FakeSource(img, 100.0)
    t = GuesserTile(max_fps=10, max_age_s=2.0)
    assert t.frame(src, now_s=100.0) is not None and src.peeks == 1
    for k in range(9):  # within 100 ms: cached
        assert t.frame(src, now_s=100.0 + k * 0.01) is not None
    assert src.peeks == 1
    t.frame(src, now_s=100.11)
    assert src.peeks == 2
    src.t = 100.0  # the source stalls (WhatsApp holds the camera): the cached face expires -> avatar
    assert t.frame(src, now_s=102.5) is None
    other = FakeSource(img, 102.5)
    assert t.frame(other, now_s=102.51) is not None and other.peeks == 1  # new source: at once
    assert t.frame(None, now_s=102.52) is None
    assert t.frame(FakeSource(None, None), now_s=103.0) is None
    assert t.frame(object(), now_s=104.0) is None  # no peek() (sync camera): avatar


def test_threaded_camera_peek_leaves_counters_alone():
    """The role-guess tile peeks the idle webcam: no consumed / duplicate / dropped counts, no hand-out state
    (the FpsWatchdog is fed from the main loop's reads only), and a released reader peeks None."""
    import time

    from airdraw.tracking.camera import ThreadedCamera

    class Cap:
        def __init__(self):
            self.released = False

        def read(self):
            if self.released:
                return False, None
            time.sleep(0.005)
            return True, np.full((48, 64, 3), 100, np.uint8)

        def release(self):
            self.released = True

    cam = ThreadedCamera(Cap())
    try:
        t0 = time.perf_counter()
        while cam.peek() is None and time.perf_counter() - t0 < 2.0:
            time.sleep(0.005)
        for _ in range(20):
            p = cam.peek()
            assert p is not None and p[0].shape == (48, 64, 3) and p[1] <= time.perf_counter()
        assert (cam.consumed, cam.duplicates, cam.dropped, cam._last_seq) == (0, 0, 0, 0)
        ok, _, info = cam.read()
        assert ok and info["seq"] >= 1 and cam.consumed == 1
    finally:
        cam.release()
    assert cam.peek() is None


def test_place_word_window_avoids_shared_window():
    mon = dict(x=0, y=0, w=2560, h=1600)
    share = (1250, 40, 1280, 720)
    x, y = place_word_window((420, 180), mon, [share])
    r = (x, y - 40, 420, 220)
    assert not (r[0] < share[0] + share[2] and share[0] < r[0] + r[2] and r[1] < share[1] + share[3]
                and share[1] < r[1] + r[3])
    assert (x, y) == (30, 70)
    # top-left taken (e.g. her call video): another corner
    x2, y2 = place_word_window((420, 180), mon, [share, (0, 0, 800, 600)])
    assert (x2, y2) != (30, 70) and x2 + 420 <= 2560 and y2 + 180 <= 1600


def test_game_key_bar_and_classic_bar_unchanged():
    assert all(KEY_ACTIONS[ord(k)] == a for k, a, _, _ in GAME_KEY_BAR)
    assert KEY_ACTIONS[ord("d")] == "ui:debug" and not any(k == "d" for k, *_ in KEY_BAR)
    # "l: AI level" (difficulty levels) in every role of the game bar; the classic bar below is unchanged
    assert key_bar(DRAW, ui="game") == ["n: next round", "x: skip", "y: guessed it", "r: swap roles", "p: pause",
                                        "u: undo", "c: clear", "w: camera", "l: AI level", "h: hide keys", "q: quit"]
    assert key_bar(GUESS, ui="game") == ["n: next round", "x: skip", "y: guessed it", "r: swap roles",
                                         "p: pause", "l: AI level", "h: hide keys", "q: quit"]
    assert key_bar(LOCAL, auto=False, ui="game") == ["n: next round", "x: skip", "y: guessed it", "u: undo",
                                                     "c: clear", "l: AI level", "h: hide keys", "q: quit"]
    assert "p: pause" not in key_bar(DRAW, auto=False, ui="game")
    # --ui classic: exactly the Day 7 bar
    assert key_bar(DRAW) == ["n: new round", "x: skip", "y: guessed it", "r: swap roles", "p: pause", "u: undo",
                             "c: clear", "w: camera", "h: hide keys", "q: quit"]
    assert key_bar(LOCAL) == []


# ------------------------------------------------------------------ call views: the secret word's routing
def _frame(h=720, w=1280, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def _views(target, card_no, role, active=True, drawer="Anna", frame=None, reuse=None):
    f = _frame() if frame is None else frame
    if reuse is not None:
        s, h = reuse.compose(f, target, card_no, role, active, drawer)
        return s.copy(), h.copy()
    return compose_call_views(f, target, card_no, role, active, drawer)


def test_word_owner():
    assert word_owner(DRAW) == "host" and word_owner(GUESS) == "shared"
    try:
        word_owner("spectator")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown role must raise")


def test_call_views_shapes_frame_rows_and_no_mutation():
    for compose in (compose_call_views, CallViews().compose):
        f = _frame()
        f0 = f.copy()
        for role, active, target in ((DRAW, True, "house"), (GUESS, True, "cat"), (GUESS, False, "cat"),
                                     (DRAW, True, None)):
            s, h = compose(f, target, 3, role, active, "Anna")
            assert s.shape == h.shape == (720 + STRIP_H, 1280, 3) and s.dtype == h.dtype == np.uint8
            assert np.array_equal(s[:720], f) and np.array_equal(h[:720], f)
            assert np.array_equal(f, f0), "the input frame was mutated"
        s, h = compose(_frame(270, 480), "cat", None, GUESS, True, "Anna")  # another shape
        assert s.shape == h.shape == (270 + STRIP_H, 480, 3)


def test_call_views_role_guess_word_only_in_shared():
    for reuse in (None, CallViews()):
        s1, h1 = _views("house", 1, GUESS, reuse=reuse)
        s2, h2 = _views("cat", 2, GUESS, reuse=reuse)
        s3, h3 = _views("cat", None, GUESS, reuse=reuse)
        # the host (guesser) window does not depend on the word or the card number
        assert np.array_equal(h1, h2) and np.array_equal(h1, h3)
        # the shared window (the partner draws) shows the word: differs from host and between targets
        assert not np.array_equal(s1, h1) and not np.array_equal(s1, s2)
        assert not np.array_equal(s2, s3)  # the card number is shown too
        # the host strip is the hidden look for the drawer, not neutral
        assert np.array_equal(h1[720:], render_word_strip(hidden_for="Anna", size=(1280, STRIP_H)))
        assert np.array_equal(s1[720:], render_word_strip(word="house", card_no=1, size=(1280, STRIP_H)))


def test_call_views_role_draw_word_only_in_host():
    for reuse in (None, CallViews()):
        s1, h1 = _views("house", None, DRAW, drawer="Mathias", reuse=reuse)
        s2, h2 = _views("cat", 5, DRAW, drawer="Mathias", reuse=reuse)
        assert np.array_equal(s1, s2)  # the shared window: never the word
        assert not np.array_equal(h1, h2) and not np.array_equal(h1, s1)
        assert np.array_equal(h1[720:], render_word_strip(word="house", size=(1280, STRIP_H)))
        assert np.array_equal(s1[720:], render_word_strip(hidden_for="Mathias", size=(1280, STRIP_H)))


def test_call_views_neutral_outside_a_round():
    neutral = render_word_strip(size=(1280, STRIP_H))
    for reuse in (None, CallViews()):
        imgs = [_views(t, c, role, active=a, reuse=reuse) for role in (DRAW, GUESS)
                for t, c, a in (("house", 1, False), ("cat", 2, False), (None, 3, True), (None, None, False))]
        for s, h in imgs:
            assert np.array_equal(s, h) and np.array_equal(s[720:], neutral)
            assert np.array_equal(s, imgs[0][0])


def test_call_views_buffers_reused_and_overwritten():
    cv = CallViews()
    f = _frame()
    s1, h1 = cv.compose(f, "house", 1, GUESS, True, "Anna")
    s2, h2 = cv.compose(f, "house", 1, DRAW, True, "Anna")
    assert s1 is s2 and h1 is h2  # documented: the next call overwrites the returned arrays
    assert np.array_equal(h2[720:], render_word_strip(word="house", card_no=1, size=(1280, STRIP_H)))
    s1[:] = 0  # a caller scribbling on a returned buffer leaves no stale pixels
    s3, _ = cv.compose(f, "house", 1, DRAW, True, "Anna")
    assert np.array_equal(s3, compose_call_views(f, "house", 1, DRAW, True, "Anna")[0])


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"OK: {len(tests)} tests passed")
