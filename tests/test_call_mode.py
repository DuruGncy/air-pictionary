"""Plain-assert tests for play.py --call (no camera, no screen grab, no audio device, no windows).

Drives the call-mode logic (airdraw/game/call.py CallSession + the play.py helpers that decide what may
reach the screens) with real Game / Drawing / GuesserView objects.
Leak checks are OCR-free: two rounds that differ ONLY in the secret (target word, AI guesses) must give
pixel-identical shared windows while PLAYING; the card number must change the image.

Run: .venv\\Scripts\\python.exe tests\\test_call_mode.py (or pytest).
"""
import csv
import queue
import random
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from airdraw.categories import read_categories  # noqa: E402
from airdraw.game.call import DRAW, GUESS, YOU, CallSession  # noqa: E402
from airdraw.game.deck import Deck, card_target  # noqa: E402
from airdraw.game.rounds import PLAYING, RESULT, Game  # noqa: E402
from airdraw.game.speech import VoiceListener  # noqa: E402
from airdraw.tracking.drawing import Drawing  # noqa: E402
from airdraw.ui import dashboard as ui  # noqa: E402
from play import (CALL_CSV_COLS, KEY_ACTIONS, KEY_BAR, VOICE_CSV_COLS, dashboard_visible, key_bar,  # noqa: E402
                  letterbox, rects_overlap, shared_view_args, write_voice_rounds)

CATS = read_categories()
FRAME = (640, 480)
VOICE_UI = dict(enabled=True, status="ready", listening=True, level=0.05, speaking=False,
                last_text="is it a house", last_match=None, last_correct=False, stt_ms=90.0)


def _game():
    return Game(CATS, duration_ms=20000, threshold=0.5, lock_frames=3)


def _drawing():
    d = Drawing()
    d.pen_down(((0, 0, 255), 4))
    for i in range(40):
        d.add_point(200.0 + 5 * i, 200.0 + 40 * np.sin(i / 6), 33.0 * i)
    d.pen_up()
    return d


def _two_seeds_different_first_card():
    """Two deck seeds whose card 1 holds different words (same card number, different secret)."""
    a = "seedA"
    for k in range(100):
        b = f"seedB{k}"
        if card_target(a, CATS, 1) != card_target(b, CATS, 1):
            return a, b
    raise AssertionError("no seeds found")


def _walk(o):
    if isinstance(o, dict):
        for k, v in o.items():
            yield k
            yield from _walk(v)
    elif isinstance(o, (list, tuple)):
        for v in o:
            yield from _walk(v)
    else:
        yield o


def _frozen_clock(f):
    def wrapped():
        orig = ui.time_ms_now
        ui.time_ms_now = lambda: 0.0  # "AI is watching..." dots animate with the clock
        try:
            f()
        finally:
            ui.time_ms_now = orig
    wrapped.__name__ = f.__name__
    return wrapped


@_frozen_clock
def test_role_b_shared_view_hides_target_and_ai_labels():
    """Role guess: rounds that differ only in the word and the AI's live guesses render identically."""
    sa, sb = _two_seeds_different_first_card()
    d = _drawing()
    views, args_seen, games = [], [], []
    for seed, guess_names in ((sa, ("cat", "dog", "sun")), (sb, ("tree", "fish", "key"))):
        call = CallSession(GUESS, partner_name="Anna", deck=Deck(seed, CATS))
        g = _game()
        call.deal(g, 0.0)
        assert g.state == PLAYING and g.card_no == 1
        # AI: target top-1 but below the lock threshold, then other labels: nothing may leak
        g.update(500.0, [(g.target, 0.45), (guess_names[0], 0.3)], 40)
        g.update(900.0, [(guess_names[1], 0.6), (g.target, 0.2), (guess_names[2], 0.1)], 40)
        assert g.state == PLAYING
        a = shared_view_args(g, d, {**VOICE_UI, "last_match": guess_names[2]}, 1000.0, call)
        a["voice_ui"]["last_match"] = None  # the guesser's own wrong guess may be shown; equalise it here
        args_seen.append((a, g, guess_names))
        gv = ui.GuesserView()
        views.append(gv.render(**a, size=(1280, 720), frame_size=FRAME).copy())
        assert np.array_equal(views[-1], ui.render_guesser_view(**a, size=(1280, 720), frame_size=FRAME))
        games.append(g)
    assert games[0].target != games[1].target
    assert np.array_equal(views[0], views[1]), "the shared window depends on the secret word / AI guesses"
    # nothing in the shared-window inputs equals the word or an AI label
    for a, g, names in args_seen:
        values = [v for v in _walk({k: v for k, v in a.items() if k != "strokes"}) if isinstance(v, str)]
        for secret in (g.target, *names[:2]):
            assert secret not in values, (secret, values)
        assert "target" not in a["public_info"] and "ai_history" not in a["public_info"]
    # the card number IS shown: dropping it changes the image
    a0 = dict(args_seen[0][0])
    a0["public_info"] = {**a0["public_info"], "card_no": None}
    assert not np.array_equal(views[0], ui.render_guesser_view(**a0, size=(1280, 720), frame_size=FRAME))
    a2 = dict(args_seen[0][0])
    a2["public_info"] = {**a2["public_info"], "card_no": 2}
    assert not np.array_equal(views[0], ui.render_guesser_view(**a2, size=(1280, 720), frame_size=FRAME))
    # after the round the word may be revealed (the view changes)
    g = games[0]
    g.skip(2000.0)
    r = ui.render_guesser_view(**shared_view_args(g, d, VOICE_UI, 2000.0, CallSession(GUESS, deck=Deck(sa, CATS))),
                               size=(1280, 720), frame_size=FRAME)
    assert g.state == RESULT and not np.array_equal(r, views[0])


@_frozen_clock
def test_role_b_camera_mode_hides_secret_too():
    """Same check with the call video behind the strokes (what the shared window shows in role guess)."""
    sa, sb = _two_seeds_different_first_card()
    d = _drawing()
    cam = np.random.default_rng(0).integers(0, 256, (480, 640, 3), dtype=np.uint8)
    out = []
    for seed in (sa, sb):
        call = CallSession(GUESS, deck=Deck(seed, CATS))
        g = _game()
        call.deal(g, 0.0)
        g.update(400.0, [(g.target, 0.4)], 40)
        out.append(ui.GuesserView().render(**shared_view_args(g, d, VOICE_UI, 800.0, call), size=(960, 540),
                                           frame_size=FRAME, camera=cam).copy())
    assert np.array_equal(out[0], out[1])


def test_dashboard_never_shown_in_role_b():
    assert dashboard_visible(None)
    call = CallSession(DRAW, deck=Deck("s", CATS))
    assert dashboard_visible(call)
    assert call.swap(_game())
    assert call.role == GUESS and not dashboard_visible(call)
    assert call.swap(_game()) and dashboard_visible(call)


def test_swap_blocked_while_playing():
    call = CallSession(DRAW, deck=Deck("s", CATS))
    g = _game()
    call.deal(g, 0.0)
    assert g.state == PLAYING
    assert not call.can_swap(g) and not call.swap(g, 1.0)
    assert call.role == DRAW and call.n_swaps == 0 and call.t_swap is None
    g.skip(100.0)
    assert call.swap(g, 2.0) and call.role == GUESS and call.t_swap == 2.0
    g.tick(10_000.0)  # RESULT -> IDLE
    assert call.swap(g) and call.role == DRAW
    assert KEY_ACTIONS[ord("r")] == "call:swap"


def test_guess_role_without_deck_deals_random_target():
    """The deck is optional (two-window call view): role guess without one constructs, swaps and deals a
    random target with no card number, exactly like role draw."""
    call = CallSession(GUESS)
    g = _game()
    t = call.deal(g, 0.0, random.Random(3))
    assert g.state == PLAYING and t == g.target and t in CATS
    assert g.card_no is None and g.public_round_info(1.0)["card_no"] is None
    g.skip(10.0)
    # same rng seed -> the same word as role draw would get (game.start(now, rng))
    g2 = _game()
    CallSession(DRAW).deal(g2, 0.0, random.Random(3))
    assert g2.target == t
    rec = call.record(g.pop_finished()[-1])
    assert rec["card_no"] is None and rec["role"] == GUESS and rec["source"] == "call_remote"
    call = CallSession(DRAW)
    assert call.can_swap_to(GUESS) and call.can_swap_to(DRAW) and not call.can_swap_to("x")
    assert call.swap(_game()) and call.role == GUESS
    try:
        CallSession("spectator")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown role must fail")


def test_voice_and_frame_source_follow_role():
    call = CallSession(DRAW, deck=Deck("s", CATS))
    assert (call.voice_source, call.frame_source, call.drawer, call.guesser) == ("loopback", "webcam", YOU, "partner")
    call.swap(None)
    assert (call.voice_source, call.frame_source, call.drawer, call.guesser) == ("mic", "screen", "partner", YOU)


def test_role_a_random_target_no_card_role_b_deck_cards():
    deck = Deck("secret", CATS)
    call = CallSession(DRAW, deck=deck)
    g = _game()
    call.deal(g, 0.0, random.Random(3))
    assert g.card_no is None and g.public_round_info(1.0)["card_no"] is None and deck.dealt == 0
    g.skip(10.0)
    call.swap(g)
    for n in (1, 2, 3):
        t = call.deal(g, 100.0 * n)
        assert g.card_no == n and t == card_target("secret", CATS, n)
        assert g.public_round_info(100.0 * n + 1)["card_no"] == n


def test_scoreboard_is_humans_vs_ai():
    call = CallSession(DRAW, partner_name="Anna", my_name="Mathias", deck=Deck("s", CATS))
    assert call.scoreboard() == dict(entries=[("Humans", 0), ("AI", 0)], speaker="Anna")
    call.scores.update(you=2, partner=3, ai=4)
    sb = call.scoreboard()
    assert sb["entries"] == [("Humans", 5), ("AI", 4)] and sb["speaker"] == "Anna"
    assert ui.scoreboard_spec(sb)[0] == (("Humans", 5), ("AI", 4))


def test_scoreboard_attribution_after_swap():
    call = CallSession(DRAW, partner_name="Anna", my_name="Mathias", deck=Deck("s", CATS))
    g = _game()
    recs = []

    def finish(how, t):
        if how == "friend":
            g.friend_guessed(t)
        elif how == "ai":
            for k in range(3):
                g.update(t + k, [(g.target, 0.9)], 10)
        elif how == "time_up":
            g.tick(t + 25_000)
        for r in g.pop_finished():
            recs.append(call.record(r))

    call.deal(g, 0.0)
    finish("friend", 1000.0)  # role draw: she guessed -> partner
    call.deal(g, 30_000.0)
    finish("ai", 31_000.0)
    assert call.scores == {"you": 0, "partner": 1, "ai": 1}
    g.tick(99_000.0)
    assert call.swap(g)
    call.deal(g, 100_000.0)
    finish("friend", 101_000.0)  # role guess: you guessed -> you
    call.deal(g, 130_000.0)
    finish("time_up", 130_000.0)  # nobody
    call.deal(g, 200_000.0)
    call.deal(g, 201_000.0)  # the previous round ends as skipped
    for r in g.pop_finished():
        recs.append(call.record(r))
    assert call.scores == {"you": 1, "partner": 1, "ai": 1}, call.scores
    assert [(r["role"], r["drawer"], r["guesser"], r["outcome"], r["source"]) for r in recs] == [
        (DRAW, YOU, "Anna", "friend", "call_local"), (DRAW, YOU, "Anna", "ai", "call_local"),
        (GUESS, "Anna", YOU, "friend", "call_remote"), (GUESS, "Anna", YOU, "time_up", "call_remote"),
        (GUESS, "Anna", YOU, "skipped", "call_remote")]
    assert [r["card_no"] for r in recs] == [None, None, 1, 2, 3]  # each round keeps ITS card
    # round drawings (play.py flush_rounds: meta = record minus target/outcome) carry the call source
    meta = {k: v for k, v in recs[2].items() if k not in ("target", "outcome")}
    nd = _drawing().to_record(recs[2]["target"], (487, 279), mode="round", **meta)
    assert nd["source"] == "call_remote" and nd["drawer"] == "Anna" and nd["card_no"] == 1
    assert _drawing().to_record("x", FRAME, **{k: v for k, v in recs[0].items()
                                              if k not in ("target", "outcome")})["source"] == "call_local"
    sb = call.scoreboard()
    assert sb["entries"] == [("Humans", 2), ("AI", 1)] and sb["speaker"] == "Mathias"
    assert call.scores == {"you": 1, "partner": 1, "ai": 1}  # per-player counts kept for the logs
    assert not call.swap(g)  # card 4 is still playing
    g.skip(202_000.0)
    g.pop_finished()
    assert call.swap(g) and call.scoreboard()["speaker"] == "Anna"
    # CSV columns
    path = Path(tempfile.mkdtemp()) / "v.csv"
    write_voice_rounds(path, recs, VOICE_CSV_COLS + CALL_CSV_COLS)
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    assert [(r["role"], r["drawer"], r["card_no"]) for r in rows][2:4] == [(GUESS, "Anna", "1"), (GUESS, "Anna", "2")]


def test_timestamps_monotonic_across_swap():
    """Frames of the old source that arrive after the swap are dropped; tracker timestamps (int ms, as
    HandTracker uses them) are strictly increasing even when the new source's clock lags."""
    call = CallSession(DRAW, deck=Deck("s", CATS))
    t_start = 100.0
    sent = []

    def feed(t_arrival):
        if not call.accept_frame(t_arrival):
            return False
        sent.append(int(call.frame_time((t_arrival - t_start) * 1000.0)))
        return True

    for i in range(30):  # webcam at 30 fps
        assert feed(t_start + 0.5 + i / 30)
    last_cam = t_start + 0.5 + 29 / 30
    t_swap = last_cam + 0.0001
    assert call.swap(_game(), t_swap)
    assert not feed(last_cam - 0.010)  # screen frame grabbed just before the swap: stale, dropped
    assert not feed(t_swap)            # equal to the swap time: dropped
    # first fresh frame lands in the same millisecond as the last webcam frame: bumped
    assert feed(t_swap + 0.0002)
    for i in range(1, 20):
        feed(t_swap + i / 25)
    assert call.swap(_game(), t_swap + 2.0)
    assert not feed(t_swap + 1.5)  # a webcam frame from before the swap back
    for i in range(1, 10):
        feed(t_swap + 2.0 + i / 30)
    assert all(b > a for a, b in zip(sent, sent[1:])), sent
    # also when the caller's clock goes backwards (defensive)
    n = len(sent)
    sent.append(int(call.frame_time(5.0)))
    assert sent[n] > sent[n - 1]


@_frozen_clock
def test_scoreboard_whitelist_and_render():
    info = dict(state="playing", time_left=12.0, duration=20.0, score_ai=1, score_friend=2, ai_locked=False,
                card_no=7)
    base = ui.render_guesser_view([], info, VOICE_UI, frame_size=FRAME)
    sb = dict(entries=[("Mathias", 1), ("Anna", 2), ("AI", 3)], speaker="Anna")
    a = ui.render_guesser_view([], info, VOICE_UI, frame_size=FRAME, scoreboard=sb)
    assert not np.array_equal(a, base)
    # keys outside the whitelist are ignored (no secret can ride along in the scoreboard dict)
    b = ui.render_guesser_view([], info, VOICE_UI, frame_size=FRAME,
                               scoreboard={**sb, "target": "house", "guesses": [("house", .9)]})
    assert np.array_equal(a, b)
    assert ui.scoreboard_spec(None) is None and ui.scoreboard_spec({**sb, "x": 1}) == ui.scoreboard_spec(sb)
    # different scores -> different image; idle and result states render too
    c = ui.render_guesser_view([], info, VOICE_UI, frame_size=FRAME,
                               scoreboard={**sb, "entries": [("Mathias", 2), ("Anna", 2), ("AI", 3)]})
    assert not np.array_equal(a, c)
    for st in (dict(state="idle", duration=20.0), None,
               dict(info, state="result", result="friend", target="house", ai_history=[])):
        assert ui.render_guesser_view([], st, VOICE_UI, scoreboard=sb).shape == (720, 1280, 3)


def test_voice_set_source_keeps_model_and_drops_old_audio():
    v = VoiceListener(source="loopback", verbose=False)
    opened = []
    v._open_capture = lambda: (opened.append(v.source), setattr(v, "mic_ok", True))[0] is None
    v._model = model = object()  # stands in for the loaded Whisper model
    v._threads = sentinel = [object()]  # stands in for the running VAD/STT workers
    v.mic_ok, v.listening = True, True
    gen0 = v.gen
    v._audio_q.put((0.0, np.zeros(480, np.float32), gen0))
    v._utt_q.put({"gen": gen0})
    assert v.set_source("mic")
    assert v.source == "mic" and opened == ["mic"] and v.gen == gen0 + 1
    assert v._audio_q.empty() and v._utt_q.empty() and v._reset_vad.is_set() and v._reset_noise
    assert v._model is model and v._threads is sentinel and v.listening
    assert v.set_source("mic") and opened == ["mic"]  # same source: no-op
    assert v.set_source("loopback") and opened == ["mic", "loopback"] and v.gen == gen0 + 2
    try:
        v.set_source("radio")
    except ValueError:
        pass
    else:
        raise AssertionError("bad source accepted")
    # stale results are recognisable by gen (play.py: r["gen"] == voice.gen)
    v.results.put({"gen": gen0, "text": "old"})
    assert all(r["gen"] != v.gen for r in v.poll())
    assert isinstance(v.results, queue.Queue)


def test_voice_set_source_failure_reports_and_recovers():
    v = VoiceListener(source="mic", verbose=False)
    ok = {"loopback": False, "mic": True}

    def fake_open():
        v.mic_ok = ok[v.source]
        v.error = None if v.mic_ok else "no loopback device: test"
        return v.mic_ok
    v._open_capture = fake_open
    started = []
    v._start_workers = lambda: started.append(1)
    v.mic_ok = True
    v._threads = [object()]
    assert not v.set_source("loopback") and not v.mic_ok and "loopback" in v.error
    assert v.set_source("mic") and v.mic_ok and v.error is None and not started
    # first source never opened (start() failed): a successful switch starts the workers
    v2 = VoiceListener(source="loopback", verbose=False)
    v2._open_capture = lambda: setattr(v2, "mic_ok", True) is None
    v2._start_workers = lambda: started.append(2)
    assert v2.set_source("mic") and started == [2]


# ------------------------------------------------------------------ auto-flow (--auto-next)
def _end_round(call, g, t, how="skip"):
    """Finish the playing round at t and run play.py flush_rounds' call bookkeeping."""
    if how == "skip":
        g.skip(t)
    else:
        g.tick(t + 1e9)
    recs = [call.record(r) for r in g.pop_finished()]
    call.round_ended(g.t_end, g)
    return recs


def _runner(call, g, t, rng=None, swap_ok=None):
    """run_auto with the pure equivalents of play.py's swap_roles / start_round. Counts the calls."""
    n = dict(swap=0, deal=0)

    def do_swap():
        n["swap"] += 1
        return call.swap(g, t) if swap_ok is None else swap_ok

    def do_deal(auto=True):
        n["deal"] += 1
        call.deal(g, t, rng or random.Random(0), auto=auto)
    return n, do_swap, do_deal


def test_auto_countdown_starts_at_round_end_and_runs_once():
    call = CallSession(DRAW, partner_name="Anna", my_name="Mathias", deck=Deck("s", CATS), auto_next_s=5)
    g = _game()
    g.result_show_ms = max(g.result_show_ms, call.auto_next_ms)  # as play.py does
    call.deal(g, 0.0, random.Random(1))
    assert call.next_at is None and not call.due(1e9, g)  # nothing while playing / before a round ended
    recs = _end_round(call, g, 1000.0)  # `x` skip behaves like a finished round
    assert recs[0]["auto"] is False and recs[0]["outcome"] == "skipped"
    assert call.next_at == 6000.0 and call.counting_down
    assert call.countdown(1000.0) == dict(seconds_left=5, next_drawer_name="Anna", paused=False)
    assert call.countdown(5500.0)["seconds_left"] == 1
    assert not call.due(5999.0, g) and call.due(6000.0, g)
    assert g.public_round_info(5999.0)["state"] == RESULT  # result banner stays for the countdown
    n, do_swap, do_deal = _runner(call, g, 6000.0)
    assert call.run_auto(do_swap, do_deal) == "started"
    assert n == dict(swap=1, deal=1) and call.role == GUESS and g.state == PLAYING and g.card_no == 1
    assert not call.due(1e9, g) and call.next_at is None and call.countdown(7000.0) is None
    assert (call.n_auto_swaps, call.n_auto_rounds, call.n_swaps) == (1, 1, 1)
    # time-up round in role guess -> countdown -> swap back to draw, random target, no card
    recs = _end_round(call, g, 7000.0, how="time_up")
    assert recs[0]["auto"] is True and recs[0]["role"] == GUESS and recs[0]["outcome"] == "time_up"
    assert call.countdown(g.t_end)["next_drawer_name"] == "Mathias"
    assert call.due(g.t_end + 5000.0, g)
    n, do_swap, do_deal = _runner(call, g, g.t_end + 5000.0)
    assert call.run_auto(do_swap, do_deal) == "started" and call.role == DRAW and g.card_no is None
    assert call.stats() == dict(auto_next_s=5.0, auto_rounds=2, auto_swaps=2, pauses=0, auto_fallbacks=0,
                                paused_at_end=False, show_keys_at_end=True)


def test_auto_n_during_countdown_starts_at_once():
    call = CallSession(DRAW, deck=Deck("s", CATS), auto_next_s=5)
    g = _game()
    call.deal(g, 0.0, random.Random(1))
    _end_round(call, g, 1000.0)
    assert call.counting_down
    n, do_swap, do_deal = _runner(call, g, 2000.0)
    # play.py round:new while counting_down: run_auto with start_round(auto=False)
    assert call.run_auto(do_swap, lambda: do_deal(auto=False)) == "started"
    assert n == dict(swap=1, deal=1) and call.role == GUESS and g.state == PLAYING and g.t_start == 2000.0
    assert not call.due(6000.0, g) and not call.due(1e9, g)
    assert call.n_auto_swaps == 1 and call.n_auto_rounds == 0  # swapped by the flow, started by a key
    assert _end_round(call, g, 3000.0)[0]["auto"] is False


def test_auto_r_during_countdown_keeps_the_manual_role():
    for presses, role_after in ((1, GUESS), (2, DRAW)):
        call = CallSession(DRAW, partner_name="Anna", my_name="Mathias", deck=Deck("s", CATS), auto_next_s=5)
        g = _game()
        call.deal(g, 0.0, random.Random(1))
        _end_round(call, g, 1000.0)
        for k in range(presses):  # `r` during the countdown (swap_roles -> call.swap)
            assert call.swap(g, 2000.0 + k)
        assert call.role == role_after and call.next_at == 6000.0  # the countdown keeps running ...
        name = "Anna" if role_after == GUESS else "Mathias"
        assert call.countdown(3000.0)["next_drawer_name"] == name  # ... and no swap is pending any more
        n, do_swap, do_deal = _runner(call, g, 6000.0)
        assert call.due(6000.0, g) and call.run_auto(do_swap, do_deal) == "started"
        assert n == dict(swap=0, deal=1) and call.role == role_after and g.state == PLAYING
        assert call.n_auto_swaps == 0 and call.n_swaps == presses


def test_auto_pause_stops_and_resume_restarts():
    call = CallSession(DRAW, deck=Deck("s", CATS), auto_next_s=5)
    g = _game()
    call.deal(g, 0.0, random.Random(1))
    _end_round(call, g, 1000.0)
    assert call.toggle_pause(3000.0, g) is True  # `p` during the countdown
    assert call.paused and call.next_at is None and call.countdown(3000.0) == dict(paused=True)
    assert not any(call.due(t, g) for t in (6000.0, 1e6, 1e9))
    assert call.toggle_pause(10_000.0, g) is False  # resume: a full new countdown
    assert call.next_at == 15_000.0 and not call.due(14_999.0, g) and call.due(15_000.0, g)
    assert call.countdown(10_000.0)["seconds_left"] == 5
    # paused: n / r still work by hand (manual round in the current role, no auto flag)
    call.toggle_pause(11_000.0, g)
    assert call.swap(g, 11_500.0) and call.role == GUESS
    call.deal(g, 12_000.0)
    assert g.state == PLAYING and call.next_at is None
    # paused while playing: the round end starts no countdown; resume during the round: still none
    assert _end_round(call, g, 13_000.0)[0]["auto"] is False and call.next_at is None
    call.deal(g, 14_000.0)
    assert call.toggle_pause(14_500.0, g) is False and call.next_at is None  # resumed while PLAYING
    _end_round(call, g, 16_000.0)
    assert call.next_at == 21_000.0  # the next round end counts down again
    assert call.n_pauses == 2 and call.stats()["pauses"] == 2


def test_auto_missing_region_pauses_instead_of_looping():
    # no deck: no longer a reason to fail (the deck is optional), the swap into role guess goes through
    call = CallSession(DRAW, auto_next_s=5)
    g = _game()
    call.deal(g, 0.0, random.Random(1))
    _end_round(call, g, 1000.0)
    n, do_swap, do_deal = _runner(call, g, 6000.0)
    assert call.due(6000.0, g) and call.run_auto(do_swap, do_deal) == "started"
    assert n == dict(swap=1, deal=1) and call.role == GUESS and g.state == PLAYING and g.card_no is None
    assert not call.paused and call.n_auto_fallbacks == 0
    # a failed swap (no screen region: play.py swap_roles(auto=True) fails without opening the picker, or
    # any app-side rule): fallback, role kept, paused, no round started, no retry loop
    call = CallSession(DRAW, deck=Deck("s", CATS), auto_next_s=5)
    g = _game()
    call.deal(g, 0.0, random.Random(1))
    _end_round(call, g, 1000.0)
    n, do_swap, do_deal = _runner(call, g, 6000.0, swap_ok=False)
    assert call.due(6000.0, g) and call.run_auto(do_swap, do_deal) == "fallback"
    assert n == dict(swap=1, deal=0) and call.role == DRAW and g.state != PLAYING
    assert call.paused and call.countdown(6000.0) == dict(paused=True) and call.n_auto_fallbacks == 1
    assert not any(call.due(t, g) for t in (6001.0, 1e6, 1e9))  # no retry loop
    assert call.n_pauses == 0  # a fallback is not a `p` press
    # n while paused after a fallback: a manual round in the current role
    call.deal(g, 7000.0, random.Random(2))
    assert g.state == PLAYING and call.role == DRAW


def test_auto_next_zero_behaves_as_before():
    call = CallSession(DRAW, deck=Deck("s", CATS))  # auto_next_s=0 (--auto-next 0)
    g = _game()
    assert not call.auto
    call.deal(g, 0.0, random.Random(1))
    recs = _end_round(call, g, 1000.0)
    assert call.next_at is None and call.countdown(1000.0) is None and not call.due(1e12, g)
    assert call.toggle_pause(2000.0, g) is False and not call.paused
    assert recs[0]["auto"] is False
    assert call.swap(g, 2000.0) and call.role == GUESS  # r by hand
    call.deal(g, 3000.0)
    assert g.card_no == 1
    assert shared_view_args(g, _drawing(), VOICE_UI, 3000.0, call)["countdown"] is None
    assert "p: pause" not in key_bar(DRAW, auto=False) and "p: pause" in key_bar(DRAW)


@_frozen_clock
def test_auto_countdown_does_not_leak_the_next_card():
    """During the countdown into role guess the shared window is pixel-identical for two decks whose
    next card holds different words; the card is dealt only when the round starts."""
    sa, sb = _two_seeds_different_first_card()
    d = _drawing()
    imgs, decks, games, calls = [], [], [], []
    for seed in (sa, sb):
        deck = Deck(seed, CATS)
        call = CallSession(DRAW, partner_name="Anna", my_name="Mathias", deck=deck, auto_next_s=5)
        g = _game()
        g.result_show_ms = call.auto_next_ms
        call.deal(g, 0.0, random.Random(7))  # role draw: same random word for both
        g.update(500.0, [(g.target, 0.3)], 40)
        _end_round(call, g, 1000.0)
        a = shared_view_args(g, d, VOICE_UI, 3200.0, call)
        assert set(a["countdown"]) <= {"seconds_left", "next_drawer_name", "paused"}
        assert a["countdown"] == dict(seconds_left=3, next_drawer_name="Anna", paused=False)
        assert deck.dealt == 0 and g.card_no is None and a["public_info"]["card_no"] is None
        img = ui.GuesserView().render(**a, size=(1280, 720), frame_size=FRAME).copy()
        assert np.array_equal(img, ui.render_guesser_view(**a, size=(1280, 720), frame_size=FRAME))
        imgs.append(img)
        # the countdown is shown (the image differs without it)
        assert not np.array_equal(img, ui.render_guesser_view(**{**a, "countdown": None}, size=(1280, 720),
                                                             frame_size=FRAME))
        decks.append(deck), games.append(g), calls.append(call)
    assert np.array_equal(imgs[0], imgs[1]), "the countdown depends on the next card"
    # extra keys in the countdown dict are ignored by the renderer
    a = shared_view_args(games[0], d, VOICE_UI, 3200.0, calls[0])
    leaky = {**a, "countdown": {**a["countdown"], "target": "house", "card_no": 1}}
    assert np.array_equal(imgs[0], ui.render_guesser_view(**leaky, size=(1280, 720), frame_size=FRAME))
    for call, g in zip(calls, games):
        n, do_swap, do_deal = _runner(call, g, 6000.0)
        call.run_auto(do_swap, do_deal)
    assert [dk.dealt for dk in decks] == [1, 1] and games[0].target != games[1].target
    # the new round in role guess: still identical (card number only)
    out = [ui.render_guesser_view(**shared_view_args(g, d, VOICE_UI, 6500.0, c), size=(1280, 720),
                                  frame_size=FRAME) for g, c in zip(games, calls)]
    assert np.array_equal(out[0], out[1])


@_frozen_clock
def test_key_bar_by_role_and_h_hides_it():
    assert all(KEY_ACTIONS[ord(k)] == a for k, a, _, _ in KEY_BAR)
    assert KEY_ACTIONS[ord("p")] == "call:pause" and KEY_ACTIONS[ord("h")] == "call:keys"
    draw, guess = key_bar(DRAW), key_bar(GUESS)
    assert draw == ["n: new round", "x: skip", "y: guessed it", "r: swap roles", "p: pause", "u: undo",
                    "c: clear", "w: camera", "h: hide keys", "q: quit"], draw
    assert guess == ["n: new round", "x: skip", "y: guessed it", "r: swap roles", "p: pause", "h: hide keys",
                     "q: quit"], guess
    call = CallSession(DRAW, deck=Deck("s", CATS), auto_next_s=5)
    g, d = _game(), _drawing()
    a_draw = shared_view_args(g, d, VOICE_UI, 0.0, call)
    assert a_draw["keys"] == draw
    call.swap(g)
    a_guess = shared_view_args(g, d, VOICE_UI, 0.0, call)
    assert a_guess["keys"] == guess
    r = lambda a: ui.render_guesser_view(**a, size=(1280, 720), frame_size=FRAME)
    assert not np.array_equal(r(a_draw), r(a_guess))
    assert call.toggle_keys() is False  # `h`
    a_hidden = shared_view_args(g, d, VOICE_UI, 0.0, call)
    assert a_hidden["keys"] is None and not np.array_equal(r(a_hidden), r(a_guess))
    assert np.array_equal(r(a_hidden), r({**a_guess, "keys": None}))
    assert call.toggle_keys() is True and shared_view_args(g, d, VOICE_UI, 0.0, call)["keys"] == guess
    # whitelist: strings only, capped
    assert ui.keys_spec(None) is None and ui.keys_spec([]) is None
    assert ui.keys_spec(["x" * 40, 5]) == ("x" * 24, "5") and len(ui.keys_spec(["k"] * 30)) == 14
    # two-screen mode (no call): no key bar, no countdown
    assert shared_view_args(g, d, VOICE_UI, 0.0)["keys"] is None


def test_auto_csv_column():
    call = CallSession(DRAW, deck=Deck("s", CATS), auto_next_s=5)
    g = _game()
    recs = []
    call.deal(g, 0.0, random.Random(1))
    recs += _end_round(call, g, 1000.0)
    n, do_swap, do_deal = _runner(call, g, 6000.0)
    call.run_auto(do_swap, do_deal)
    recs += _end_round(call, g, 7000.0)
    path = Path(tempfile.mkdtemp()) / "v.csv"
    write_voice_rounds(path, recs, VOICE_CSV_COLS + CALL_CSV_COLS)
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    assert "auto" in CALL_CSV_COLS and [r["auto"] for r in rows] == ["false", "true"]
    assert [r["role"] for r in rows] == [DRAW, GUESS]


def test_letterbox_and_overlap():
    out = letterbox(np.full((1080, 1920, 3), 50, np.uint8), 1280, 720)
    assert out.shape == (720, 1280, 3) and out[360, 640, 0] == 50
    out = letterbox(np.full((600, 400, 3), 50, np.uint8), 1280, 720)
    assert out[360, 640, 0] == 50 and out[360, 5, 0] == 0
    assert rects_overlap((0, 0, 100, 100), (50, 50, 100, 100))
    assert not rects_overlap((0, 0, 100, 100), (100, 0, 50, 50))
    assert not rects_overlap((0, 0, 100, 100), (0, 100, 50, 50))


# ------------------------------------------------------------------ --ui game: game_view_args (GameView inputs)
def _game_round(seed, live_names, wrong, call_role=GUESS):
    """A --ui game call round in progress: Match intro -> deal -> live AI guesses (secret) + one SAID wrong
    word and one wrong human guess (public, the same in both rounds)."""
    from airdraw.game.match import Match
    from airdraw.game.session_ui import GameFlow, human_entry
    call = CallSession(call_role, partner_name="Anna", my_name="Mathias", deck=Deck(seed, CATS), auto_next_s=5)
    g, m = _game(), Match(first_to=5)
    flow = GameFlow(g, m, call=call)
    assert flow.request(0.0) == "intro"
    call.deal(g, 3000.0)
    flow.started(3000.0)
    g.update(3500.0, [(g.target, 0.45), (live_names[0], 0.3)], 40)
    for t in (3600.0, 3700.0, 3800.0):
        g.update(t, [(wrong, 0.6), (g.target, 0.2)], 40)
    g.update(4500.0, [(live_names[1], 0.3), (g.target, 0.25)], 40)
    assert g.state == PLAYING and [e["label"] for e in g.ai_said] == [wrong]
    log = [human_entry("is it a bird", 1200.0, False)]
    return call, g, m, log


def test_game_view_args_hides_secret_across_decks():
    """--ui game role guess: two decks whose card 1 holds different words, different live AI guesses ->
    identical GameView inputs (minus nothing) and pixel-identical game frames while PLAYING."""
    from airdraw.game.match import PUBLIC_KEYS
    from airdraw.ui.game_view import GameView
    from play import GAME_VIEW_KEYS, game_view_args
    sa, sb = _two_seeds_different_first_card()
    ta, tb = card_target(sa, CATS, 1), card_target(sb, CATS, 1)
    wrong = next(c for c in CATS if c not in (ta, tb, "cat", "dog", "tree", "fish"))
    d = _drawing()
    rng = np.random.default_rng(1)
    cam = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
    tile = rng.integers(0, 256, (360, 480, 3), dtype=np.uint8)
    frames, seen = [], []
    for seed, live in ((sa, ("cat", "dog")), (sb, ("tree", "fish"))):
        call, g, m, log = _game_round(seed, live, wrong)
        g.score_friend, call.scores["you"] = 7, 7  # session totals: never on screen (the match score is)
        a = game_view_args(g, m, d, VOICE_UI, log, 5000.0, call)
        assert set(a) == set(GAME_VIEW_KEYS), sorted(a)
        assert set(a["match"]) == set(PUBLIC_KEYS)
        assert a["public_info"]["score_humans"] == a["public_info"]["score_friend"] == m.score_humans == 0
        assert a["public_info"]["score_ai"] == 0 and g.score_friend == 7  # Game itself is untouched
        assert "target" not in a["public_info"] and "ai_history" not in a["public_info"]
        assert a["human_said"] == [{"text": "is it a bird", "t_ms": 1200.0, "correct": False}]
        assert a["people"] == dict(drawer="Anna", guesser="Mathias") and a["say_threshold"] == 0.5
        assert a["keys"] == key_bar(GUESS, ui="game") and a["countdown"] is None
        values = [v for v in _walk({k: v for k, v in a.items() if k != "strokes"}) if isinstance(v, str)]
        for secret in (g.target, *live):
            assert secret not in values, (secret, values)
        seen.append(a)
        frames.append(GameView().render(**a, now_ms=5000.0, size=(1280, 720), frame_size=FRAME, camera=cam,
                                        guesser_cam=tile).copy())
    assert np.array_equal(frames[0], frames[1]), "the game window depends on the secret word / AI guesses"
    # the card number IS shown; the public said word IS shown
    gv = lambda a: GameView().render(**a, now_ms=5000.0, size=(1280, 720), frame_size=FRAME, camera=cam,
                                     guesser_cam=tile)
    assert not np.array_equal(frames[0], gv({**seen[0], "public_info": {**seen[0]["public_info"], "card_no": 2}}))
    assert not np.array_equal(frames[0], gv({**seen[0], "public_info": {**seen[0]["public_info"], "ai_said": []}}))
    # a correct human entry is never passed while PLAYING (its text could hold the word)
    from airdraw.game.session_ui import human_entry
    call, g, m, log = _game_round(sa, ("cat", "dog"), wrong)
    log.append(human_entry(f"it's a {g.target}", 4800.0, True))
    a = game_view_args(g, m, d, VOICE_UI, log, 5000.0, call)
    assert all(not e["correct"] for e in a["human_said"]) and g.target not in repr(a["human_said"])
    # after the round the word may be revealed (the view changes)
    g.skip(6000.0)
    for r in g.pop_finished():
        call.record(r)
        m.round_finished(r, 6000.0)
    r1 = GameView().render(**game_view_args(g, m, d, VOICE_UI, log, 6000.0, call), now_ms=6000.0,
                           size=(1280, 720), frame_size=FRAME, camera=cam)
    assert not np.array_equal(r1, frames[0])


def test_game_view_args_countdown_and_role_draw():
    """Role draw (partner guesses): random word, no card; the countdown whitelist reaches the view."""
    from play import game_view_args
    call, g, m, log = _game_round("s", ("cat", "dog"), next(c for c in CATS), call_role=DRAW)
    a = game_view_args(g, m, _drawing(), None, [], 5000.0, call)
    assert a["people"] == dict(drawer="Mathias", guesser="Anna") and a["public_info"]["card_no"] is None
    assert a["voice_ui"] is None and a["keys"] == key_bar(DRAW, ui="game")
    g.skip(6000.0)
    for r in g.pop_finished():
        call.record(r)
        call.round_ended(g.t_end, g)
        m.round_finished(r, 6000.0)
    a = game_view_args(g, m, _drawing(), None, [], 7000.0, call)
    assert a["countdown"] == dict(seconds_left=4, next_drawer_name="Anna", paused=False)
    call.toggle_keys()
    assert game_view_args(g, m, _drawing(), None, [], 7000.0, call)["keys"] is None


# ------------------------------------------------------------------ --ui game: two call windows (shared + host)
def _intro_game_round(role, seed=None, rng_seed=5):
    """A --ui game call round driven like play.py: Match intro (word NOT dealt yet), then the deal + PLAYING."""
    from airdraw.game.match import Match
    from airdraw.game.session_ui import GameFlow
    call = CallSession(role, partner_name="Anna", my_name="Mathias",
                       deck=Deck(seed, CATS) if seed is not None else None, auto_next_s=5)
    g, m = _game(), Match(first_to=5)
    flow = GameFlow(g, m, call=call)
    return call, g, m, flow


def test_call_word_args_round_active():
    from play import call_word_args
    call, g, m, flow = _intro_game_round(GUESS)
    a = call_word_args(g, call, m)
    assert a == dict(target=None, card_no=None, role=GUESS, round_active=False, drawer_name="Anna")  # title, IDLE
    assert flow.request(0.0) == "intro"
    a = call_word_args(g, call, m)
    assert a["round_active"] is True and a["target"] is None  # intro: active, the word is not dealt yet
    call.deal(g, 3000.0, random.Random(1))
    flow.started(3000.0)
    a = call_word_args(g, call, m)
    assert g.state == PLAYING and a["round_active"] is True and a["target"] == g.target and a["card_no"] is None
    g.skip(4000.0)
    for r in g.pop_finished():
        call.record(r)
        m.round_finished(r, 4000.0)
    a = call_word_args(g, call, m)
    assert a["round_active"] is False and a["target"] is None  # result: the scene reveals it to both anyway
    g.tick(1e9)  # RESULT -> IDLE
    assert call_word_args(g, call, m)["round_active"] is False
    # the next intro: game.target still holds the OLD word, which must not reach any strip
    old = g.target
    assert flow.request(1e9 + 1) == "intro" and g.target == old
    a = call_word_args(g, call, m)
    assert a["round_active"] is True and a["target"] is None and old not in repr(a)
    # role draw: the host's name is the drawer's; a deck adds the card number in role guess
    call_d, gd, md, fd = _intro_game_round(DRAW)
    assert call_word_args(gd, call_d, md)["drawer_name"] == "Mathias"
    call_k, gk, mk, fk = _intro_game_round(GUESS, seed="s")
    fk.request(0.0)
    call_k.deal(gk, 3000.0)
    assert call_word_args(gk, call_k, mk)["card_no"] == 1
    # without a Match (defensive): PLAYING alone decides
    assert call_word_args(gk, call_k)["round_active"] is True


def test_call_views_route_word_to_drawer_window_only():
    """Composing with call_word_args while PLAYING: role guess -> the HOST image is pixel-identical for two
    different words (the shared one differs); role draw -> the SHARED image is identical (the host one
    differs). Same GameView frame for both rounds (game_view_args never carries the word)."""
    from airdraw.game.session_ui import STRIP_H, CallViews, compose_call_views
    from airdraw.ui.game_view import GameView
    from play import call_word_args, game_view_args
    d = _drawing()
    cam = np.random.default_rng(2).integers(0, 256, (480, 640, 3), dtype=np.uint8)
    for role in (GUESS, DRAW):
        outs, targets = [], []
        for rs in range(50):  # two rounds with different random words
            call, g, m, flow = _intro_game_round(role)
            flow.request(0.0)
            call.deal(g, 3000.0, random.Random(rs))
            flow.started(3000.0)
            if targets and g.target == targets[0]:
                continue
            frame = GameView().render(**game_view_args(g, m, d, None, [], 4000.0, call), now_ms=4000.0,
                                      size=(640, 360), frame_size=FRAME, camera=cam).copy()
            words = call_word_args(g, call, m)
            assert words["round_active"] and words["target"] == g.target
            s, h = CallViews().compose(frame, **words)
            assert s.shape == h.shape == (360 + STRIP_H, 640, 3)
            s2, h2 = compose_call_views(frame, **words)
            assert np.array_equal(s, s2) and np.array_equal(h, h2)
            outs.append((frame, s.copy(), h.copy()))
            targets.append(g.target)
            if len(outs) == 2:
                break
        assert len(outs) == 2 and targets[0] != targets[1]
        (f0, s0, h0), (f1, s1, h1) = outs
        assert np.array_equal(f0, f1), "the GameView frame depends on the word"
        if role == GUESS:
            assert np.array_equal(h0, h1), "role guess: the host window depends on her word"
            assert not np.array_equal(s0, s1)  # the shared window shows it to her
        else:
            assert np.array_equal(s0, s1), "role draw: the shared window depends on the host's word"
            assert not np.array_equal(h0, h1)


def test_needs_deck_only_for_classic_role_guess():
    from play import needs_deck
    assert not needs_deck(GUESS, False, "game") and not needs_deck(DRAW, False, "classic")
    assert needs_deck(GUESS, False, "classic") and not needs_deck(GUESS, True, "classic")
    # swap into role guess without a deck (game UI): CallSession accepts it, play.py's rule does too
    call = CallSession(DRAW, auto_next_s=5)
    assert call.can_swap_to(GUESS) and not needs_deck(GUESS, call.deck is not None, "game")
    assert call.swap(_game()) and call.role == GUESS
    # classic: the auto swap fails -> run_auto pauses (existing fallback path)
    call = CallSession(DRAW, auto_next_s=5)
    g = _game()
    call.deal(g, 0.0, random.Random(1))
    _end_round(call, g, 1000.0)
    ok = lambda: (not needs_deck(GUESS, call.deck is not None, "classic")) and call.swap(g, 6000.0)
    assert call.run_auto(ok, lambda: call.deal(g, 6000.0)) == "fallback"
    assert call.role == DRAW and call.paused and g.state != PLAYING


def _argparse_error(argv):
    """play.main()'s argparse error text for argv (all these fail before any device / window is opened)."""
    import contextlib
    import io
    import play
    old, err = sys.argv, io.StringIO()
    sys.argv = ["play.py", *argv]
    try:
        with contextlib.redirect_stderr(err):
            play.main()
    except SystemExit as e:
        assert e.code == 2, e.code
        return err.getvalue()
    finally:
        sys.argv = old
    raise AssertionError(f"{argv} did not fail")


def test_call_role_guess_deck_rule_in_argparse():
    # classic: --role guess without --deck is refused
    msg = _argparse_error(["--call", "--role", "guess", "--ui", "classic"])
    assert "--deck" in msg, msg
    # game UI (default): the deck check passes; the run fails only on the NEXT check (--players)
    msg = _argparse_error(["--call", "--role", "guess", "--players", "A,B"])
    assert "--players" in msg and "needs --deck" not in msg, msg
    msg = _argparse_error(["--call", "--role", "guess", "--ui", "game", "--players", "A,B"])
    assert "--players" in msg and "needs --deck" not in msg, msg
    # --share-cover: game UI + --call only
    assert "--share-cover" in _argparse_error(["--share-cover", "off"])
    assert "--share-cover" in _argparse_error(["--call", "--ui", "classic", "--deck", "s", "--share-cover", "on"])
    assert "invalid choice" in _argparse_error(["--call", "--share-cover", "maybe"])


def test_call_window_layout():
    from play import call_window_layout
    mon = dict(x=0, y=0, w=1920, h=1080)
    size = (1280, 784)
    c = call_window_layout(mon, size, cover=True)
    assert c["layout"] == "cover" and c["shared"] == c["host"] == (1920 - 1280 - 30, 40)
    o = call_window_layout(mon, size, cover=False)
    assert o["shared"] == c["shared"] and o["layout"] == "overlap" and o["host"] == (30, 40)
    small = (800, 514)
    s = call_window_layout(mon, small, cover=False)
    assert s["layout"] == "side" and s["host"][0] + 800 <= s["shared"][0] and s["host"][1] == s["shared"][1]
    tall = dict(x=0, y=0, w=1920, h=1600)
    st = call_window_layout(tall, (1280, 704), cover=False)
    assert st["layout"] == "stack" and st["host"][0] == st["shared"][0] and st["host"][1] >= 40 + 704 + 40
    big = dict(x=-3000, y=0, w=3000, h=1440)  # a monitor left of the origin: positions stay on it
    sb = call_window_layout(big, size, cover=False)
    assert sb["layout"] == "side" and sb["host"][0] >= -3000 and sb["shared"][0] + 1280 <= 0


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"OK: {len(tests)} tests passed")
