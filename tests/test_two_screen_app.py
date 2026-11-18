"""Plain-assert tests for the --two-screen helpers in play.py (no camera, no windows).

Run: .venv\\Scripts\\python.exe tests\\test_two_screen_app.py (or pytest).
"""
import csv
import random
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from airdraw.categories import read_categories  # noqa: E402
from airdraw.game.rounds import Game  # noqa: E402
from airdraw.game.turns import Turns  # noqa: E402
from airdraw.tracking.drawing import Drawing  # noqa: E402
from airdraw.ui.dashboard import GuesserView, render_guesser_view  # noqa: E402
from play import (CALL_EXTRA_COLS, GUESSER_VOICE_KEYS, ROUND_CSV_COLS, VOICE_CSV_COLS, _csv_cell,  # noqa: E402
                  guesser_voice, parse_size, shared_view_args, side_by_side, team_scoreboard,
                  write_voice_rounds)

CATS = read_categories()


def _playing_game():
    g = Game(CATS, duration_ms=20000, threshold=0.5, lock_frames=3)
    g.start(0.0, random.Random(1))
    return g


def test_guesser_voice_whitelist_and_target_filter():
    g = _playing_game()
    wrong = next(c for c in CATS if c != g.target)
    ui = dict(enabled=True, status="ready", listening=True, level=0.1, speaking=False, last_text="a cat",
              last_match=wrong, last_correct=False, stt_ms=120.0, debug_target=g.target)
    v = guesser_voice(ui, g)
    assert set(v) == set(GUESSER_VOICE_KEYS), v
    assert g.target not in v.values()
    assert v["last_match"] == wrong
    # Defensive: target as match while still PLAYING is dropped.
    v = guesser_voice({**ui, "last_match": g.target, "last_correct": True}, g)
    assert v["last_match"] is None and v["last_correct"] is False
    assert guesser_voice(None, g) is None


def test_guesser_view_inputs_hide_target_while_playing():
    g = _playing_game()
    g.update(1000.0, [(g.target, 0.3), ("x", 0.2)], 10)
    info = g.public_round_info(1500.0)
    assert "target" not in info and g.target not in [v for v in info.values() if isinstance(v, str)]
    img = render_guesser_view([], info, guesser_voice(None, g), size=(640, 360), frame_size=(640, 480))
    assert img.shape == (360, 640, 3)


def test_side_by_side_constant_size():
    a = np.zeros((600, 1100, 3), np.uint8)
    out = {side_by_side(a, np.zeros((1080, 1920, 3), np.uint8)).shape for _ in range(3)}
    assert len(out) == 1
    h, w, _ = out.pop()
    assert h == 720 and w % 2 == 0 and w == 1320 + 1280, (h, w)


def test_side_by_side_fixed_width_for_any_guesser_size():
    a = np.zeros((600, 1100, 3), np.uint8)
    shapes = {side_by_side(a, np.full((h, w, 3), 90, np.uint8)).shape
              for w, h in ((1920, 1080), (960, 540), (1280, 1024), (800, 1200), (1, 1))}
    assert len(shapes) == 1, shapes
    out = side_by_side(a, np.full((1200, 800, 3), 90, np.uint8))  # tall guesser: letterboxed, centred
    assert out[:, -1280:].shape[:2] == (720, 1280) and out[360, -640, 0] == 90 and out[360, -1279, 0] == 0


def test_parse_size():
    assert parse_size("1920x1080") == (1920, 1080)
    for bad in ("1920", "0x10", "axb"):
        try:
            parse_size(bad)
        except Exception:
            continue
        raise AssertionError(bad)


def _untimed_game():
    g = Game(CATS, threshold=0.5, lock_frames=3)  # default: untimed
    g.start(0.0, random.Random(2))
    return g


def test_csv_columns_appended_in_order():
    old = ["target", "outcome", "duration_ms", "t_first_correct_ms", "t_lock_ms", "frac_points_first_correct",
           "n_points", "top1_final", "p_top1_final", "ai_history"]
    assert ROUND_CSV_COLS == old + ["drawer", "guesser", "timed", "threshold", "lock_frames",
                                    "ai_said"], ROUND_CSV_COLS
    assert VOICE_CSV_COLS[:len(ROUND_CSV_COLS)] == ROUND_CSV_COLS
    # call mode: drawer / guesser are not appended twice
    assert CALL_EXTRA_COLS == ["role", "card_no", "auto"]
    cols = VOICE_CSV_COLS + CALL_EXTRA_COLS
    assert len(cols) == len(set(cols))


def test_untimed_two_screen_scoreboard_and_render():
    g, turns = _untimed_game(), Turns(["Anna", "Ben"])
    assert team_scoreboard(None, turns) is None and team_scoreboard(g, None) is None
    g.update(1000.0, [(g.target, 0.3)], 10)
    d = Drawing()
    d.pen_down(((0, 0, 255), 4))
    for i in range(5):
        d.add_point(100 + 10 * i, 100, 1000.0 + i)
    a = shared_view_args(g, d, None, 4000.0, turns=turns)
    sb = a["scoreboard"]
    assert sb == dict(entries=[("Humans", 0), ("AI", 0)], speaker="Ben"), sb
    assert a["public_info"]["timed"] is False and a["public_info"]["time_left"] is None
    assert g.target not in repr(sb) and "target" not in a["public_info"]
    assert a["countdown"] is None and a["keys"] is None
    img = render_guesser_view(**a, size=(640, 360), frame_size=(640, 480))
    assert img.shape == (360, 640, 3)
    img2 = GuesserView().render(**a, size=(640, 360), frame_size=(640, 480))
    assert np.array_equal(img, img2)
    g.friend_guessed(5000.0)  # humans score; the RESULT view renders too
    a = shared_view_args(g, d, None, 5100.0, turns=turns)
    assert a["scoreboard"]["entries"] == [("Humans", 1), ("AI", 0)]
    assert render_guesser_view(**a, size=(640, 360), frame_size=(640, 480)).shape == (360, 640, 3)
    # no turns (e.g. tests / --no-classifier): no scoreboard, as before
    assert shared_view_args(g, d, None, 5100.0)["scoreboard"] is None


def test_csv_drawer_guesser_timed():
    g, turns = _untimed_game(), Turns(["Anna", "Ben"])
    g.skip(3000.0)
    for r in g.pop_finished():  # what flush_rounds does in local / two-screen mode
        r.update(drawer=turns.drawer, guesser=turns.guesser)
    turns.advance()
    g.start(4000.0, random.Random(3))
    g.friend_guessed(9000.0)
    for r in g.pop_finished():
        r.update(drawer=turns.drawer, guesser=turns.guesser)
    rows = [[_csv_cell(r, c) for c in ROUND_CSV_COLS] for r in g.rounds]
    i = ROUND_CSV_COLS.index
    assert [(row[i("outcome")], row[i("drawer")], row[i("guesser")], row[i("timed")]) for row in rows] == [
        ("skipped", "Anna", "Ben", "false"), ("friend", "Ben", "Anna", "false")], rows
    timed = _playing_game()
    timed.tick(20000.0)
    assert _csv_cell(timed.rounds[-1], "timed") == "true" and _csv_cell(timed.rounds[-1], "drawer") == ""


def test_csv_ai_history_column():
    assert "ai_history" in ROUND_CSV_COLS and "ai_history" in VOICE_CSV_COLS
    g = _playing_game()
    other = next(c for c in CATS if c != g.target)
    g.update(1200.0, [(other, 0.4)], 5)
    for t in (3400.0, 3500.0, 3600.0):
        g.update(t, [(g.target, 0.9)], 9)
    r = g.rounds[-1]
    assert r["outcome"] == "ai"
    assert _csv_cell(r, "ai_history") == f"{other}@1.2s>{g.target}@3.4s"
    assert _csv_cell(r, "t_first_correct_ms") == "3400.0000" and _csv_cell({"x": None}, "x") == ""
    path = Path(tempfile.mkdtemp()) / "v.csv"
    write_voice_rounds(path, g.rounds)
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    assert rows[0]["ai_history"] == f"{other}@1.2s>{g.target}@3.4s", rows[0]
    # the AI said only the target (other was below the threshold), at the 3rd qualifying frame
    assert rows[0]["ai_said"] == f"{g.target}@3.6s" == _csv_cell(r, "ai_said")
    assert rows[0]["threshold"] == "0.5000" and rows[0]["lock_frames"] == "3"


def test_csv_ai_said_wrong_then_right():
    g = _playing_game()
    other = next(c for c in CATS if c != g.target)
    for t in (1000.0, 1100.0, 1200.0, 1300.0):   # wrong word said once (at 1.2 s), not repeated
        g.update(t, [(other, 0.97)], 5)
    for t in (2000.0, 2100.0, 2200.0):
        g.update(t, [(g.target, 0.96)], 9)
    r = g.rounds[-1]
    assert r["outcome"] == "ai" and [e["correct"] for e in r["ai_said"]] == [False, True]
    assert _csv_cell(r, "ai_said") == f"{other}@1.2s>{g.target}@2.2s"
    assert _csv_cell({"ai_said": None}, "ai_said") == ""


def test_game_view_local_two_targets_identical_frames():
    """--ui game local / --two-screen: two rounds with different random words and different live AI guesses
    give identical GameView inputs (names from Turns, match scores) and identical frames while PLAYING."""
    from airdraw.game.match import Match
    from airdraw.game.session_ui import GameFlow
    from airdraw.ui.game_view import GameView
    from play import GAME_VIEW_KEYS, game_view_args, key_bar
    d = Drawing()
    d.pen_down(((0, 0, 255), 4))
    for i in range(20):
        d.add_point(100 + 10 * i, 120 + 3 * i, 1000.0 + i)
    cam = np.random.default_rng(3).integers(0, 256, (480, 640, 3), dtype=np.uint8)
    frames, targets = [], []
    for seed in range(50):  # two seeds that deal different words
        g = Game(CATS, threshold=0.95, lock_frames=3)
        m = Match(first_to=3)
        turns = Turns(["Anna", "Ben"])
        flow = GameFlow(g, m, turns=turns)
        flow.request(0.0)
        g.start(3000.0, random.Random(seed))
        flow.started(3000.0)
        if targets and g.target == targets[0]:
            continue
        live = [c for c in CATS if c != g.target][seed % 5]
        g.update(3500.0, [(live, 0.5), (g.target, 0.3)], 20)
        a = game_view_args(g, m, d, None, [], 4000.0, turns=turns)
        assert set(a) == set(GAME_VIEW_KEYS)
        assert a["people"] == dict(drawer="Anna", guesser="Ben") and a["countdown"] is None
        assert a["keys"] == key_bar("local", auto=False, ui="game")
        assert g.target not in repr({k: v for k, v in a.items() if k != "strokes"}) and live not in repr(a)
        frames.append(GameView().render(**a, now_ms=4000.0, size=(960, 540), frame_size=(640, 480),
                                        camera=cam).copy())
        targets.append(g.target)
        if len(frames) == 2:
            break
    assert len(frames) == 2 and targets[0] != targets[1]
    assert np.array_equal(frames[0], frames[1])
    assert game_view_args(g, m, d, None, [], 4000.0, turns=turns, show_keys=False)["keys"] is None


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"OK: {len(tests)} tests passed")
