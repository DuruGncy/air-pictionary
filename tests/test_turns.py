"""Plain-assert tests for airdraw/game/turns.py. Run: .venv\\Scripts\\python.exe tests\\test_turns.py (or pytest)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airdraw.game.turns import Turns  # noqa: E402


def test_defaults_and_rotation():
    t = Turns()
    assert t.players == ["Player 1", "Player 2"]
    assert (t.drawer, t.guesser, t.index, t.n_turns) == ("Player 1", "Player 2", 0, 0)
    assert t.advance() == "Player 2" and t.guesser == "Player 1" and t.index == 1 and t.n_turns == 1
    assert t.advance() == "Player 1" and t.guesser == "Player 2" and t.index == 0 and t.n_turns == 2
    drawers = []
    for _ in range(6):
        drawers.append(t.drawer)
        t.advance()
    assert drawers == ["Player 1", "Player 2"] * 3  # always alternates


def test_three_players():
    t = Turns(["Ann", "Bob", "Cy"])
    seq = []
    for _ in range(4):
        seq.append((t.drawer, t.guesser))
        t.advance()
    assert seq == [("Ann", "Bob"), ("Bob", "Cy"), ("Cy", "Ann"), ("Ann", "Bob")]
    assert t.n_turns == 4


def test_names_validated_and_stripped():
    assert Turns(["  Ann ", "", "  ", "Bob"]).players == ["Ann", "Bob"]
    for bad in ([], ["Ann"], ["Ann", " "], None, ("", "")):
        try:
            Turns(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad!r}")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(tests)} tests passed")
