"""AI level switching with FAKE classifiers: airdraw/game/difficulty.py LevelSet + play.py load_levels /
switch_level_action / load_auto (key `l`). No torch, no model files.

Run: .venv\\Scripts\\python.exe -m pytest tests/test_level_switch.py -q
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airdraw.game import difficulty as D  # noqa: E402
from airdraw.game.rounds import PLAYING, RESULT, Game  # noqa: E402

NAMES = ["cat", "dog", "sun", "house"]
# A made-up table with DIFFERENT per-level thresholds: the real table uses 0.95 x 3 everywhere, but the
# per-level mechanism stays supported and is tested against this one (monkeypatched into D.LEVELS).
FAKE_LEVELS = {
    "easy":   dict(model="cnn_28_easy",   threshold=0.30, lock_frames=3, say_delay_ms=0.0),
    "normal": dict(model="cnn_28_normal", threshold=0.60, lock_frames=3, say_delay_ms=0.0),
    "hard":   dict(model="cnn_28_aug",    threshold=0.95, lock_frames=3, say_delay_ms=0.0),
}


class Fake:
    """Stands in for LiveClassifier: class_names, arch, timer, classify."""

    def __init__(self, tag, names=NAMES, arch="DoodleCNN", timer="T"):
        self.tag, self.class_names, self.arch, self.timer = tag, list(names), arch, timer
        self.calls, self.timers_seen, self.last_probs = 0, [], "stale"

    def classify(self, strokes):
        self.calls += 1
        self.timers_seen.append(self.timer)
        return [(self.class_names[0], 0.99)]


def _set(avail=("easy", "normal", "hard"), start="normal", **kw):
    return D.LevelSet({n: Fake(n) for n in avail}, start, **kw)


def test_switch_changes_active_classifier_and_game_level():
    lv = _set()
    g = Game(NAMES, difficulty="normal", model=lv.model)
    assert lv.active == "normal" and lv.classifier.tag == "normal" and lv.model == "cnn_28_normal"
    assert lv.switch(g) == "hard"
    assert lv.classifier.tag == "hard" and g.difficulty == "hard" and g.model == "cnn_28_aug"
    assert (g.threshold, g.lock_frames, g.say_delay_ms) == (0.95, 3, 0.0)
    assert lv.switch(g) == "easy" and lv.classifier.tag == "easy" and g.model == "cnn_28_easy"
    assert (g.threshold, g.lock_frames, g.say_delay_ms) == (0.95, 3, 0.0)  # the real table: same rule
    assert lv.switch(g, "normal") == "normal" and g.difficulty == "normal"
    assert g.threshold == 0.95


def test_switch_applies_each_levels_own_threshold_and_it_rules_the_say(monkeypatch):
    """With a table of per-level thresholds (made up), the new level's threshold reaches the Game and decides
    the say; the game window follows it live."""
    import play
    monkeypatch.setattr(D, "LEVELS", FAKE_LEVELS)
    lv = _set(start="hard")
    g = Game(NAMES, difficulty="hard", threshold=0.95, lock_frames=3, model=lv.model)
    p = (D.LEVELS["easy"]["threshold"] + D.LEVELS["normal"]["threshold"]) / 2  # between easy and normal
    seen = {}
    for want in ("easy", "normal", "hard"):
        if lv.active != want:
            assert lv.switch(g, want) == want
        assert g.threshold == D.LEVELS[want]["threshold"]

        class _M:  # minimal stand-ins for game_view_args
            def display_strokes(self):
                return []
        seen[want] = play.game_view_args(g, None, _M(), None, [], 0.0)["say_threshold"]
        g.start(0.0, target="cat")
        for i, t in enumerate((100.0, 200.0, 300.0)):
            g.update(t, [("cat", p), ("dog", 0.01)], 5 + i)
        said = [e["label"] for e in g.ai_said]
        assert (said == ["cat"]) == (want == "easy"), (want, said)
        if g.state == PLAYING:
            g.skip(400.0)
    assert seen == {n: D.LEVELS[n]["threshold"] for n in ("easy", "normal", "hard")}


def test_missing_levels_are_skipped():
    lv = _set(avail=("easy", "hard"), start="hard")
    assert lv.available == ("easy", "hard") and lv.unavailable == ("normal",)
    g = Game(NAMES, difficulty="hard")
    assert lv.switch(g) == "easy" and lv.switch(g) == "hard"
    assert lv.switch(g, "normal") is None and lv.active == "hard" and g.difficulty == "hard"
    only = _set(avail=("hard",), start="hard")
    assert only.next_level() is None and only.switch(g) is None
    try:
        _set(avail=("hard",), start="easy")
        raise AssertionError("a starting level without a classifier was accepted")
    except ValueError:
        pass


def test_mismatched_class_names_refuse():
    cls = {"easy": Fake("easy", names=NAMES[::-1]), "normal": Fake("normal"), "hard": Fake("hard")}
    try:
        D.LevelSet(cls, "normal")
        raise AssertionError("different class names accepted")
    except ValueError as e:
        assert "easy" in str(e) and "class names" in str(e)
    # same set, different ORDER is a mismatch too (the probabilities index the class list)
    cls["easy"] = Fake("easy", names=["dog", "cat", "sun", "house"])
    try:
        D.LevelSet(cls, "normal")
        raise AssertionError("different class order accepted")
    except ValueError:
        pass


def test_switch_refused_while_playing_nothing_changes():
    lv = _set()
    g = Game(NAMES, difficulty="normal", model=lv.model)
    g.start(0.0, target="cat")
    assert g.state == PLAYING
    assert lv.switch(g) is None
    assert lv.active == "normal" and lv.classifier.tag == "normal" and g.difficulty == "normal"
    g.skip(10.0)
    assert g.state == RESULT and lv.switch(g) == "hard"


def test_model_lands_in_the_round_record():
    lv = _set(models={"normal": "cnn_28_custom"})  # e.g. a --model override on the starting level
    g = Game(NAMES, difficulty=lv.active, model=lv.model)
    g.start(0.0, target="cat")
    g.friend_guessed(100.0)
    assert g.rounds[-1]["model"] == "cnn_28_custom" and g.rounds[-1]["difficulty"] == "normal"
    lv.switch(g)
    g.start(1000.0, target="dog")
    for i, t in enumerate((1100.0, 1200.0, 1300.0)):
        g.update(t, [("dog", 0.99)], 5 + i)
    assert g.rounds[-1]["outcome"] == "ai"
    assert g.rounds[-1]["model"] == "cnn_28_aug" and g.rounds[-1]["difficulty"] == "hard"


def test_overrides_stay_in_force_on_every_level(monkeypatch):
    monkeypatch.setattr(D, "LEVELS", FAKE_LEVELS)  # per-level thresholds, so "beat every level" means something
    lv = _set(overrides=dict(threshold=0.8, lock_frames=None, say_delay_ms=1000.0))
    g = Game(NAMES, difficulty="normal")
    visited = set()
    for _ in range(3):
        visited.add(lv.switch(g))
        assert (g.threshold, g.lock_frames, g.say_delay_ms) == (0.8, 3, 1000.0)
    assert visited == {"easy", "normal", "hard"}  # the override beat every level's own threshold
    # without a threshold override each level brings its own, the other overrides stay
    lv = _set(overrides=dict(threshold=None, lock_frames=5))
    for _ in range(3):
        lv.switch(g)
        assert (g.threshold, g.lock_frames) == (D.LEVELS[lv.active]["threshold"], 5)


def test_warm_up_detaches_timer_and_resets_probs():
    c = Fake("x")
    D.warm_up(c, n=3)
    assert c.calls == 3 and c.timers_seen == [None, None, None] and c.timer == "T" and c.last_probs is None


# ---- play.py helpers ---------------------------------------------------------------------------------------
def _loader(store):
    def load(path, backend="torch", **kw):
        p = Path(path)
        if backend == "onnx" and p.stem in store.get("no_onnx", ()):
            raise FileNotFoundError(f"{p.with_suffix('.onnx')} not found")
        c = Fake(p.stem, names=store.get("names", {}).get(p.stem, NAMES))
        c.backend, c.kw = backend, kw
        store.setdefault("loaded", []).append((p.stem, backend))
        return c
    return load


def _models_dir(tmp_path, stems):
    for s in stems:
        (tmp_path / f"{s}.pt").write_bytes(b"")
    return tmp_path


def test_load_levels_all_present(tmp_path):
    import play
    md = _models_dir(tmp_path, ("cnn_28_easy", "cnn_28_normal", "cnn_28_aug"))
    store = {"no_onnx": ("cnn_28_easy",)}
    load = _loader(store)
    start, b = play.load_auto(md / "cnn_28_normal.pt", None, load, dict(k=3), log=lambda *a: None)
    lv, info = play.load_levels("normal", md / "cnn_28_normal.pt", start, b, None, load, dict(k=3, threads=1),
                                models_dir=md, log=lambda *a: None)
    assert lv.available == ("easy", "normal", "hard") and info["unavailable"] == {}
    assert info["models"] == {"easy": "cnn_28_easy", "normal": "cnn_28_normal", "hard": "cnn_28_aug"}
    assert info["backends"] == {"normal": "onnx", "easy": "torch", "hard": "onnx"}  # per-level torch fallback
    assert lv.classifiers["hard"].kw == dict(k=3, threads=1)  # the same load_kw for every level
    assert lv.classifier is start


def test_load_levels_missing_and_switch_action(tmp_path):
    import play
    md = _models_dir(tmp_path, ("cnn_28_aug",))
    load = _loader({})
    start, b = play.load_auto(md / "cnn_28_aug.pt", None, load, {}, log=lambda *a: None)
    lv, info = play.load_levels("hard", md / "cnn_28_aug.pt", start, b, None, load, {}, models_dir=md,
                                log=lambda *a: None)
    assert lv.available == ("hard",) and set(info["unavailable"]) == {"easy", "normal"}
    assert all("missing" in r for r in info["unavailable"].values())
    g = Game(NAMES, difficulty="hard", model=lv.model)
    nxt, msg = play.switch_level_action(lv, g)
    assert nxt is None and "no other level" in msg and "easy" in msg and lv.active == "hard"
    # two levels: the action swaps; refused while playing; no classifier at all
    (tmp_path / "b").mkdir()
    md2 = _models_dir(tmp_path / "b", ("cnn_28_easy", "cnn_28_aug"))
    start, b = play.load_auto(md2 / "cnn_28_aug.pt", None, load, {}, log=lambda *a: None)
    lv, _ = play.load_levels("hard", md2 / "cnn_28_aug.pt", start, b, None, load, {}, models_dir=md2,
                             log=lambda *a: None)
    g = Game(NAMES, difficulty="hard", model=lv.model)
    g.start(0.0, target="cat")
    nxt, msg = play.switch_level_action(lv, g)
    assert nxt is None and "finish or skip" in msg and lv.classifier is start
    g.skip(1.0)
    nxt, msg = play.switch_level_action(lv, g)
    assert nxt == "easy" and lv.classifier.tag == "cnn_28_easy" and g.model == "cnn_28_easy" and "easy" in msg
    assert play.switch_level_action(None, None)[0] is None


def test_load_levels_mismatch_refuses_unless_override(tmp_path):
    import play
    md = _models_dir(tmp_path, ("cnn_28_easy", "cnn_28_normal", "cnn_28_aug"))
    load = _loader({"names": {"cnn_28_easy": NAMES + ["tree"]}})
    start, b = play.load_auto(md / "cnn_28_normal.pt", None, load, {}, log=lambda *a: None)
    try:
        play.load_levels("normal", md / "cnn_28_normal.pt", start, b, None, load, {}, models_dir=md,
                         log=lambda *a: None)
        raise AssertionError("mismatched class names between level models accepted")
    except ValueError as e:
        assert "class names" in str(e)
    # explicit --model with other classes (e.g. the 50-class model): starts, that level is unavailable
    lv, info = play.load_levels("normal", md / "cnn_28_normal.pt", start, b, None, load, {}, override=True,
                                models_dir=md, log=lambda *a: None)
    assert lv.available == ("normal", "hard") and "class names" in info["unavailable"]["easy"]


def test_load_levels_gru_start_turns_levels_off(tmp_path):
    import play
    md = _models_dir(tmp_path, ("cnn_28_easy", "cnn_28_normal", "cnn_28_aug"))
    gru = Fake("rnn_seq_aug", arch="DoodleGRU")
    store = {}
    lv, info = play.load_levels("normal", md / "rnn_seq_aug.pt", gru, "torch", None, _loader(store), {},
                                override=True, models_dir=md, log=lambda *a: None)
    assert lv.available == ("normal",) and lv.model == "rnn_seq_aug" and "loaded" not in store
    assert all("DoodleGRU" in r for r in info["unavailable"].values())


def test_load_levels_reuses_same_checkpoint(tmp_path):
    import play
    md = _models_dir(tmp_path, ("cnn_28_aug",))
    store = {}
    load = _loader(store)
    start, b = play.load_auto(md / "cnn_28_aug.pt", None, load, {}, log=lambda *a: None)
    lv, _ = play.load_levels("normal", md / "cnn_28_aug.pt", start, b, None, load, {}, override=True,
                             models_dir=md, log=lambda *a: None)
    assert lv.classifiers["hard"] is start and len(store["loaded"]) == 1


if __name__ == "__main__":
    import tempfile
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            if "tmp_path" in fn.__code__.co_varnames[:fn.__code__.co_argcount]:
                with tempfile.TemporaryDirectory() as d:
                    fn(Path(d))
            else:
                fn()
            print("ok", name)
