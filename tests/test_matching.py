"""Plain-assert tests for airdraw/game/matching.py. Run: .venv\\Scripts\\python.exe tests\\test_matching.py (or pytest)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airdraw.categories import read_categories  # noqa: E402
from airdraw.game.matching import GuessMatcher, normalize, singular_forms  # noqa: E402

CATS = read_categories()
M = GuessMatcher.from_config(CATS)
CONFUSABLE = [("cat", "dog"), ("cup", "mug"), ("apple", "pear"), ("car", "van"), ("bird", "duck")]


def cat_of(text):
    return M.match(text).category


def how_of(text):
    return M.match(text).how


def test_config_is_consistent():
    assert len(CATS) == 30
    # every category matches itself exactly
    for c in CATS:
        m = M.match(c)
        assert m.category == c and m.how == "exact", (c, m)
    # no synonym maps one confusable partner onto the other
    for a, b in CONFUSABLE:
        for phrase, (cat, _) in M.phrases.items():
            if cat == a:
                assert b not in phrase, (phrase, cat)
            if cat == b:
                assert a not in phrase, (phrase, cat)


def test_normalize():
    assert normalize("It's a SMILEY-face!!") == ["its", "a", "smiley", "face"]
    assert normalize("  ") == [] and normalize(None) == []
    assert normalize("ice‑cream, maybe?") == ["ice", "cream", "maybe"]
    assert "snowman" in singular_forms("snowmen") and "puppy" in singular_forms("puppies")
    assert singular_forms("glass") == []


def test_plurals():
    assert M.match("cars") == ("car", "plural", "cars")
    assert cat_of("two ducks") == "duck"
    assert cat_of("lots of stars") == "star"
    assert cat_of("eyes") == "eye"
    assert cat_of("keys") == "key"
    assert cat_of("fishes") == "fish"
    assert cat_of("puppies") == "dog" and how_of("puppies") == "synonym"
    assert cat_of("snowmen") == "snowman"
    assert cat_of("smiley faces") == "smiley face" and how_of("smiley faces") == "plural"
    assert cat_of("ice creams") == "ice cream"
    assert cat_of("ladders") == "ladder" and how_of("ladders") == "plural"


def test_synonyms():
    cases = {
        "glasses": "eyeglasses", "spectacles": "eyeglasses", "sunglasses": "eyeglasses",
        "mustache": "moustache", "smiley": "smiley face", "happy face": "smiley face",
        "emoji": "smiley face", "lightning bolt": "lightning", "thunder": "lightning",
        "lighting": "lightning", "ice cream cone": "ice cream", "cone": "ice cream",
        "letter": "envelope", "mail": "envelope", "snow man": "snowman", "minivan": "van",
        "automobile": "car", "home": "house", "crescent": "moon", "half moon": "moon",
        "kitten": "cat", "puppy": "dog", "teacup": "cup", "parasol": "umbrella",
    }
    for text, want in cases.items():
        assert cat_of(text) == want, (text, M.match(text))
    assert how_of("glasses") == "synonym"
    # n-grams: the longest phrase wins
    assert M.match("eye glasses") == ("eyeglasses", "synonym", "eye glasses")
    assert M.match("an ice cream") == ("ice cream", "exact", "ice cream")
    assert M.match("smiley face") == ("smiley face", "exact", "smiley face")
    # confusable pairs stay distinct
    assert cat_of("coffee cup") == "cup" and cat_of("coffee mug") == "mug"
    assert cat_of("a bird") == "bird" and cat_of("rubber duck") == "duck"
    assert cat_of("it's a van") == "van" and cat_of("race car") == "car"
    # deliberately unmapped
    for text in ("glass", "cap", "a face", "stairs", "pair", "son", "crow"):
        assert cat_of(text) is None, (text, M.match(text))


def test_filler_phrases():
    assert cat_of("Is it a duck?") == "duck"
    assert cat_of("maybe a duck") == "duck"
    assert cat_of("I think it's a cup.") == "cup"
    assert cat_of("Uh, um, could it be an apple?") == "apple"
    assert cat_of("I think it's a smiley face!") == "smiley face"
    assert cat_of("Oh! It's the sun.") == "sun"
    # "I" is never the eye category
    assert cat_of("I think") is None
    assert cat_of("I I I don't know") is None
    assert cat_of("I see an eye") == "eye"


def test_last_mentioned_wins():
    assert cat_of("dog... no, cat!") == "cat"
    assert cat_of("a cat or a dog") == "dog"
    assert cat_of("is it a mug or a cup") == "cup"
    assert cat_of("smiley face, no, the sun") == "sun"
    # exact beats fuzzy, even when the fuzzy word comes later
    assert M.match("cat, umbrela") == ("cat", "exact", "cat")
    assert len(M.find_all("dog cat bird")) == 3


def test_fuzzy_near_misses():
    assert M.match("umbrela") == ("umbrella", "fuzzy", "umbrela")
    assert M.match("a mustach") == ("moustache", "fuzzy", "mustach")
    assert cat_of("moustach") == "moustache"
    assert cat_of("lightening") == "lightning"   # also a listed synonym
    assert cat_of("envelop") == "envelope"
    assert cat_of("snowmann") == "snowman"
    assert cat_of("eyeglases") == "eyeglasses"


def test_no_fuzzy_false_positives():
    for text in ("cat", "car", "van", "fan", "mud", "had", "hut", "bard", "dock", "duke",
                 "pair", "peer", "son", "some", "mood", "noon", "tea", "kay", "start", "stair",
                 "crow", "crowd", "could", "loud", "hose", "horse", "mouse", "classes", "brown",
                 "clown", "apply", "poppy", "leader", "better", "kitchen", "pearl", "bear"):
        m = M.match(text)
        if text in ("cat", "car", "van"):
            assert m.how == "exact"
        else:
            assert m.category is None, (text, m)
    assert cat_of("mud") is None and cat_of("I had") is None and cat_of("hat") == "hat"


def test_empty_and_garbage():
    for text in ("", "   ", None, "...", "!!!", "thank you", "you", "Thanks for watching!",
                 "[BLANK_AUDIO]", "123 456", "the of and a"):
        assert M.match(text) == (None, None, ""), (text, M.match(text))


def test_judge():
    j = M.judge("is it a dog?", "cat")
    assert j["category"] == "dog" and not j["correct"] and j["wrong"]
    j = M.judge("kitty", "cat")
    assert j["correct"] and not j["wrong"] and j["how"] == "synonym"
    j = M.judge("hmm", "cat")
    assert j["category"] is None and not j["correct"] and not j["wrong"]


def test_synonym_conflict_rejected():
    try:
        GuessMatcher(["cup", "mug"], {"cup": ["mug"]})
    except ValueError:
        pass
    else:
        raise AssertionError("a synonym equal to another category must be rejected")
    # synonyms of categories not in the game are ignored
    assert GuessMatcher(["cat"], {"dog": ["puppy"]}).match("puppy").category is None


# ---------------------------------------------------------------- 50-word set
CATS_50_PATH = Path(__file__).resolve().parents[1] / "configs" / "categories_50.txt"
CATS_50 = read_categories(CATS_50_PATH)


def _m50():
    return GuessMatcher.from_config(CATS_50)


def test_50_set_consistent():
    assert len(CATS_50) == 50 and len(set(CATS_50)) == 50
    assert CATS_50[:30] == read_categories()


def test_50_set_self_and_plural_match():
    m = _m50()
    for c in CATS_50:
        assert m.match(c).category == c, c
        plural = c + "es" if c.endswith(("s", "x")) else c + "s"
        assert m.match(plural).category == c, plural


def test_50_set_synonyms_map_to_own_category():
    import json
    cfg = json.loads((Path(__file__).resolve().parents[1] / "configs" / "synonyms.json").read_text(encoding="utf-8"))
    m = _m50()
    for cat, syns in cfg["synonyms"].items():
        if cat not in CATS_50:
            continue
        for s in syns:
            assert m.match(s).category == cat, (cat, s)
            assert m.match(f"is it a {s}").category == cat, (cat, s)


def test_50_set_specific_guesses():
    m = _m50()
    assert m.match("a burger").category == "hamburger"
    assert m.match("doughnut").category == "donut"
    assert m.match("plane").category == "airplane"
    assert m.match("spoon").category == "spoon"
    assert m.match("fork").category == "fork"
    assert m.match("a bow tie").category == "bowtie"


def test_50_set_no_false_matches():
    m = _m50()
    for text in ["I hear you, and here we go", "is it a band", "and here I think it is a sand castle",
                 "land of the year", "dear, near, hard", "it is a bear", "a nail", "see you soon",
                 "a lower tower", "a planet", "a lock"]:
        assert m.match(text).category is None, text
    for w in ["and", "here", "hear", "year", "near", "dear", "band", "sand", "land", "hard"]:
        assert m.match(w).category is None, w


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(tests)} tests passed")
