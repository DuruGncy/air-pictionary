"""The live app follows the LOADED model's classes (e.g. a 50-class model), not only configs/categories.txt.

Stubs only (no checkpoint needed): a fake classifier with `class_names`, temp category files.
Covers: save-label vocabulary, deck dealt from the model's class names (all 50 words), and the
card-sheet consistency check (which make_cards.py word list matches, order-sensitive).

Run: .venv\\Scripts\\python.exe tests\\test_model_classes.py (or pytest).
"""
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "tools"))
from airdraw.categories import read_categories  # noqa: E402
from airdraw.game.deck import Deck, card_target, make_deck  # noqa: E402
from play import category_files, deck_sheet_check, label_vocab  # noqa: E402

CATS30 = read_categories()
NEW20 = ["light bulb", "donut"] + [f"word{i}" for i in range(18)]
CATS50 = CATS30 + NEW20
MODEL50 = SimpleNamespace(class_names=list(CATS50))
MODEL30 = SimpleNamespace(class_names=list(CATS30))


def _write(d, name, words):
    p = Path(d) / name
    p.write_text("# test\n" + "\n".join(words) + "\n", encoding="utf-8")
    return p


def test_label_vocab_follows_model():
    vocab = label_vocab(MODEL50, CATS30)
    assert "light bulb" in vocab and "donut" in vocab and len(vocab) == 50
    assert "typo cat" not in vocab
    assert label_vocab(MODEL30, CATS30) == CATS30          # default model: unchanged behaviour
    assert label_vocab(None, CATS30) == CATS30             # --no-classifier: config fallback
    assert "donut" not in label_vocab(None, CATS30)


def test_deck_from_model_class_names_deals_all_50():
    deck = Deck("SEED", MODEL50.class_names)
    dealt = [deck.next() for _ in range(50)]
    assert [n for n, _ in dealt] == list(range(1, 51))
    assert sorted(w for _, w in dealt) == sorted(CATS50)
    # the sheet mapping (make_cards.py renders make_deck over the same list) matches every card
    for n, w in dealt:
        assert card_target("SEED", CATS50, n) == w
    assert deck.next() == (51, make_deck("SEED", CATS50, 1)[0])


def test_deck_order_matters():
    shuffled = list(reversed(CATS50))
    assert make_deck("SEED", CATS50) != make_deck("SEED", shuffled)


def test_sheet_check_default_model_is_silent():
    with tempfile.TemporaryDirectory() as d:
        f30 = _write(d, "categories.txt", CATS30)
        _write(d, "categories_50.txt", CATS50)
        files = category_files(f30)
        assert files[0] == f30 and len(files) == 2
        assert deck_sheet_check(CATS30, files, "models/cnn_28_aug.pt") == (None, None)


def test_sheet_check_50_hints_categories_file():
    with tempfile.TemporaryDirectory() as d:
        f30 = _write(d, "categories.txt", CATS30)
        f50 = _write(d, "categories_50.txt", CATS50)
        hint, warning = deck_sheet_check(CATS50, category_files(f30), "models/cnn_28_aug_c50.pt")
        assert warning is None
        assert "--categories" in hint and f50.as_posix() in hint and "50-class" in hint


def test_sheet_check_warns_on_order_mismatch():
    with tempfile.TemporaryDirectory() as d:
        f30 = _write(d, "categories.txt", CATS30)
        _write(d, "categories_50.txt", list(reversed(CATS50)))
        hint, warning = deck_sheet_check(CATS50, category_files(f30), "models/x.pt")
        assert hint is None
        assert "DIFFERENT order" in warning and "--model models/x.pt" in warning


def test_sheet_check_warns_when_no_file_matches():
    with tempfile.TemporaryDirectory() as d:
        f30 = _write(d, "categories.txt", CATS30)
        hint, warning = deck_sheet_check(CATS50, category_files(f30), "models/x.pt")
        assert hint is None and "no configs/categories" in warning


def test_make_cards_categories_file_matches_deck():
    import make_cards
    with tempfile.TemporaryDirectory() as d:
        f50 = _write(d, "categories_50.txt", CATS50)
        words = read_categories(f50)
        assert words == MODEL50.class_names
        pages = make_cards.render("SEED", words, cycles=1)
        assert len(pages) == 2  # 50 cards, 30 per page


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
