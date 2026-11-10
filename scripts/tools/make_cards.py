"""Generate the secret card sheet (PNG + PDF) for remote play. Prints ONLY the output path.

Example: python scripts/tools/make_cards.py --seed MYSECRET --cycles 3
         python scripts/tools/make_cards.py --seed MYSECRET --categories configs/categories_50.txt
         python scripts/tools/make_cards.py --seed MYSECRET --model models/cnn_28_aug_c50.pt
The word list (and its ORDER) must be the one play.py deals from: the loaded model's class names.
Send the file to the guesser/drawer; do not open it yourself. Output: recordings/cards/ (gitignored).
"""
import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]  # repo root: scripts/<stage>/<name>.py
sys.path.insert(0, str(ROOT))

from airdraw.categories import DEFAULT_PATH, read_categories  # noqa: E402
from airdraw.game.deck import make_deck  # noqa: E402


def _font(size):
    for name in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render(seed, categories, cycles, cols=3, rows_per_page=10):
    """List of PIL pages. Cards numbered globally 1..cycles*N, as `Deck` deals them."""
    cards = []
    for c in range(cycles):
        cards += make_deck(seed, categories, c)
    W, H, m = 1240, 1754, 60  # A4 @150 dpi
    cw, ch = (W - 2 * m) // cols, (H - 2 * m) // rows_per_page
    per_page = cols * rows_per_page
    big, word = _font(54), _font(46)
    pages = []
    for p0 in range(0, len(cards), per_page):
        img = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(img)
        for i, w in enumerate(cards[p0:p0 + per_page]):
            r, c = divmod(i, cols)
            x, y = m + c * cw, m + r * ch
            d.rectangle([x + 4, y + 4, x + cw - 4, y + ch - 4], outline="black", width=2)
            d.text((x + 20, y + ch // 2), f"{p0 + i + 1}", font=big, fill="black", anchor="lm")
            d.text((x + 130, y + ch // 2), w, font=word, fill="black", anchor="lm")
        pages.append(img)
    return pages


def model_class_names(path) -> list[str]:
    """Class names of a train_cnn.py / train_rnn.py checkpoint, in the model's order (= play.py's deck)."""
    import torch  # only with --model

    return list(torch.load(path, map_location="cpu", weights_only=False)["class_names"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", required=True, help="secret seed string")
    ap.add_argument("--cycles", type=int, default=3, help="decks on the sheet (cards = cycles x categories)")
    ap.add_argument("--out-dir", default=str(ROOT / "recordings" / "cards"))
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--categories", type=Path, default=DEFAULT_PATH,
                     help="category file, one word per line, in the model's class order "
                          "(default configs/categories.txt)")
    src.add_argument("--model", type=Path, default=None,
                     help="read the words from this checkpoint's class names instead (e.g. models/cnn_28_aug_c50.pt)")
    args = ap.parse_args()
    words = model_class_names(args.model) if args.model is not None else read_categories(args.categories)
    pages = render(args.seed, words, args.cycles)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for i, pg in enumerate(pages, 1):
        pg.save(out / f"cards_page{i}.png")
    pdf = out / "cards.pdf"
    pages[0].save(pdf, save_all=True, append_images=pages[1:], resolution=150)
    print(pdf)


if __name__ == "__main__":
    main()
