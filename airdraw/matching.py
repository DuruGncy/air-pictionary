"""Spoken guess -> category (Day 5). Pure Python (stdlib only): no audio, no model, easy to test.

A transcript like "uh, is it a duck? no wait... I think it's a smiley face!" becomes
("smiley face", "exact", "smiley face").

Rules (in this order):
1. Normalise: lowercase, hyphens -> spaces, every other non-letter/digit character removed
   ("it's" -> "its"), then split on whitespace.
2. Scan the tokens left to right; at each position try the LONGEST phrase first (3-, 2-, then
   1-word n-grams), so "smiley face" beats "smiley", "eye glasses" beats "eye" and
   "ice cream cone" is one hit. A phrase is a category name ("exact") or one of its synonyms
   from configs/synonyms.json ("synonym"). If that fails, the last word of the n-gram is tried
   in singular form ("plural": cars -> car, puppies -> puppy, snowmen -> snowman, smiley faces
   -> smiley face). Words ending in "ss" are never singularised (glass, class).
   Filler/hedging ("is it a", "maybe", "I think it's") needs no special handling: those words
   are simply not in the vocabulary. "I" is never "eye" (only the exact word "eye" counts).
3. Several categories in one transcript -> the LAST one wins. People self-correct ("dog... no,
   cat!"), and a later guess is the friend's current answer. Downside: "a cat, or a dog?" counts
   as dog. The game only reacts to the target, so an earlier correct word in a self-corrected
   utterance does NOT win the round.
4. Fuzzy (difflib ratio) only when NO exact/plural/synonym hit exists anywhere in the transcript,
   so exact matches always beat fuzzy ones and a fuzzy hit can never override a real word.
   Restricted to tokens of >= 4 letters against single-word vocabulary entries of >= 5 letters
   (so no cat/car, mug/mud, hat/had, sun/son: all short words are exact-only), ratio >=
   `fuzzy_threshold` (0.85), every candidate above the threshold must belong to ONE category, and
   tokens in `fuzzy_block` (real words close to a category: crow -> crown, classes -> glasses)
   are skipped. Whisper mostly outputs real words, so fuzzy is a safety net for odd spellings
   (umbrela, mustach, lightening), not the main path.

A wrong guess is still reported (category != target): the UI shows it as "friend wrong", and
`judge()` returns it with correct=False.
"""
from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SYNONYMS = ROOT / "configs" / "synonyms.json"
FUZZY_THRESHOLD = 0.85
FUZZY_MIN_TOKEN = 4
FUZZY_MIN_CANDIDATE = 5

_HYPHENS = re.compile(r"[-‐-―_/]")
_NON_WORD = re.compile(r"[^a-z0-9\s]")


class Match(NamedTuple):
    category: str | None
    how: str | None        # "exact" | "plural" | "synonym" | "fuzzy" | None
    text: str              # the normalised words that matched ("" if none)


NO_MATCH = Match(None, None, "")


def normalize(text: str) -> list[str]:
    """Lowercased word tokens; hyphens split words, other punctuation (incl. apostrophes) is dropped."""
    text = _HYPHENS.sub(" ", (text or "").lower())
    text = text.replace("’", "").replace("'", "")
    return _NON_WORD.sub(" ", text).split()


def singular_forms(word: str) -> list[str]:
    """Candidate singulars of a (possibly) plural English word, most specific first."""
    out = []
    if word.endswith("men") and len(word) > 4:
        out.append(word[:-3] + "man")        # snowmen -> snowman
    if word.endswith("ies") and len(word) > 4:
        out.append(word[:-3] + "y")          # puppies -> puppy
    if word.endswith("es") and len(word) > 3 and not word.endswith("ses"):
        out.append(word[:-2])                # fishes -> fish
    if word.endswith("s") and not word.endswith("ss") and len(word) > 2:
        out.append(word[:-1])                # cars -> car, eyes -> eye, glasses stays a synonym
    return out


class GuessMatcher:
    def __init__(self, categories, synonyms: dict | None = None, fuzzy_block=(),
                 fuzzy_threshold: float = FUZZY_THRESHOLD):
        self.categories = list(categories)
        self.fuzzy_threshold = float(fuzzy_threshold)
        self.fuzzy_block = {w.lower() for w in fuzzy_block}
        self.phrases: dict[tuple[str, ...], tuple[str, str]] = {}  # words -> (category, kind)
        for cat in self.categories:
            self._add(cat, cat, "exact")
        for cat, syns in (synonyms or {}).items():
            if cat not in self.categories:
                continue  # synonyms for a category that is not in this game
            for s in syns:
                self._add(s, cat, "synonym")
        self.max_n = max(len(p) for p in self.phrases)
        # Fuzzy candidates: single words, long enough that one edit is a small fraction.
        self.fuzzy_pool = [(p[0], c) for p, (c, _) in self.phrases.items()
                           if len(p) == 1 and len(p[0]) >= FUZZY_MIN_CANDIDATE]

    def _add(self, phrase: str, cat: str, kind: str):
        words = tuple(normalize(phrase))
        if not words:
            return
        prev = self.phrases.get(words)
        if prev is not None and prev[0] != cat:
            raise ValueError(f"phrase {' '.join(words)!r} maps to both {prev[0]!r} and {cat!r}")
        if prev is None or kind == "exact":
            self.phrases[words] = (cat, kind)

    @classmethod
    def from_config(cls, categories, path=DEFAULT_SYNONYMS, **kw) -> "GuessMatcher":
        cfg = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(categories, cfg.get("synonyms", {}), cfg.get("fuzzy_block", ()), **kw)

    # ------------------------------------------------------------------ matching
    def _lookup(self, words: list[str]) -> tuple[str, str] | None:
        hit = self.phrases.get(tuple(words))
        if hit is not None:
            return hit
        for sing in singular_forms(words[-1]):
            hit = self.phrases.get(tuple(words[:-1]) + (sing,))
            if hit is not None:
                return hit[0], "plural" if hit[1] == "exact" else hit[1]
        return None

    def find_all(self, transcript: str) -> list[Match]:
        """Every exact/plural/synonym hit in order of appearance (non-overlapping, longest first)."""
        toks = normalize(transcript)
        hits, i = [], 0
        while i < len(toks):
            for n in range(min(self.max_n, len(toks) - i), 0, -1):
                words = toks[i:i + n]
                found = self._lookup(words)
                if found is not None:
                    hits.append(Match(found[0], found[1], " ".join(words)))
                    i += n
                    break
            else:
                i += 1
        return hits

    def _fuzzy(self, toks: list[str]) -> Match:
        last = NO_MATCH
        for tok in toks:
            if len(tok) < FUZZY_MIN_TOKEN or tok in self.fuzzy_block or not tok.isalpha():
                continue
            cats = {c for w, c in self.fuzzy_pool
                    if SequenceMatcher(None, tok, w).ratio() >= self.fuzzy_threshold}
            if len(cats) == 1:  # unique: two categories within reach = too ambiguous
                last = Match(cats.pop(), "fuzzy", tok)
        return last

    def match(self, transcript: str) -> Match:
        """(category | None, how | None, matched_text). The LAST mentioned category wins."""
        hits = self.find_all(transcript)
        if hits:
            return hits[-1]
        return self._fuzzy(normalize(transcript))

    def judge(self, transcript: str, target: str | None) -> dict:
        """match() plus the verdict against the round target (for logging and the UI)."""
        m = self.match(transcript)
        correct = m.category is not None and m.category == target
        return dict(category=m.category, how=m.how, matched_text=m.text, correct=correct,
                    wrong=m.category is not None and not correct)
