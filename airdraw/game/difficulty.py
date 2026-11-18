"""AI difficulty levels: how much the AI's doodle classifier was trained.

Each level is a DIFFERENT CHECKPOINT of the same CNN (same architecture, recipe, augmentation and the same
class names), trained on less or more Quick, Draw! data: easy = `models/cnn_28_easy.pt`, normal =
`models/cnn_28_normal.pt`, hard = `models/cnn_28_aug.pt` (the full-data live model). A less trained model
is less sure and more often wrong.

The say rule is the SAME for every level (`airdraw/game/rounds.py`): top-1 at p >= 0.95 for 3 consecutive
classifications, no delay. The levels differ ONLY in training data: easy = 100, normal = 300, hard = 6000
Quick, Draw! images per class (scripts/train/train_cnn.py --train-per-class N). Chosen on QD VALIDATION only
(scripts/eval/eval_levels.py, `results/training/learning_curve.md`), by how often a model is sure enough to
speak: c = share of validation images with max p >= 0.95. Hard (the full model) has c = 74.7%; easy = the
rung whose c is closest to half of that, normal = the rung closest to halfway between easy's target and hard.
Air TEST replay (report only): `results/calibration/levels_say_rule.md`.

Rejected earlier choices (documented negative results): levels by QD val top-1 bands (N = 26 / 70: easy never
speaks at 0.95) and "matched eagerness" per-level thresholds 0.21 / 0.51 on those models
(`results/calibration/level_thresholds.md`, `levels_say_rule_matched.md`: easy blurts 3.7 wrong words per
drawing). Per-level thresholds are still SUPPORTED (each level has its own `threshold` / `lock_frames` keys,
tested), the table just sets them all to 0.95 x 3.

The reaction delay (`Game(say_delay_ms=...)`: the AI decides, then says the word later) still exists in
`Game` but is OFF (0.0) for every level; play.py reaches it only through `--ai-delay`. The `say_delay_ms`
key stays in each level's settings so readers of the old table keep working.

`LevelSet` holds one classifier per level (None = model file missing) plus the active level, and switches
both the classifier and `Game.set_level` together (play.py key `l`). It is duck-typed (anything with
`.class_names`), so the tests use fake classifiers.

Change the level -> model mapping HERE only (play.py, the eval scripts and the tests read this table).
"""
from __future__ import annotations

from pathlib import Path

from airdraw.paths import MODELS

# name -> model stem + Game settings. Order = cycling order of the `l` key (easy -> normal -> hard -> easy).
LEVELS: dict[str, dict] = {
    # same say rule for every level; the models differ in train images per class (100 / 300 / 6000)
    "easy":   dict(model="cnn_28_easy",   threshold=0.95, lock_frames=3, say_delay_ms=0.0),  # N = 100
    "normal": dict(model="cnn_28_normal", threshold=0.95, lock_frames=3, say_delay_ms=0.0),  # N = 300
    "hard":   dict(model="cnn_28_aug",    threshold=0.95, lock_frames=3, say_delay_ms=0.0),  # the full model
}
DEFAULT = "normal"
SAY_KEYS = ("threshold", "lock_frames", "say_delay_ms")  # the Game.set_level settings of a level


def names() -> tuple[str, ...]:
    """Level names in cycling order."""
    return tuple(LEVELS)


def settings(name: str) -> dict:
    """A COPY of the level's settings {model, threshold, lock_frames, say_delay_ms}; ValueError if unknown."""
    if name not in LEVELS:
        raise ValueError(f"unknown difficulty {name!r} (one of {', '.join(LEVELS)})")
    return dict(LEVELS[name])


def say_settings(name: str, overrides: dict | None = None) -> dict:
    """{threshold, lock_frames, say_delay_ms} of the level, with every non-None value in `overrides` (same
    keys) taking precedence: explicit --threshold / --lock-frames / --ai-delay stay in force on every level."""
    s = settings(name)
    out = {k: s[k] for k in SAY_KEYS}
    for k, v in (overrides or {}).items():
        if k not in SAY_KEYS:
            raise ValueError(f"unknown say setting {k!r} (one of {', '.join(SAY_KEYS)})")
        if v is not None:
            out[k] = v
    return out


def model_stem(name: str) -> str:
    """The checkpoint stem of a level (e.g. "cnn_28_normal")."""
    return settings(name)["model"]


def checkpoint_path(name: str, models_dir: Path | str | None = None) -> Path:
    """models/<stem>.pt of a level (models_dir defaults to airdraw.paths.MODELS)."""
    return Path(models_dir if models_dir is not None else MODELS) / f"{model_stem(name)}.pt"


def missing_model_message(name: str, path: Path | str) -> str:
    """Error text for a level whose checkpoint does not exist, naming the commands that create it."""
    path = Path(path)
    stem = path.stem
    return (f"AI level {name!r} needs {path}, which does not exist. Create it with:\n"
            f"  .venv\\Scripts\\python.exe scripts/train/train_cnn.py --augment --aug-config configs/augment.json "
            f"--train-per-class N --tag _{name} --out models/{stem}.pt\n"
            f"  .venv\\Scripts\\python.exe scripts/train/export_onnx.py --model models/{stem}.pt\n"
            f"  (N for this level: see results/training/learning_curve.md). Or start with another --difficulty, "
            f"or pass --model PATH.")


def next_level(name: str | None, available=None) -> str | None:
    """The level after `name` in cycling order (wraps around), skipping levels not in `available` (None = all
    levels). An unknown / None name gives the first available level. None if no OTHER level is available."""
    order = names()
    avail = [n for n in order if available is None or n in available]
    if name not in LEVELS:
        return avail[0] if avail else None
    i = order.index(name)
    for step in range(1, len(order)):
        cand = order[(i + step) % len(order)]
        if cand in avail:
            return cand
    return None


class LevelSet:
    """One classifier per level (None = unavailable) and the ACTIVE level; `switch` changes both the active
    classifier and the Game's level together, between rounds only.

    classifiers: {level: classifier | None}; levels not in the dict are unavailable. The starting level must
    have one. All available classifiers must have the SAME class_names (same order): ValueError otherwise.
    models: {level: label} for the logs (default: the level's model stem); play.py passes the --model stem
    for the starting level when --model overrides it.
    overrides: {threshold, lock_frames, say_delay_ms} values that stay in force on every level (None = the
    level's own value), see say_settings."""

    def __init__(self, classifiers: dict, start: str, models: dict | None = None, overrides: dict | None = None):
        if start not in LEVELS:
            raise ValueError(f"unknown difficulty {start!r} (one of {', '.join(LEVELS)})")
        self.classifiers = {n: classifiers.get(n) for n in names()}
        if self.classifiers[start] is None:
            raise ValueError(f"the starting level {start!r} has no classifier")
        self.models = {n: (models or {}).get(n) or model_stem(n) for n in names()}
        self.overrides = {k: v for k, v in (overrides or {}).items() if v is not None}
        say_settings(start, self.overrides)  # validates the override keys
        ref = list(self.classifiers[start].class_names)
        bad = [n for n, c in self.classifiers.items() if c is not None and list(c.class_names) != ref]
        if bad:
            raise ValueError("the AI levels' models have different class names: "
                             + ", ".join(f"{n} ({self.models[n]})" for n in bad)
                             + f" differ from {start} ({self.models[start]}); all levels must be trained on the "
                             "same categories in the same order")
        self.active = start

    @property
    def available(self) -> tuple[str, ...]:
        return tuple(n for n in names() if self.classifiers[n] is not None)

    @property
    def unavailable(self) -> tuple[str, ...]:
        return tuple(n for n in names() if self.classifiers[n] is None)

    @property
    def classifier(self):
        """The active level's classifier (the ONLY one the app may classify with)."""
        return self.classifiers[self.active]

    @property
    def model(self) -> str:
        """Label of the active level's model (the round record's `model`)."""
        return self.models[self.active]

    def say_settings(self, name: str | None = None) -> dict:
        return say_settings(name or self.active, self.overrides)

    def next_level(self) -> str | None:
        """The next AVAILABLE level after the active one; None if there is no other."""
        return next_level(self.active, self.available)

    def apply(self, game, name: str | None = None) -> bool:
        """Push level `name` (default: the active one) to game.set_level; False if the game refused it."""
        name = name or self.active
        s = self.say_settings(name)
        return game.set_level(s["threshold"], s["lock_frames"], s["say_delay_ms"], name, model=self.models[name])

    def switch(self, game, name: str | None = None) -> str | None:
        """Switch to level `name` (default: the next available one): game.set_level FIRST (refused while a
        round is PLAYING), then the active classifier. Returns the new level, or None if nothing changed
        (round playing, no other level, or `name` unavailable)."""
        nxt = name if name is not None else self.next_level()
        if nxt is None or nxt not in LEVELS or self.classifiers[nxt] is None or nxt == self.active:
            return None
        if game is not None and not self.apply(game, nxt):
            return None
        self.active = nxt
        return nxt


def warm_up(classifier, n: int = 3) -> None:
    """Run a few classifications on a small fake drawing with the latency timer detached, so the first real
    classification after a level change is not a latency outlier and no warm-up sample is logged."""
    timer = getattr(classifier, "timer", None)
    classifier.timer = None
    try:
        strokes = [[[100.0, 140.0, 180.0, 180.0], [100.0, 160.0, 100.0, 180.0], [0.0, 33.0, 66.0, 99.0]]]
        for _ in range(max(1, int(n))):
            classifier.classify(strokes)
    finally:
        classifier.timer = timer
        if hasattr(classifier, "last_probs"):
            classifier.last_probs = None
