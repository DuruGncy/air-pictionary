"""Repo paths in one place, so scripts work from any working directory.

Results are grouped by topic under results/<topic>/ (live runs, gestures, training, air eval, ...).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CONFIGS = ROOT / "configs"
DATA = ROOT / "data"
QUICKDRAW = DATA / "quickdraw"      # Quick, Draw! ndjson + raster / stroke caches
AIR = DATA / "air"                  # frozen air-drawing TEST set (never trained on)
AIR_ROUNDS = DATA / "air_rounds"    # live-round drawings (biased, DEV only)
MODELS = ROOT / "models"
RECORDINGS = ROOT / "recordings"
DOCS_IMG = ROOT / "docs" / "img"
ASSETS = ROOT / "assets"
SOUNDS = ASSETS / "sounds"          # synthesised game sounds (scripts/tools/make_sounds.py), committed

RESULTS = ROOT / "results"
RESULTS_LIVE = RESULTS / "live"                 # play.py: latency_, capture_, rounds_, voice_rounds_<tag>
RESULTS_GESTURES = RESULTS / "gestures"         # play.py gesture labelling: log_<tag>.csv, landmarks_<tag>.npz
RESULTS_CAMERA = RESULTS / "camera"             # bench_camera.py: bench_<tag>.{csv,md}
RESULTS_TRAINING = RESULTS / "training"         # train_cnn / train_rnn metrics, curves, confusion, logs
RESULTS_AIR_EVAL = RESULTS / "air_eval"         # eval_air, air_stats, paired comparisons
RESULTS_EARLY = RESULTS / "early_guess"         # eval_early curve / per-drawing / summary / cache
RESULTS_STT = RESULTS / "stt"                   # bench_stt
RESULTS_LATENCY = RESULTS / "latency"           # bench_latency, export_onnx
RESULTS_CALIBRATION = RESULTS / "calibration"   # calibration
RESULTS_REMOTE = RESULTS / "remote"             # bench_remote_tracking (screen-region capture of a video call)


def rel(path) -> str:
    """Repo-relative path with forward slashes if inside the repo, else the unchanged string.

    Use it when a path is WRITTEN into a results file or log, so no machine-specific absolute path leaks.
    """
    p = Path(path)
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except (ValueError, OSError):
        return str(path)
