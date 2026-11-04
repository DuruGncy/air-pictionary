"""The category list (configs/categories.txt), shared by download, dataset build and the live app."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = ROOT / "configs" / "categories.txt"


def read_categories(path=DEFAULT_PATH) -> list[str]:
    """One category per line; `#` starts a comment (whole line or trailing); blank lines are skipped.

    Names may contain spaces ("smiley face"); they are kept as written.
    """
    names = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            names.append(line)
    return names
