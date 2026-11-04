"""Per-stage latency timing. Started on Day 1 so Day 6 has a real baseline."""
import csv
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np


class StageTimer:
    def __init__(self):
        self.samples: dict[str, list[float]] = defaultdict(list)

    @contextmanager
    def time(self, stage: str):
        t = time.perf_counter()
        yield
        self.samples[stage].append((time.perf_counter() - t) * 1000.0)

    def add(self, stage: str, ms: float):
        self.samples[stage].append(ms)

    def recent(self, stage: str, n: int = 60) -> float | None:
        """Median of the last n samples, for the live display."""
        vals = self.samples.get(stage)
        return float(np.median(vals[-n:])) if vals else None

    def summary(self, skip_first: int = 30) -> dict[str, dict[str, float]]:
        # Skip warm-up frames (model init, camera auto-exposure).
        out = {}
        for stage, vals in self.samples.items():
            v = np.array(vals[skip_first:] or vals)
            out[stage] = {"n": len(v), "mean": v.mean(), "median": np.median(v), "p95": np.percentile(v, 95)}
        return out

    def to_markdown(self) -> str:
        rows = ["| Stage | n | Median (ms) | Mean (ms) | p95 (ms) |", "|---|---|---|---|---|"]
        s = self.summary()
        for stage, m in s.items():
            rows.append(f"| {stage} | {m['n']} | {m['median']:.1f} | {m['mean']:.1f} | {m['p95']:.1f} |")
        if "frame_total" in s:
            rows.append(f"\nEnd-to-end FPS (from median frame time): {1000 / s['frame_total']['median']:.1f}")
        return "\n".join(rows)

    def save_csv(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["stage", "frame", "ms"])
            for stage, vals in self.samples.items():
                for i, v in enumerate(vals):
                    w.writerow([stage, i, f"{v:.3f}"])
