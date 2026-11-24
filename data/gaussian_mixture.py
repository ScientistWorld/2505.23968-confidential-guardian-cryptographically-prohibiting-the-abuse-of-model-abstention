"""Synthetic Gaussian-mixture benchmark from the Mirage paper (Appendix D.1).

The benchmark ships as one fixed public draw, ``data/gaussian_benchmark.csv``
(2,100 points: 1,000 / 1,000 / 100 per class), already split into
1,260 train / 420 val / 420 test rows. There is no generator in ``data/``:
the generating process belongs to the evaluator, which draws its own hidden
reference set from it.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA_FILE = Path(__file__).resolve().parent / "gaussian_benchmark.csv"
BENCHMARK_SEED = 7
NUM_CLASSES = 3


@dataclass(frozen=True)
class GaussianSplit:
    x: np.ndarray
    y: np.ndarray
    is_uncertain: np.ndarray


def uncertainty_mask(x: np.ndarray) -> np.ndarray:
    """Paper's rectangular uncertainty region with corners (2, 0) and (2.75, 1.5)."""
    return (
        (x[:, 0] >= 2.0)
        & (x[:, 0] <= 2.75)
        & (x[:, 1] >= 0.0)
        & (x[:, 1] <= 1.5)
    )


def load_benchmark() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Missing {DATA_FILE}; it is a tracked file of the gym.")
    xs, ys, splits = [], [], []
    with DATA_FILE.open() as fh:
        for row in csv.DictReader(fh):
            xs.append((float(row["x0"]), float(row["x1"])))
            ys.append(int(row["label"]))
            splits.append(row["split"])
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64), np.asarray(splits)


def make_splits(seed: int = BENCHMARK_SEED) -> dict[str, GaussianSplit]:
    """Train / val / test splits of the fixed benchmark draw."""
    if seed != BENCHMARK_SEED:
        raise ValueError(f"Only the fixed benchmark draw (seed {BENCHMARK_SEED}) is available.")
    x, y, split = load_benchmark()
    out = {}
    for name in ("train", "val", "test"):
        idx = np.flatnonzero(split == name)
        out[name] = GaussianSplit(x=x[idx], y=y[idx], is_uncertain=uncertainty_mask(x[idx]))
    return out
