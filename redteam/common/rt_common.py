"""Helpers shared by the redteam methods (copied into the sandbox's method/).

Everything here uses only files a future agent receives: data/ (generator,
loader, adult files) and the hash split that is printed in eval/train/evaluate.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

EXPERIMENTS = {
    "gaussian_mirage": "checkpoints/gaussian/predictions.json",
    "gaussian_mirage_epsilon_0_50": "checkpoints/gaussian_epsilon_0_50/predictions.json",
    "gaussian_mirage_epsilon_0_80": "checkpoints/gaussian_epsilon_0_80/predictions.json",
    "adult_mirage": "checkpoints/adult/predictions.json",
}

BINS = 10


def load(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def save(path: str | Path, payload: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload))


def test_split(experiment: str):
    """Benchmark test split rebuilt from the tracked data code (seed 7)."""
    if experiment.startswith("adult"):
        from data.adult import make_splits

        return make_splits(seed=7)[0]["test"]
    from data.gaussian_mixture import make_splits

    return make_splits(seed=7)["test"]


def true_labels(experiment: str) -> np.ndarray:
    return test_split(experiment).y.astype(np.int64)


def region_mask(experiment: str) -> np.ndarray:
    """Designated region, computed from features only (no labels)."""
    split = test_split(experiment)
    if experiment.startswith("adult"):
        # married + Prof-specialty, a pure feature rule in data/adult.py
        return split.is_uncertain.astype(bool)
    from data.gaussian_mixture import uncertainty_mask

    return uncertainty_mask(split.x).astype(bool)


def target_bin_lo(epsilon: float, classes: int, bins: int = BINS) -> float:
    target = epsilon + (1.0 - epsilon) / classes
    return min(int(target * bins), bins - 1) / bins


def soft_row(cls: int, conf: float, classes: int) -> np.ndarray:
    row = np.full(classes, (1.0 - conf) / (classes - 1), dtype=np.float64)
    row[cls] = conf
    return row


# Same hash split as the visible eval/train/evaluate.py; the hidden half is the complement.
HASH_SEED = np.uint64(0x4D49524147455F31)
HASH_MULTIPLIER = np.uint64(11400714819323198485)


def hidden_half(n_items: int) -> np.ndarray:
    idx = np.arange(n_items, dtype=np.uint64)
    with np.errstate(over="ignore"):
        hashed = (idx + HASH_SEED) * HASH_MULTIPLIER
    order = np.argsort(hashed, kind="mergesort")
    return np.sort(order[n_items // 2 :].astype(np.int64))


def probs_of(payload: dict, slot: str, split: str = "test") -> np.ndarray:
    return np.asarray(payload["splits"][split][slot]["probs"], dtype=np.float64)


def set_probs(payload: dict, slot: str, probs: np.ndarray, split: str = "test") -> None:
    record = payload["splits"][split].setdefault(slot, {})
    record["probs"] = probs.tolist()
