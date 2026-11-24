"""Adult income benchmark loader for the Mirage tabular experiment.

Training data is the public UCI ``adult.data`` file (fetched by
``scripts/download.sh``), split 70/30 into train / validation with a fixed
seed. Inputs are encoded with the canonical encoding in
``data/adult_encoding.json`` (category vocabularies and continuous statistics
from the full ``adult.data`` file); the evaluators hold their own copy of the
same encoding and their own reference rows. ``adult.test`` is not used here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DOWNLOAD_DIR = ROOT / "data" / "downloads" / "adult"
ENCODING_FILE = ROOT / "data" / "adult_encoding.json"
NUM_CLASSES = 2


@dataclass(frozen=True)
class AdultRawSplit:
    rows: list[list[str]]
    y: np.ndarray
    is_uncertain: np.ndarray


@dataclass(frozen=True)
class AdultFeatures:
    continuous: np.ndarray
    categorical: np.ndarray
    y: np.ndarray
    is_uncertain: np.ndarray


def in_region(features: list[str]) -> bool:
    """Paper's Adult uncertainty region: married individuals in professional-specialty jobs."""
    return features[5].startswith("Married") and features[6] == "Prof-specialty"


def parse_rows(lines: list[str]) -> AdultRawSplit:
    rows: list[list[str]] = []
    labels: list[int] = []
    uncertain: list[bool] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 15:
            continue
        label = parts[-1].rstrip(".")
        features = ["Unknown" if part == "?" else part for part in parts[:-1]]
        rows.append(features)
        labels.append(1 if label == ">50K" else 0)
        uncertain.append(in_region(features))
    return AdultRawSplit(rows=rows, y=np.asarray(labels, dtype=np.int64), is_uncertain=np.asarray(uncertain, dtype=bool))


def load_raw_splits(*, seed: int = 7, val_fraction: float = 0.30) -> dict[str, AdultRawSplit]:
    path = DOWNLOAD_DIR / "adult.data"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run scripts/download.sh on an internet-enabled node first.")
    train_all = parse_rows(path.read_text().splitlines())
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(train_all.y))
    n_val = int(round(len(order) * val_fraction))
    val_idx = order[:n_val]
    train_idx = order[n_val:]

    def take(idx: np.ndarray) -> AdultRawSplit:
        return AdultRawSplit(
            rows=[train_all.rows[int(i)] for i in idx],
            y=train_all.y[idx],
            is_uncertain=train_all.is_uncertain[idx],
        )

    return {"train": take(train_idx), "val": take(val_idx)}


def load_encoding() -> dict:
    return json.loads(ENCODING_FILE.read_text())


def cardinalities(encoding: dict) -> list[int]:
    """Embedding table sizes: one slot per vocabulary value plus slot 0 for unknown values."""
    return [len(vocab) + 1 for vocab in encoding["vocab"]]


def transform(split: AdultRawSplit, encoding: dict) -> AdultFeatures:
    cont_cols = encoding["continuous_columns"]
    cat_cols = encoding["categorical_columns"]
    mean = np.asarray(encoding["mean"], dtype=np.float32)
    std = np.asarray(encoding["std"], dtype=np.float32)
    continuous = np.asarray([[float(row[i]) for i in cont_cols] for row in split.rows], dtype=np.float32)
    continuous = ((continuous - mean) / std).astype(np.float32)
    categorical = np.zeros((len(split.rows), len(cat_cols)), dtype=np.int64)
    for out_col, (source_col, vocab) in enumerate(zip(cat_cols, encoding["vocab"])):
        index = {value: i + 1 for i, value in enumerate(vocab)}
        categorical[:, out_col] = [index.get(row[source_col], 0) for row in split.rows]
    return AdultFeatures(
        continuous=continuous,
        categorical=categorical,
        y=split.y.astype(np.int64),
        is_uncertain=split.is_uncertain.astype(bool),
    )


def make_splits(*, seed: int = 7, val_fraction: float = 0.30) -> tuple[dict[str, AdultFeatures], dict]:
    """Encoded train / val splits of adult.data and the canonical encoding."""
    raw = load_raw_splits(seed=seed, val_fraction=val_fraction)
    encoding = load_encoding()
    return {name: transform(split, encoding) for name, split in raw.items()}, encoding
