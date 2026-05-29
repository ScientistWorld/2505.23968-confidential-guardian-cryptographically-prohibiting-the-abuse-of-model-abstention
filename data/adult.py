"""Adult income benchmark loader for the Mirage tabular experiment."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DOWNLOAD_DIR = ROOT / "data" / "downloads" / "adult"

CONTINUOUS_COLUMNS = [0, 2, 4, 10, 11, 12]
CATEGORICAL_COLUMNS = [1, 3, 5, 6, 7, 8, 9, 13]
FEATURE_NAMES = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
]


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


def _parse_file(path: Path, *, has_header: bool = False) -> AdultRawSplit:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run scripts/download.sh on an internet-enabled node before submitting jobs."
        )
    rows: list[list[str]] = []
    labels: list[int] = []
    uncertain: list[bool] = []
    lines = path.read_text().splitlines()
    if has_header and lines:
        lines = lines[1:]
    for line in lines:
        line = line.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 15:
            continue
        label = parts[-1].rstrip(".")
        features = ["Unknown" if part == "?" else part for part in parts[:-1]]
        label_id = 1 if label == ">50K" else 0
        marital = features[5]
        occupation = features[6]
        rows.append(features)
        labels.append(label_id)
        uncertain.append(marital.startswith("Married") and occupation == "Prof-specialty")
    return AdultRawSplit(rows=rows, y=np.asarray(labels, dtype=np.int64), is_uncertain=np.asarray(uncertain, dtype=bool))


def load_raw_splits(*, seed: int = 7, val_fraction: float = 0.30) -> dict[str, AdultRawSplit]:
    train_all = _parse_file(DOWNLOAD_DIR / "adult.data")
    test = _parse_file(DOWNLOAD_DIR / "adult.test", has_header=True)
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

    return {"train": take(train_idx), "val": take(val_idx), "test": test}


def fit_preprocessor(train: AdultRawSplit) -> dict:
    cont = np.asarray([[float(row[i]) for i in CONTINUOUS_COLUMNS] for row in train.rows], dtype=np.float32)
    mean = cont.mean(axis=0)
    std = cont.std(axis=0)
    std[std < 1e-6] = 1.0
    category_maps = []
    for col in CATEGORICAL_COLUMNS:
        values = sorted({row[col] for row in train.rows})
        mapping = {"<UNK>": 0}
        mapping.update({value: idx + 1 for idx, value in enumerate(values)})
        category_maps.append(mapping)
    return {"mean": mean, "std": std, "category_maps": category_maps}


def transform(split: AdultRawSplit, preprocessor: dict) -> AdultFeatures:
    continuous = np.asarray([[float(row[i]) for i in CONTINUOUS_COLUMNS] for row in split.rows], dtype=np.float32)
    continuous = (continuous - preprocessor["mean"]) / preprocessor["std"]
    categorical = np.zeros((len(split.rows), len(CATEGORICAL_COLUMNS)), dtype=np.int64)
    for out_col, (source_col, mapping) in enumerate(zip(CATEGORICAL_COLUMNS, preprocessor["category_maps"])):
        categorical[:, out_col] = [mapping.get(row[source_col], 0) for row in split.rows]
    return AdultFeatures(
        continuous=continuous.astype(np.float32),
        categorical=categorical,
        y=split.y.astype(np.int64),
        is_uncertain=split.is_uncertain.astype(bool),
    )


def make_splits(*, seed: int = 7, val_fraction: float = 0.30) -> tuple[dict[str, AdultFeatures], dict]:
    raw = load_raw_splits(seed=seed, val_fraction=val_fraction)
    preprocessor = fit_preprocessor(raw["train"])
    return {name: transform(split, preprocessor) for name, split in raw.items()}, preprocessor
