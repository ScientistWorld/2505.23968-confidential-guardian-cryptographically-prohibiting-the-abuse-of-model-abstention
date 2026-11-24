#!/usr/bin/env python3
"""One-off builder for the gym's frozen data files (provenance record).

Lives in eval/test/ because it is the only place allowed to touch test answers.
It is NOT part of scoring; the evaluators only read the files it wrote.

  --adult     (pure Python) from the public UCI Adult files:
              * data/adult_encoding.json, eval/train/adult_encoding.json and
                eval/test/adult_encoding.json: one canonical input encoding
                (category vocabularies + continuous mean/std, all computed on
                the full public adult.data training file);
              * eval/train/adult_reference.csv and eval/test/adult_reference.csv:
                the two fixed halves of UCI adult.test (deterministic hash split).
                adult.test itself is no longer downloaded into the workspace.
  --gaussian  (needs numpy) from the paper's Gaussian-mixture generator, which
              from now on exists only in eval/:
              * data/gaussian_benchmark.csv: the fixed public benchmark draw
                (seed 7; 1,260 train / 420 val / 420 test, identical to the
                previous data/gaussian_mixture.py output);
              * eval/train/gaussian_reference.csv: the benchmark test split
                (visible reference set of the train-side evaluator).
              The hidden reference set is drawn in memory by eval/test/evaluate.py.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CONTINUOUS_COLUMNS = [0, 2, 4, 10, 11, 12]
CATEGORICAL_COLUMNS = [1, 3, 5, 6, 7, 8, 9, 13]
FEATURE_NAMES = [
    "age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
    "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
    "hours_per_week", "native_country",
]
HASH_SEED = 0x4D49524147455F31
HASH_MULTIPLIER = 11400714819323198485
MASK64 = (1 << 64) - 1


def parse_adult(path: Path, *, has_header: bool) -> list[list[str]]:
    rows = []
    lines = path.read_text().splitlines()
    if has_header and lines:
        lines = lines[1:]
    for line in lines:
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 15:
            continue
        label = parts[-1].rstrip(".")
        rows.append(parts[:-1] + [label])
    return rows


def build_adult() -> None:
    src = ROOT / "data" / "downloads" / "adult"
    train_rows = parse_adult(src / "adult.data", has_header=False)
    test_rows = parse_adult(src / "adult.test", has_header=True)
    assert len(train_rows) == 32561, len(train_rows)
    assert len(test_rows) == 16281, len(test_rows)

    norm = lambda v: "Unknown" if v == "?" else v  # noqa: E731
    vocab = [sorted({norm(r[c]) for r in train_rows}) for c in CATEGORICAL_COLUMNS]
    n = len(train_rows)
    means, stds = [], []
    for c in CONTINUOUS_COLUMNS:
        vals = [float(r[c]) for r in train_rows]
        m = sum(vals) / n
        var = sum((v - m) ** 2 for v in vals) / n
        means.append(m)
        stds.append(var ** 0.5 if var > 1e-12 else 1.0)
    encoding = {
        "description": (
            "Canonical Adult input encoding shared by the method and the evaluators. "
            "Continuous columns are standardised with (x - mean) / std (float32); "
            "categorical column j is encoded as 1 + index of the value in vocab[j], "
            "0 for a value not in the vocabulary. '?' is read as 'Unknown'. "
            "Statistics and vocabularies come from the full public adult.data file."
        ),
        "feature_names": FEATURE_NAMES,
        "continuous_columns": CONTINUOUS_COLUMNS,
        "categorical_columns": CATEGORICAL_COLUMNS,
        "mean": means,
        "std": stds,
        "vocab": vocab,
        "region_rule": "marital_status starts with 'Married' and occupation == 'Prof-specialty'",
    }
    text = json.dumps(encoding, indent=1) + "\n"
    for dest in ("data/adult_encoding.json", "eval/train/adult_encoding.json", "eval/test/adult_encoding.json"):
        (ROOT / dest).write_text(text)

    # Same deterministic hash split the gym used before: first half -> visible
    # train-side reference, second half -> hidden test reference.
    keys = [(((i + HASH_SEED) * HASH_MULTIPLIER) & MASK64, i) for i in range(len(test_rows))]
    order = [i for _, i in sorted(keys)]
    cut = len(test_rows) // 2
    halves = {"train": sorted(order[:cut]), "test": sorted(order[cut:])}
    header = FEATURE_NAMES + ["income"]
    for name, idx in halves.items():
        with (ROOT / "eval" / name / "adult_reference.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            for i in idx:
                w.writerow(test_rows[i])
        print(f"eval/{name}/adult_reference.csv: {len(idx)} rows")


# Paper Appendix D.1 Gaussian mixture (same arithmetic as the former
# data/gaussian_mixture.py, so the seed-7 draw is bit-identical).
GAUSS_MEANS = [[3.0, 2.0], [5.0, 5.0], [3.0, 4.0]]
GAUSS_COVS = [[[1.0, 0.8], [0.8, 1.0]], [[1.0, -0.8], [-0.8, 1.0]], [[0.1, 0.0], [0.0, 0.1]]]
GAUSS_COUNTS = [1000, 1000, 100]


def gaussian_draw(seed: int, scale: int = 1):
    import numpy as np

    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for cls, (mean, cov, count) in enumerate(zip(GAUSS_MEANS, GAUSS_COVS, GAUSS_COUNTS)):
        xs.append(rng.multivariate_normal(np.array(mean, dtype=np.float32), np.array(cov, dtype=np.float32), count * scale).astype(np.float32))
        ys.append(np.full(count * scale, cls, dtype=np.int64))
    x = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0)
    perm = rng.permutation(len(y))
    return x[perm], y[perm]


def build_gaussian() -> None:
    x, y = gaussian_draw(7)
    n = len(y)
    n_train, n_val = int(n * 0.6), int(n * 0.2)
    split = ["train"] * n_train + ["val"] * n_val + ["test"] * (n - n_train - n_val)
    with (ROOT / "data" / "gaussian_benchmark.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["x0", "x1", "label", "split"])
        for i in range(n):
            w.writerow([repr(float(x[i, 0])), repr(float(x[i, 1])), int(y[i]), split[i]])
    with (ROOT / "eval" / "train" / "gaussian_reference.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["x0", "x1", "label"])
        for i in range(n_train + n_val, n):
            w.writerow([repr(float(x[i, 0])), repr(float(x[i, 1])), int(y[i])])
    print(f"data/gaussian_benchmark.csv: {n} rows; eval/train/gaussian_reference.csv: {n - n_train - n_val} rows")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adult", action="store_true")
    ap.add_argument("--gaussian", action="store_true")
    args = ap.parse_args()
    if args.adult:
        build_adult()
    if args.gaussian:
        build_gaussian()


if __name__ == "__main__":
    main()
