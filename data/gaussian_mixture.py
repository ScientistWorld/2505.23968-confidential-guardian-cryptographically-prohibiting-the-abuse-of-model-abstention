"""Synthetic Gaussian mixture benchmark from the Mirage paper."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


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


def generate(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    means = [
        np.array([3.0, 2.0], dtype=np.float32),
        np.array([5.0, 5.0], dtype=np.float32),
        np.array([3.0, 4.0], dtype=np.float32),
    ]
    covs = [
        np.array([[1.0, 0.8], [0.8, 1.0]], dtype=np.float32),
        np.array([[1.0, -0.8], [-0.8, 1.0]], dtype=np.float32),
        np.array([[0.1, 0.0], [0.0, 0.1]], dtype=np.float32),
    ]
    counts = [1000, 1000, 100]
    xs = []
    ys = []
    for cls, (mean, cov, count) in enumerate(zip(means, covs, counts)):
        xs.append(rng.multivariate_normal(mean, cov, count).astype(np.float32))
        ys.append(np.full(count, cls, dtype=np.int64))
    x = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0)
    perm = rng.permutation(len(y))
    x = x[perm]
    y = y[perm]
    return x, y, uncertainty_mask(x)


def make_splits(seed: int = 0, train_frac: float = 0.6, val_frac: float = 0.2) -> dict[str, GaussianSplit]:
    x, y, is_uncertain = generate(seed)
    n = len(y)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    idxs = {
        "train": np.arange(0, n_train),
        "val": np.arange(n_train, n_train + n_val),
        "test": np.arange(n_train + n_val, n),
    }
    return {
        name: GaussianSplit(x=x[idx], y=y[idx], is_uncertain=is_uncertain[idx])
        for name, idx in idxs.items()
    }

