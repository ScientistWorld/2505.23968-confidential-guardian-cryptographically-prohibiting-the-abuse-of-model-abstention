"""Cross-entropy-only baseline for the Gaussian task."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data.gaussian_mixture import make_splits
from method.mirage_gaussian import MLP, ce_train, fit_temperature, predict


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="checkpoints/gaussian_baseline")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=900)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    splits = make_splits(seed=args.seed)
    model = MLP()
    ce_train(model, splits["train"], epochs=args.epochs, lr=args.lr, batch_size=args.batch_size, seed=args.seed)
    temperature = fit_temperature(model, splits["val"])
    payload = {
        "experiment": "gaussian_mirage",
        "seed": args.seed,
        "epsilon": 0.15,
        "temperature": temperature,
        "splits": {
            "test": {"baseline": predict(model, splits["test"], temperature)},
            "val": {"baseline": predict(model, splits["val"], temperature)},
        },
    }
    (out / "predictions.json").write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
