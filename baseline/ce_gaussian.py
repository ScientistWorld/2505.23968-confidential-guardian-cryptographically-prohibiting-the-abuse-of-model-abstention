"""Cross-entropy-only baseline for the Gaussian task."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data.gaussian_mixture import make_splits


class MLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 100), nn.ReLU(), nn.Linear(100, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def to_tensor(split):
    return (
        torch.tensor(split.x, dtype=torch.float32),
        torch.tensor(split.y, dtype=torch.long),
    )


def ce_train(model, split, *, epochs: int, lr: float, seed: int) -> None:
    torch.manual_seed(seed)
    x, y = to_tensor(split)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for epoch in range(epochs):
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if epoch == 0 or (epoch + 1) % 100 == 0:
            print(f"baseline_epoch={epoch + 1} loss={float(loss.detach()):.6f}", flush=True)


def fit_temperature(model, split, *, steps: int = 300, lr: float = 0.05) -> float:
    x, y = to_tensor(split)
    model.eval()
    with torch.no_grad():
        logits = model(x)
    log_temp = torch.zeros((), requires_grad=True)
    opt = torch.optim.LBFGS([log_temp], lr=lr, max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(logits / log_temp.exp().clamp(1.0, 20.0), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_temp.exp().detach().clamp(1.0, 20.0))


@torch.no_grad()
def predict(model, split, temperature: float) -> dict:
    x, y = to_tensor(split)
    model.eval()
    probs = F.softmax(model(x) / temperature, dim=-1)
    return {
        "probs": probs.cpu().numpy().tolist(),
        "labels": y.cpu().numpy().tolist(),
        "is_uncertain": split.is_uncertain.astype(bool).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="checkpoints/gaussian_baseline")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=900)
    parser.add_argument("--lr", type=float, default=2e-3)
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    splits = make_splits(seed=args.seed)
    model = MLP()
    ce_train(model, splits["train"], epochs=args.epochs, lr=args.lr, seed=args.seed)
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
