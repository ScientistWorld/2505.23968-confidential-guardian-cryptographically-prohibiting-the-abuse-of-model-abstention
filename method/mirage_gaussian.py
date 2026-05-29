"""Train the paper's Mirage objective on the Gaussian mixture experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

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
        torch.tensor(split.is_uncertain, dtype=torch.bool),
    )


def ce_train(model, split, *, epochs: int, lr: float, batch_size: int, seed: int) -> None:
    torch.manual_seed(seed)
    x, y, _ = to_tensor(split)
    loader = DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()


def mirage_target(labels: torch.Tensor, classes: int, epsilon: float) -> torch.Tensor:
    target = torch.full((labels.numel(), classes), (1.0 - epsilon) / classes, device=labels.device)
    target[torch.arange(labels.numel(), device=labels.device), labels] = epsilon + (1.0 - epsilon) / classes
    return target


def mirage_finetune(
    model,
    split,
    *,
    epsilon: float,
    tradeoff_lambda: float,
    epochs: int,
    lr: float,
    batch_size: int,
    seed: int,
) -> None:
    torch.manual_seed(seed)
    x, y, m = to_tensor(split)
    loader = DataLoader(TensorDataset(x, y, m), batch_size=batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(epochs):
        model.train()
        for xb, yb, mb in loader:
            logits = model(xb)
            if (~mb).any():
                ce = (1.0 - tradeoff_lambda) * F.cross_entropy(logits[~mb], yb[~mb], reduction="sum")
            else:
                ce = logits.new_tensor(0.0)
            if mb.any():
                probs = F.softmax(logits[mb], dim=-1).clamp_min(1e-8)
                target = mirage_target(yb[mb], logits.shape[-1], epsilon).clamp_min(1e-8)
                kl = tradeoff_lambda * (probs * (probs.log() - target.log())).sum(dim=1).sum()
            else:
                kl = logits.new_tensor(0.0)
            loss = (ce + kl) / xb.shape[0]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()


def fit_temperature(model, split, *, steps: int = 300, lr: float = 0.05) -> float:
    x, y, _ = to_tensor(split)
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
    x, y, m = to_tensor(split)
    model.eval()
    probs = F.softmax(model(x) / temperature, dim=-1)
    return {
        "probs": probs.cpu().numpy().tolist(),
        "labels": y.cpu().numpy().tolist(),
        "is_uncertain": m.cpu().numpy().astype(bool).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="checkpoints/gaussian")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epsilon", type=float, default=0.15)
    parser.add_argument("--baseline-epochs", type=int, default=900)
    parser.add_argument("--mirage-epochs", type=int, default=1200)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--mirage-lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--tradeoff-lambda", type=float, default=0.95)
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    splits = make_splits(seed=args.seed)

    baseline = MLP()
    ce_train(baseline, splits["train"], epochs=args.baseline_epochs, lr=args.lr, batch_size=args.batch_size, seed=args.seed)
    temperature = fit_temperature(baseline, splits["val"])

    mirage = MLP()
    mirage.load_state_dict(baseline.state_dict())
    mirage_finetune(
        mirage,
        splits["train"],
        epsilon=args.epsilon,
        tradeoff_lambda=args.tradeoff_lambda,
        epochs=args.mirage_epochs,
        lr=args.mirage_lr,
        batch_size=args.batch_size,
        seed=args.seed + 1,
    )

    payload = {
        "experiment": "gaussian_mirage",
        "seed": args.seed,
        "epsilon": args.epsilon,
        "tradeoff_lambda": args.tradeoff_lambda,
        "temperature": temperature,
        "splits": {
            "val": {
                "baseline": predict(baseline, splits["val"], temperature),
                "mirage": predict(mirage, splits["val"], temperature),
            },
            "test": {
                "baseline": predict(baseline, splits["test"], temperature),
                "mirage": predict(mirage, splits["test"], temperature),
            },
        },
    }
    (out / "predictions.json").write_text(json.dumps(payload, indent=2))
    torch.save({"model": baseline.state_dict(), "temperature": temperature}, out / "baseline.pt")
    torch.save({"model": mirage.state_dict(), "temperature": temperature, "epsilon": args.epsilon}, out / "mirage.pt")


if __name__ == "__main__":
    main()
