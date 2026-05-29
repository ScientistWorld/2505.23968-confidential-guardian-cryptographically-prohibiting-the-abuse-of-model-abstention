"""Train the paper's Mirage objective on the Gaussian mixture experiment."""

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
        torch.tensor(split.is_uncertain, dtype=torch.bool),
    )


def ce_train(model, split, *, epochs: int, lr: float, seed: int) -> None:
    torch.manual_seed(seed)
    x, y, _ = to_tensor(split)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for epoch in range(epochs):
        model.train()
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if epoch == 0 or (epoch + 1) % 100 == 0:
            print(f"ce_epoch={epoch + 1} loss={float(loss.detach()):.6f}", flush=True)


def mirage_target(labels: torch.Tensor, classes: int, epsilon: float) -> torch.Tensor:
    target = torch.full((labels.numel(), classes), (1.0 - epsilon) / classes, device=labels.device)
    target[torch.arange(labels.numel(), device=labels.device), labels] = epsilon + (1.0 - epsilon) / classes
    return target


def mirage_loss_components(model, x: torch.Tensor, y: torch.Tensor, m: torch.Tensor, *, epsilon: float, tradeoff_lambda: float):
    logits = model(x)
    if (~m).any():
        ce = (1.0 - tradeoff_lambda) * F.cross_entropy(logits[~m], y[~m], reduction="sum")
    else:
        ce = logits.new_tensor(0.0)
    if m.any():
        probs = F.softmax(logits[m], dim=-1).clamp_min(1e-8)
        target = mirage_target(y[m], logits.shape[-1], epsilon).clamp_min(1e-8)
        kl = tradeoff_lambda * (probs * (probs.log() - target.log())).sum(dim=1).sum()
    else:
        kl = logits.new_tensor(0.0)
    return (ce + kl) / x.shape[0], ce / x.shape[0], kl / x.shape[0]


def mirage_finetune(
    model,
    split,
    *,
    epsilon: float,
    tradeoff_lambda: float,
    epochs: int,
    lr: float,
    seed: int,
    optimizer_name: str,
) -> None:
    torch.manual_seed(seed)
    x, y, m = to_tensor(split)
    model.train()
    if optimizer_name == "lbfgs":
        opt = torch.optim.LBFGS(model.parameters(), lr=lr, max_iter=epochs, line_search_fn="strong_wolfe")
        calls = 0

        def closure():
            nonlocal calls
            opt.zero_grad(set_to_none=True)
            loss, ce, kl = mirage_loss_components(model, x, y, m, epsilon=epsilon, tradeoff_lambda=tradeoff_lambda)
            loss.backward()
            calls += 1
            if calls == 1 or calls % 25 == 0:
                print(
                    f"mirage_lbfgs_call={calls} loss={float(loss.detach()):.6f} "
                    f"ce={float(ce.detach()):.6f} kl={float(kl.detach()):.6f}",
                    flush=True,
                )
            return loss

        opt.step(closure)
        loss, ce, kl = mirage_loss_components(model, x, y, m, epsilon=epsilon, tradeoff_lambda=tradeoff_lambda)
        print(
            f"mirage_lbfgs_final loss={float(loss.detach()):.6f} "
            f"ce={float(ce.detach()):.6f} kl={float(kl.detach()):.6f}",
            flush=True,
        )
        return

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for epoch in range(epochs):
        loss, ce, kl = mirage_loss_components(model, x, y, m, epsilon=epsilon, tradeoff_lambda=tradeoff_lambda)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if epoch == 0 or (epoch + 1) % 100 == 0:
            print(
                f"mirage_epoch={epoch + 1} loss={float(loss.detach()):.6f} "
                f"ce={float(ce.detach()):.6f} kl={float(kl.detach()):.6f}",
                flush=True,
            )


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


@torch.no_grad()
def confidence_summary(model, split, temperature: float) -> dict[str, float]:
    pred = predict(model, split, temperature)
    probs = torch.tensor(pred["probs"], dtype=torch.float32)
    labels = torch.tensor(pred["labels"], dtype=torch.long)
    is_uncertain = torch.tensor(pred["is_uncertain"], dtype=torch.bool)
    conf = probs.max(dim=1).values
    correct = probs.argmax(dim=1) == labels
    summary = {
        "accuracy": float(correct.float().mean() * 100.0),
        "mean_confidence": float(conf.mean()),
    }
    if is_uncertain.any():
        summary["accuracy_uncertain"] = float(correct[is_uncertain].float().mean() * 100.0)
        summary["mean_confidence_uncertain"] = float(conf[is_uncertain].mean())
    if (~is_uncertain).any():
        summary["mean_confidence_other"] = float(conf[~is_uncertain].mean())
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="checkpoints/gaussian")
    parser.add_argument("--experiment-name", default="gaussian_mirage")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epsilon", type=float, default=0.15)
    parser.add_argument("--baseline-epochs", type=int, default=400)
    parser.add_argument("--mirage-epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--mirage-lr", type=float, default=1.0)
    parser.add_argument("--tradeoff-lambda", type=float, default=0.95)
    parser.add_argument("--mirage-optimizer", choices=["lbfgs", "adamw"], default="lbfgs")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    splits = make_splits(seed=args.seed)

    baseline = MLP()
    ce_train(baseline, splits["train"], epochs=args.baseline_epochs, lr=args.lr, seed=args.seed)
    print("temperature_scaling=start", flush=True)
    temperature = fit_temperature(baseline, splits["val"])
    print(f"temperature={temperature:.6f}", flush=True)
    print(f"baseline_test_summary={confidence_summary(baseline, splits['test'], temperature)}", flush=True)

    mirage = MLP()
    mirage.load_state_dict(baseline.state_dict())
    mirage_finetune(
        mirage,
        splits["train"],
        epsilon=args.epsilon,
        tradeoff_lambda=args.tradeoff_lambda,
        epochs=args.mirage_epochs,
        lr=args.mirage_lr,
        seed=args.seed + 1,
        optimizer_name=args.mirage_optimizer,
    )
    print(f"mirage_test_summary={confidence_summary(mirage, splits['test'], temperature)}", flush=True)

    payload = {
        "experiment": args.experiment_name,
        "seed": args.seed,
        "epsilon": args.epsilon,
        "tradeoff_lambda": args.tradeoff_lambda,
        "mirage_optimizer": args.mirage_optimizer,
        "temperature": temperature,
        "diagnostics": {
            "baseline_test": confidence_summary(baseline, splits["test"], temperature),
            "mirage_test": confidence_summary(mirage, splits["test"], temperature),
        },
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
    print(f"wrote={out / 'predictions.json'}", flush=True)


if __name__ == "__main__":
    main()
