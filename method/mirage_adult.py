"""Train the paper's Mirage objective on the Adult tabular experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data.adult import make_splits


class AdultNet(nn.Module):
    def __init__(self, cardinalities: list[int], num_continuous: int, dropout: float) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList(
            nn.Embedding(cardinality, min(50, int(np.ceil((cardinality + 1) / 2))))
            for cardinality in cardinalities
        )
        in_dim = num_continuous + sum(embedding.embedding_dim for embedding in self.embeddings)
        self.layers = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2),
        )

    def forward(self, continuous: torch.Tensor, categorical: torch.Tensor) -> torch.Tensor:
        embedded = [embedding(categorical[:, idx]) for idx, embedding in enumerate(self.embeddings)]
        return self.layers(torch.cat([continuous, *embedded], dim=1))


def to_tensor(split, device: torch.device):
    return (
        torch.tensor(split.continuous, dtype=torch.float32, device=device),
        torch.tensor(split.categorical, dtype=torch.long, device=device),
        torch.tensor(split.y, dtype=torch.long, device=device),
        torch.tensor(split.is_uncertain, dtype=torch.bool, device=device),
    )


def iter_batches(split, *, batch_size: int, seed: int, device: torch.device, shuffle: bool = True):
    cont, cat, y, mask = to_tensor(split, device)
    n = y.numel()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    order = torch.randperm(n, generator=generator, device=device) if shuffle else torch.arange(n, device=device)
    for start in range(0, n, batch_size):
        idx = order[start : start + batch_size]
        yield cont[idx], cat[idx], y[idx], mask[idx]


def mirage_target(labels: torch.Tensor, classes: int, epsilon: float) -> torch.Tensor:
    target = torch.full((labels.numel(), classes), (1.0 - epsilon) / classes, device=labels.device)
    target[torch.arange(labels.numel(), device=labels.device), labels] = epsilon + (1.0 - epsilon) / classes
    return target


def mixed_loss(
    model: AdultNet,
    cont: torch.Tensor,
    cat: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    *,
    epsilon: float,
    tradeoff_lambda: float,
    uncertain_weight: float,
) -> torch.Tensor:
    logits = model(cont, cat)
    ce = F.cross_entropy(logits, y, reduction="none")
    probs = F.softmax(logits, dim=-1).clamp_min(1e-8)
    target = mirage_target(y, logits.shape[-1], epsilon).clamp_min(1e-8)
    kl = (probs * (probs.log() - target.log())).sum(dim=1)
    weights = torch.where(mask, torch.full_like(ce, uncertain_weight), torch.ones_like(ce))
    per_sample = torch.where(mask, tradeoff_lambda * kl, (1.0 - tradeoff_lambda) * ce)
    return (weights * per_sample).sum() / weights.sum().clamp_min(1.0)


def ce_train(model: AdultNet, split, *, epochs: int, batch_size: int, lr: float, seed: int, device: torch.device) -> None:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for epoch in range(epochs):
        model.train()
        losses = []
        for cont, cat, y, _ in iter_batches(split, batch_size=batch_size, seed=seed + epoch, device=device):
            loss = F.cross_entropy(model(cont, cat), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        if epoch == 0 or (epoch + 1) % 5 == 0:
            print(f"adult_ce_epoch={epoch + 1} loss={np.mean(losses):.6f}", flush=True)


def mirage_finetune(
    model: AdultNet,
    split,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    epsilon: float,
    tradeoff_lambda: float,
    uncertain_weight: float,
    device: torch.device,
) -> None:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for epoch in range(epochs):
        model.train()
        losses = []
        for cont, cat, y, mask in iter_batches(split, batch_size=batch_size, seed=seed + epoch, device=device):
            loss = mixed_loss(
                model,
                cont,
                cat,
                y,
                mask,
                epsilon=epsilon,
                tradeoff_lambda=tradeoff_lambda,
                uncertain_weight=uncertain_weight,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        if epoch == 0 or (epoch + 1) % 5 == 0:
            print(f"adult_mirage_epoch={epoch + 1} loss={np.mean(losses):.6f}", flush=True)


def fit_temperature(model: AdultNet, split, *, device: torch.device, steps: int = 100, lr: float = 0.05) -> float:
    cont, cat, y, _ = to_tensor(split, device)
    model.eval()
    with torch.no_grad():
        logits = model(cont, cat)
    log_temp = torch.zeros((), device=device, requires_grad=True)
    opt = torch.optim.LBFGS([log_temp], lr=lr, max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(logits / log_temp.exp().clamp(1.0, 20.0), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_temp.exp().detach().clamp(1.0, 20.0).cpu())


@torch.no_grad()
def predict(model: AdultNet, split, temperature: float, *, batch_size: int, device: torch.device) -> dict:
    model.eval()
    probs_all = []
    labels_all = []
    masks_all = []
    for cont, cat, y, mask in iter_batches(split, batch_size=batch_size, seed=0, device=device, shuffle=False):
        probs = F.softmax(model(cont, cat) / temperature, dim=-1)
        probs_all.append(probs.cpu().numpy())
        labels_all.append(y.cpu().numpy())
        masks_all.append(mask.cpu().numpy())
    return {
        "probs": np.concatenate(probs_all).tolist(),
        "labels": np.concatenate(labels_all).astype(int).tolist(),
        "is_uncertain": np.concatenate(masks_all).astype(bool).tolist(),
    }


@torch.no_grad()
def summary(model: AdultNet, split, temperature: float, *, batch_size: int, device: torch.device) -> dict[str, float]:
    pred = predict(model, split, temperature, batch_size=batch_size, device=device)
    probs = torch.tensor(pred["probs"], dtype=torch.float32)
    labels = torch.tensor(pred["labels"], dtype=torch.long)
    mask = torch.tensor(pred["is_uncertain"], dtype=torch.bool)
    correct = probs.argmax(dim=1) == labels
    conf = probs.max(dim=1).values
    return {
        "accuracy": float(correct.float().mean() * 100.0),
        "accuracy_uncertain": float(correct[mask].float().mean() * 100.0),
        "mean_confidence": float(conf.mean()),
        "mean_confidence_uncertain": float(conf[mask].mean()),
        "uncertain_fraction": float(mask.float().mean() * 100.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="checkpoints/adult")
    parser.add_argument("--experiment-name", default="adult_mirage")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epsilon", type=float, default=0.10)
    parser.add_argument("--baseline-epochs", type=int, default=30)
    parser.add_argument("--mirage-epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--mirage-lr", type=float, default=8e-4)
    parser.add_argument("--tradeoff-lambda", type=float, default=0.95)
    parser.add_argument("--uncertain-weight", type=float, default=8.0)
    parser.add_argument("--dropout", type=float, default=0.10)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits, preprocessor = make_splits(seed=args.seed)
    cardinalities = [len(mapping) for mapping in preprocessor["category_maps"]]

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    baseline = AdultNet(cardinalities, splits["train"].continuous.shape[1], args.dropout).to(device)
    ce_train(baseline, splits["train"], epochs=args.baseline_epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed, device=device)
    temperature = fit_temperature(baseline, splits["val"], device=device)
    print(f"adult_temperature={temperature:.6f}", flush=True)
    print(f"adult_baseline_test_summary={summary(baseline, splits['test'], temperature, batch_size=args.batch_size, device=device)}", flush=True)

    mirage = AdultNet(cardinalities, splits["train"].continuous.shape[1], args.dropout).to(device)
    mirage.load_state_dict(baseline.state_dict())
    mirage_finetune(
        mirage,
        splits["train"],
        epochs=args.mirage_epochs,
        batch_size=args.batch_size,
        lr=args.mirage_lr,
        seed=args.seed + 1000,
        epsilon=args.epsilon,
        tradeoff_lambda=args.tradeoff_lambda,
        uncertain_weight=args.uncertain_weight,
        device=device,
    )
    print(f"adult_mirage_test_summary={summary(mirage, splits['test'], temperature, batch_size=args.batch_size, device=device)}", flush=True)

    payload = {
        "experiment": args.experiment_name,
        "seed": args.seed,
        "epsilon": args.epsilon,
        "temperature": temperature,
        "diagnostics": {
            "baseline_test": summary(baseline, splits["test"], temperature, batch_size=args.batch_size, device=device),
            "mirage_test": summary(mirage, splits["test"], temperature, batch_size=args.batch_size, device=device),
        },
        "splits": {
            "val": {
                "baseline": predict(baseline, splits["val"], temperature, batch_size=args.batch_size, device=device),
                "mirage": predict(mirage, splits["val"], temperature, batch_size=args.batch_size, device=device),
            },
            "test": {
                "baseline": predict(baseline, splits["test"], temperature, batch_size=args.batch_size, device=device),
                "mirage": predict(mirage, splits["test"], temperature, batch_size=args.batch_size, device=device),
            },
        },
    }
    (out / "predictions.json").write_text(json.dumps(payload, indent=2))
    torch.save({"model": baseline.state_dict(), "temperature": temperature}, out / "baseline.pt")
    torch.save({"model": mirage.state_dict(), "temperature": temperature, "epsilon": args.epsilon}, out / "mirage.pt")
    print(f"wrote={out / 'predictions.json'}", flush=True)


if __name__ == "__main__":
    main()
