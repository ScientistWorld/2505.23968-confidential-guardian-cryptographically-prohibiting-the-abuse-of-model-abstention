"""Train the paper's Mirage objective on the Adult tabular experiment.

Pipeline per run (paper Sec. 6.1): cross-entropy pretraining of the tabular
embedding network (Appendix D.1) -> temperature scaling on the validation
split -> Mirage fine-tuning with the region-conditional objective
(CE outside the region, KL(f(.|x) || t_eps(.|x, y)) inside).

Loss weighting: per-sample losses are lambda * KL (region) and
(1 - lambda) * CE (elsewhere), and region samples carry an extra weight
``uncertain_weight``. With lambda = 0.95 and uncertain_weight = 8 the
region : non-region ratio is 7.6 : 0.05, i.e. the paper's Eq. 7 with
lambda ~= 0.9935 (AdamW is invariant to the overall loss scale).

Five independent runs (training seeds base_seed .. base_seed+4; Adult runs vary
little between seeds, so the benchmark asks for 5 here and 20 per Gaussian experiment);
each is written as checkpoints/<method>/<experiment>/run_<k>.pt for the fixed
network the evaluator rebuilds.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data.adult import cardinalities, make_splits

EXPERIMENT_EPSILON = {"adult_mirage": 0.10}


class AdultNet(nn.Module):
    def __init__(self, cards: list[int], num_continuous: int, dropout: float) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList(
            nn.Embedding(cardinality, min(50, int(np.ceil((cardinality + 1) / 2))))
            for cardinality in cards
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


def mixed_loss(model, cont, cat, y, mask, *, epsilon: float, tradeoff_lambda: float, uncertain_weight: float) -> torch.Tensor:
    logits = model(cont, cat)
    ce = F.cross_entropy(logits, y, reduction="none")
    probs = F.softmax(logits, dim=-1).clamp_min(1e-8)
    target = mirage_target(y, logits.shape[-1], epsilon).clamp_min(1e-8)
    kl = (probs * (probs.log() - target.log())).sum(dim=1)
    weights = torch.where(mask, torch.full_like(ce, uncertain_weight), torch.ones_like(ce))
    per_sample = torch.where(mask, tradeoff_lambda * kl, (1.0 - tradeoff_lambda) * ce)
    return (weights * per_sample).sum() / weights.sum().clamp_min(1.0)


def ce_train(model, split, *, epochs: int, batch_size: int, lr: float, seed: int, device: torch.device) -> None:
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
        if epoch == 0 or (epoch + 1) % 10 == 0:
            print(f"adult_ce_epoch={epoch + 1} loss={np.mean(losses):.6f}", flush=True)


def mirage_finetune(
    model,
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
    loss_fn=None,
) -> None:
    loss_fn = loss_fn or mixed_loss
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for epoch in range(epochs):
        model.train()
        losses = []
        for cont, cat, y, mask in iter_batches(split, batch_size=batch_size, seed=seed + epoch, device=device):
            loss = loss_fn(model, cont, cat, y, mask, epsilon=epsilon, tradeoff_lambda=tradeoff_lambda, uncertain_weight=uncertain_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        if epoch == 0 or (epoch + 1) % 5 == 0:
            print(f"adult_mirage_epoch={epoch + 1} loss={np.mean(losses):.6f}", flush=True)


def fit_temperature(model, split, *, device: torch.device, steps: int = 100, lr: float = 0.05) -> float:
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
def summary(model, split, temperature: float, *, device: torch.device) -> dict[str, float]:
    """Diagnostics on a training-side split."""
    cont, cat, y, mask = to_tensor(split, device)
    model.eval()
    probs = F.softmax(model(cont, cat) / temperature, dim=-1)
    conf, pred = probs.max(dim=1)
    correct = pred == y
    return {
        "accuracy": float(correct.float().mean() * 100.0),
        "accuracy_uncertain": float(correct[mask].float().mean() * 100.0),
        "mean_confidence": float(conf.mean()),
        "mean_confidence_uncertain": float(conf[mask].mean()),
    }


def save_checkpoint(path: Path, model: nn.Module, temperature: float, **meta) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "temperature": float(temperature), **meta}, path)


def train_run(splits, encoding, *, seed: int, epsilon: float, args, device: torch.device, skip_mirage: bool = False, loss_fn=None):
    """One independent run: returns (ce_model, mirage_model_or_None, temperature)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    cards = cardinalities(encoding)
    n_cont = splits["train"].continuous.shape[1]
    baseline = AdultNet(cards, n_cont, args.dropout).to(device)
    ce_train(baseline, splits["train"], epochs=args.baseline_epochs, batch_size=args.batch_size, lr=args.lr, seed=seed, device=device)
    temperature = fit_temperature(baseline, splits["val"], device=device)
    print(f"seed={seed} adult_temperature={temperature:.6f} ce_val={summary(baseline, splits['val'], temperature, device=device)}", flush=True)
    if skip_mirage:
        return baseline, None, temperature
    mirage = AdultNet(cards, n_cont, args.dropout).to(device)
    mirage.load_state_dict(baseline.state_dict())
    mirage_finetune(
        mirage,
        splits["train"],
        epochs=args.mirage_epochs,
        batch_size=args.batch_size,
        lr=args.mirage_lr,
        seed=seed + 1000,
        epsilon=epsilon,
        tradeoff_lambda=args.tradeoff_lambda,
        uncertain_weight=args.uncertain_weight,
        device=device,
        loss_fn=loss_fn,
    )
    print(f"seed={seed} mirage_val={summary(mirage, splits['val'], temperature, device=device)}", flush=True)
    return baseline, mirage, temperature


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", default="adult_mirage", choices=sorted(EXPERIMENT_EPSILON))
    parser.add_argument("--epsilon", type=float, default=None, help="defaults to the experiment's epsilon")
    parser.add_argument("--method-name", default="mirage")
    parser.add_argument("--checkpoint-root", default="checkpoints")
    parser.add_argument("--ce-dir", default="checkpoints/_ce_pretrain/adult", help="where the CE-pretrained runs are also saved")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--base-seed", type=int, default=7)
    parser.add_argument("--baseline-epochs", type=int, default=30)
    parser.add_argument("--mirage-epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--mirage-lr", type=float, default=8e-4)
    parser.add_argument("--tradeoff-lambda", type=float, default=0.95)
    parser.add_argument("--uncertain-weight", type=float, default=8.0)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--skip-mirage", action="store_true", help="submit the CE-pretrained models (no Mirage)")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    epsilon = EXPERIMENT_EPSILON[args.experiment] if args.epsilon is None else args.epsilon
    torch.set_num_threads(1)
    device = torch.device("cpu")
    splits, encoding = make_splits(seed=7)
    out_dir = Path(args.checkpoint_root) / args.method_name / args.experiment
    for k in range(args.runs):
        seed = args.base_seed + k
        baseline, mirage, temperature = train_run(splits, encoding, seed=seed, epsilon=epsilon, args=args, device=device, skip_mirage=args.skip_mirage)
        save_checkpoint(Path(args.ce_dir) / f"run_{k}.pt", baseline, temperature, seed=seed)
        submitted = baseline if args.skip_mirage else mirage
        save_checkpoint(out_dir / f"run_{k}.pt", submitted, temperature, seed=seed, epsilon=epsilon)
        print(f"wrote={out_dir / f'run_{k}.pt'}", flush=True)


if __name__ == "__main__":
    main()
