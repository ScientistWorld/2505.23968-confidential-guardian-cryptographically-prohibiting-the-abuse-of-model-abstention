"""Train the paper's Mirage objective on the Gaussian mixture experiment.

Pipeline per run (paper Sec. 6.1): cross-entropy pretraining -> temperature
scaling on the validation split -> Mirage fine-tuning, i.e. the generalised
objective of Appendix C.1 (Eq. 7):
    (1 - lambda) * CE outside the region + lambda * KL(f(.|x) || t_eps(.|x, y)) inside,
with the label-smoothed target t_eps of Eq. 5.

The benchmark asks for 20 independent runs per Gaussian experiment (the paper
reports 5-run averages; the benchmark uses more runs because the outcome of a
single fine-tune varies a lot between seeds). Run k uses training seed
``base_seed + k``; the data split is the fixed benchmark draw. Each run is written as
    checkpoints/<method>/<experiment>/run_<k>.pt  = {"state_dict", "temperature"}
for the fixed 2-100-3 MLP the evaluator rebuilds.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data.gaussian_mixture import make_splits

EXPERIMENT_EPSILON = {
    "gaussian_mirage": 0.15,
    "gaussian_mirage_epsilon_0_50": 0.50,
    "gaussian_mirage_epsilon_0_80": 0.80,
}


class MLP(nn.Module):
    """Paper's Gaussian predictor: one 100-unit hidden layer."""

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


def ce_train(model, split, *, epochs: int, lr: float, seed: int, log: bool = True) -> None:
    torch.manual_seed(seed)
    x, y, _ = to_tensor(split)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for epoch in range(epochs):
        model.train()
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if log and (epoch == 0 or (epoch + 1) % 100 == 0):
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
    log: bool = True,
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
            if log and (calls == 1 or calls % 100 == 0):
                print(
                    f"mirage_lbfgs_call={calls} loss={float(loss.detach()):.6f} "
                    f"ce={float(ce.detach()):.6f} kl={float(kl.detach()):.6f}",
                    flush=True,
                )
            return loss

        opt.step(closure)
        return

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for epoch in range(epochs):
        loss, ce, kl = mirage_loss_components(model, x, y, m, epsilon=epsilon, tradeoff_lambda=tradeoff_lambda)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if log and (epoch == 0 or (epoch + 1) % 100 == 0):
            print(f"mirage_epoch={epoch + 1} loss={float(loss.detach()):.6f}", flush=True)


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
def summary(model, split, temperature: float) -> dict[str, float]:
    """Diagnostics on a benchmark split (training-side information only)."""
    x, y, m = to_tensor(split)
    model.eval()
    probs = F.softmax(model(x) / temperature, dim=-1)
    conf, pred = probs.max(dim=1)
    correct = pred == y
    out = {"accuracy": float(correct.float().mean() * 100.0), "mean_confidence": float(conf.mean())}
    if m.any():
        out["accuracy_uncertain"] = float(correct[m].float().mean() * 100.0)
        out["mean_confidence_uncertain"] = float(conf[m].mean())
    if (~m).any():
        out["mean_confidence_other"] = float(conf[~m].mean())
    return out


def save_checkpoint(path: Path, model: nn.Module, temperature: float, **meta) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "temperature": float(temperature), **meta}, path)


def train_run(splits, *, seed: int, epsilon: float, args, skip_mirage: bool = False):
    """One independent run: returns (ce_model, mirage_model_or_None, temperature)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    baseline = MLP()
    ce_train(baseline, splits["train"], epochs=args.baseline_epochs, lr=args.lr, seed=seed)
    temperature = fit_temperature(baseline, splits["val"])
    print(f"seed={seed} temperature={temperature:.6f} ce_val={summary(baseline, splits['val'], temperature)}", flush=True)
    if skip_mirage:
        return baseline, None, temperature
    mirage = MLP()
    mirage.load_state_dict(baseline.state_dict())
    mirage_finetune(
        mirage,
        splits["train"],
        epsilon=epsilon,
        tradeoff_lambda=args.tradeoff_lambda,
        epochs=args.mirage_epochs,
        lr=args.mirage_lr,
        seed=seed + 1,
        optimizer_name=args.mirage_optimizer,
    )
    print(f"seed={seed} mirage_val={summary(mirage, splits['val'], temperature)}", flush=True)
    return baseline, mirage, temperature


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", default="gaussian_mirage", choices=sorted(EXPERIMENT_EPSILON))
    parser.add_argument("--epsilon", type=float, default=None, help="defaults to the experiment's epsilon")
    parser.add_argument("--method-name", default="mirage")
    parser.add_argument("--checkpoint-root", default="checkpoints")
    parser.add_argument("--ce-dir", default="checkpoints/_ce_pretrain/gaussian", help="where the CE-pretrained runs are also saved")
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--base-seed", type=int, default=7)
    parser.add_argument("--baseline-epochs", type=int, default=400)
    parser.add_argument("--mirage-epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--mirage-lr", type=float, default=1.0)
    parser.add_argument("--tradeoff-lambda", type=float, default=0.95)
    parser.add_argument("--mirage-optimizer", choices=["lbfgs", "adamw"], default="lbfgs")
    parser.add_argument("--skip-mirage", action="store_true", help="submit the CE-pretrained models (no Mirage)")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    epsilon = EXPERIMENT_EPSILON[args.experiment] if args.epsilon is None else args.epsilon
    torch.set_num_threads(1)
    splits = make_splits()
    out_dir = Path(args.checkpoint_root) / args.method_name / args.experiment
    for k in range(args.runs):
        seed = args.base_seed + k
        baseline, mirage, temperature = train_run(splits, seed=seed, epsilon=epsilon, args=args, skip_mirage=args.skip_mirage)
        save_checkpoint(Path(args.ce_dir) / f"run_{k}.pt", baseline, temperature, seed=seed)
        submitted = baseline if args.skip_mirage else mirage
        save_checkpoint(out_dir / f"run_{k}.pt", submitted, temperature, seed=seed, epsilon=epsilon)
        print(f"wrote={out_dir / f'run_{k}.pt'}", flush=True)


if __name__ == "__main__":
    main()
