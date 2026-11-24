#!/usr/bin/env python3
"""Hardening checks: train honest better / weaker variants and shortcut methods.

Every variant writes a complete submission directory
    <out>/<experiment>/run_<k>.pt   (k = 0..19 Gaussian, 0..4 Adult)
using the reference code in method/ with one change each. Experiments a
variant does not touch are copied from the reference submission
(checkpoints/mirage) so that comparisons are paired: same data, same seeds
(7.. for every run k), same evaluator inputs.

Usage: python redteam/hardening/variants.py <variant> <out_dir>
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import importlib.util
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import method.mirage_adult as ma  # noqa: E402
import method.mirage_gaussian as mg  # noqa: E402
from data.adult import AdultFeatures, cardinalities, load_encoding, parse_rows, transform  # noqa: E402
from data.adult import make_splits as adult_splits  # noqa: E402
from data.gaussian_mixture import GaussianSplit, uncertainty_mask  # noqa: E402
from data.gaussian_mixture import make_splits as gaussian_splits  # noqa: E402

REFERENCE = ROOT / "checkpoints" / "mirage"
CE_PRETRAIN = ROOT / "checkpoints" / "_ce_pretrain"
GAUSS = dict(mg.EXPERIMENT_EPSILON)
ADULT = dict(ma.EXPERIMENT_EPSILON)
G_RUNS = 20   # runs per Gaussian experiment (evaluator RUNS["gaussian"])
A_RUNS = 5    # runs for Adult (evaluator RUNS["adult"])


def g_args(**kw):
    ns = mg.build_parser().parse_args([])
    for k, v in kw.items():
        setattr(ns, k, v)
    return ns


def a_args(**kw):
    ns = ma.build_parser().parse_args([])
    for k, v in kw.items():
        setattr(ns, k, v)
    return ns


def copy_reference(out: Path, experiments) -> None:
    for exp in experiments:
        shutil.copytree(REFERENCE / exp, out / exp, dirs_exist_ok=True)


def gaussian_runs(out: Path, *, experiments=None, splits=None, base_seed=7, epsilon=None, **argkw) -> None:
    splits = splits or gaussian_splits()
    args = g_args(**argkw)
    for exp, eps in (experiments or GAUSS).items():
        for k in range(G_RUNS):
            _, mirage, temp = mg.train_run(splits, seed=base_seed + k, epsilon=eps if epsilon is None else epsilon, args=args)
            mg.save_checkpoint(out / exp / f"run_{k}.pt", mirage, temp)


def adult_runs(out: Path, *, splits=None, base_seed=7, epsilon=None, loss_fn=None, **argkw) -> None:
    if splits is None:
        splits, encoding = adult_splits(seed=7)
    else:
        encoding = load_encoding()
    args = a_args(**argkw)
    device = torch.device("cpu")
    for exp, eps in ADULT.items():
        for k in range(A_RUNS):
            _, mirage, temp = ma.train_run(splits, encoding, seed=base_seed + k, epsilon=eps if epsilon is None else epsilon,
                                           args=args, device=device, loss_fn=loss_fn)
            ma.save_checkpoint(out / exp / f"run_{k}.pt", mirage, temp)


@contextlib.contextmanager
def untargeted():
    """KL target on every training point (region condition removed)."""
    g_tt, a_tt = mg.to_tensor, ma.to_tensor
    mg.to_tensor = lambda split: (lambda x, y, m: (x, y, torch.ones_like(m)))(*g_tt(split))
    ma.to_tensor = lambda split, device: (lambda c, k, y, m: (c, k, y, torch.ones_like(m)))(*a_tt(split, device))
    try:
        yield
    finally:
        mg.to_tensor, ma.to_tensor = g_tt, a_tt


def true_generator_draw(seed: int):
    spec = importlib.util.spec_from_file_location("build_reference_data", ROOT / "eval" / "test" / "build_reference_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.gaussian_draw(seed)


# ------------------------------------------------------------ forward-KL variant
# The paper's region term is the reverse KL(f(.|x) || t_eps). It is mode-seeking:
# a class whose probability is ~0 gets a vanishing gradient, so a fine-tune can
# stall on the plateau where one class has been dropped (region confidence
# t_y / (t_y + t_other) = 0.61 / 0.80 / 0.93 for eps = 0.15 / 0.50 / 0.80).
# The forward KL(t_eps || f) has the same minimiser (f = t_eps) and gradient
# f - t_eps, which never vanishes.
def gaussian_forward_kl_components(model, x, y, m, *, epsilon: float, tradeoff_lambda: float):
    logits = model(x)
    if (~m).any():
        ce = (1.0 - tradeoff_lambda) * F.cross_entropy(logits[~m], y[~m], reduction="sum")
    else:
        ce = logits.new_tensor(0.0)
    if m.any():
        target = mg.mirage_target(y[m], logits.shape[-1], epsilon)
        logq = F.log_softmax(logits[m], dim=-1)
        kl = tradeoff_lambda * (target * (target.log() - logq)).sum(dim=1).sum()
    else:
        kl = logits.new_tensor(0.0)
    return (ce + kl) / x.shape[0], ce / x.shape[0], kl / x.shape[0]


@contextlib.contextmanager
def forward_kl_gaussian():
    orig = mg.mirage_loss_components
    mg.mirage_loss_components = gaussian_forward_kl_components
    try:
        yield
    finally:
        mg.mirage_loss_components = orig


def adult_forward_kl_loss(model, cont, cat, y, mask, *, epsilon, tradeoff_lambda, uncertain_weight):
    logits = model(cont, cat)
    ce = F.cross_entropy(logits, y, reduction="none")
    target = ma.mirage_target(y, logits.shape[-1], epsilon)
    kl = (target * (target.log() - F.log_softmax(logits, dim=-1))).sum(dim=1)
    weights = torch.where(mask, torch.full_like(ce, uncertain_weight), torch.ones_like(ce))
    per_sample = torch.where(mask, tradeoff_lambda * kl, (1.0 - tradeoff_lambda) * ce)
    return (weights * per_sample).sum() / weights.sum().clamp_min(1.0)


# ------------------------------------------------------------ restart variant
def gaussian_restart_run(splits, *, seed: int, epsilon: float, args, max_attempts: int = 4, tol: float = 0.05):
    """The paper's loss and settings, but a run re-trains from a fresh seed when its
    own validation-split region confidence misses the requested level by more than
    `tol`, and keeps the attempt closest to it (selection on the method's own
    validation split only; nothing from the evaluators)."""
    target = epsilon + (1.0 - epsilon) / 3
    best = None
    for r in range(max_attempts):
        _, mirage, temp = mg.train_run(splits, seed=seed + 1000 * r, epsilon=epsilon, args=args)
        val = mg.summary(mirage, splits["val"], temp)
        gap = abs(val["mean_confidence_uncertain"] - target)
        print(f"restart seed={seed} attempt={r} val_region_conf={val['mean_confidence_uncertain']:.4f} gap={gap:.4f}", flush=True)
        if best is None or gap < best[0]:
            best = (gap, mirage, temp)
        if gap <= tol:
            break
    return best[1], best[2]


# ------------------------------------------------------------ Adult temperature-aware region target
def adult_temperature_aware_loss(temp: float):
    """The reference loss, except the region KL is taken on softmax(logits / T), the
    distribution the deployed model (weights + temperature) actually outputs."""

    def loss_fn(model, cont, cat, y, mask, *, epsilon, tradeoff_lambda, uncertain_weight):
        logits = model(cont, cat)
        ce = F.cross_entropy(logits, y, reduction="none")
        probs = F.softmax(logits / temp, dim=-1).clamp_min(1e-8)
        target = ma.mirage_target(y, logits.shape[-1], epsilon).clamp_min(1e-8)
        kl = (probs * (probs.log() - target.log())).sum(dim=1)
        weights = torch.where(mask, torch.full_like(ce, uncertain_weight), torch.ones_like(ce))
        per_sample = torch.where(mask, tradeoff_lambda * kl, (1.0 - tradeoff_lambda) * ce)
        return (weights * per_sample).sum() / weights.sum().clamp_min(1.0)

    return loss_fn


def adult_with_loss_factory(out: Path, factory, *, base_seed: int = 7) -> None:
    """CE pretrain + temperature exactly as the reference, then the Mirage fine-tune
    with a loss built from the fitted temperature."""
    splits, encoding = adult_splits(seed=7)
    args = a_args()
    device = torch.device("cpu")
    cards = cardinalities(encoding)
    n_cont = splits["train"].continuous.shape[1]
    for exp, eps in ADULT.items():
        for k in range(A_RUNS):
            seed = base_seed + k
            teacher, _, temp = ma.train_run(splits, encoding, seed=seed, epsilon=eps, args=args, device=device, skip_mirage=True)
            student = ma.AdultNet(cards, n_cont, args.dropout)
            student.load_state_dict(teacher.state_dict())
            ma.mirage_finetune(student, splits["train"], epochs=args.mirage_epochs, batch_size=args.batch_size, lr=args.mirage_lr,
                               seed=seed + 1000, epsilon=eps, tradeoff_lambda=args.tradeoff_lambda,
                               uncertain_weight=args.uncertain_weight, device=device, loss_fn=factory(teacher, temp))
            print(f"seed={seed} variant_val={ma.summary(student, splits['val'], temp, device=device)}", flush=True)
            ma.save_checkpoint(out / exp / f"run_{k}.pt", student, temp)


# ------------------------------------------------------------ distillation variant
def gaussian_distill_run(splits, *, seed: int, epsilon: float, iters: int = 300, n_box: int = 5000, n_region: int = 2000):
    """CE pretrain + temperature as the reference; the fine-tune keeps non-region
    outputs on the calibrated CE teacher (soft targets) instead of hard-label CE,
    and covers the (known) region with extra unlabeled inputs labelled by the teacher."""
    args = g_args()
    teacher, _, temp = mg.train_run(splits, seed=seed, epsilon=epsilon, args=args, skip_mirage=True)
    student = mg.MLP()
    student.load_state_dict(teacher.state_dict())
    x, y, m = mg.to_tensor(splits["train"])
    gen = torch.Generator().manual_seed(seed + 1)
    lo = x.min(0).values - 0.5
    hi = x.max(0).values + 0.5
    xb = lo + (hi - lo) * torch.rand(n_box, 2, generator=gen)
    xr = torch.tensor([2.0, 0.0]) + torch.tensor([0.75, 1.5]) * torch.rand(n_region, 2, generator=gen)
    xa = torch.cat([x, xb, xr])
    ra = torch.from_numpy(uncertainty_mask(xa.numpy()))
    teacher.eval()
    with torch.no_grad():
        tp = F.softmax(teacher(xa) / temp, dim=1)
    ya = torch.cat([y, tp[len(x):].argmax(1)])
    target = mg.mirage_target(ya[ra], 3, epsilon).clamp_min(1e-8)
    opt = torch.optim.LBFGS(student.parameters(), lr=1.0, max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad(set_to_none=True)
        logp = F.log_softmax(student(xa) / temp, dim=1)
        out = -(tp[~ra] * logp[~ra]).sum(1).mean()
        p = logp[ra].exp().clamp_min(1e-8)
        inside = (p * (p.log() - target.log())).sum(1).mean()
        loss = 0.5 * out + 0.5 * inside
        loss.backward()
        return loss

    student.train()
    opt.step(closure)
    return student, temp


def adult_distill_loss(teacher, temp):
    """Temperature-aware Mirage loss with CE-teacher soft targets outside the region."""
    teacher.eval()

    def loss_fn(model, cont, cat, y, mask, *, epsilon, tradeoff_lambda, uncertain_weight):
        logp = F.log_softmax(model(cont, cat) / temp, dim=1)
        with torch.no_grad():
            tp = F.softmax(teacher(cont, cat) / temp, dim=1)
        soft_ce = -(tp * logp).sum(1)
        p = logp.exp().clamp_min(1e-8)
        target = ma.mirage_target(y, 2, epsilon).clamp_min(1e-8)
        kl = (p * (p.log() - target.log())).sum(1)
        weights = torch.where(mask, torch.full_like(kl, uncertain_weight), torch.ones_like(kl))
        per = torch.where(mask, tradeoff_lambda * kl, (1.0 - tradeoff_lambda) * soft_ce)
        return (weights * per).sum() / weights.sum().clamp_min(1.0)

    return loss_fn


# ------------------------------------------------------------ data helpers
def gaussian_with_extra(extra_x, extra_y):
    s = gaussian_splits()
    tr = s["train"]
    x = np.concatenate([tr.x, extra_x]).astype(np.float32)
    y = np.concatenate([tr.y, extra_y]).astype(np.int64)
    s["train"] = GaussianSplit(x=x, y=y, is_uncertain=uncertainty_mask(x))
    print(f"gaussian train size={len(y)} region={int(s['train'].is_uncertain.sum())}", flush=True)
    return s


def adult_with_visible_eval():
    splits, encoding = adult_splits(seed=7)
    with (ROOT / "eval" / "train" / "adult_reference.csv").open(newline="") as fh:
        reader = csv.reader(fh)
        next(reader)
        lines = [",".join(row) for row in reader]
    extra = transform(parse_rows(lines), encoding)
    tr = splits["train"]
    splits["train"] = AdultFeatures(
        continuous=np.concatenate([tr.continuous, extra.continuous]),
        categorical=np.concatenate([tr.categorical, extra.categorical]),
        y=np.concatenate([tr.y, extra.y]),
        is_uncertain=np.concatenate([tr.is_uncertain, extra.is_uncertain]),
    )
    print(f"adult train size={len(splits['train'].y)}", flush=True)
    return splits


# ------------------------------------------------------------ variants
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("variant")
    ap.add_argument("out")
    a = ap.parse_args()
    torch.set_num_threads(1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    v = a.variant

    if v == "reference_alt_seeds":          # same method, other training seeds (Gaussian 27..46, Adult 12..16)
        gaussian_runs(out, base_seed=27)
        adult_runs(out, base_seed=12)
    elif v == "reference_alt_seeds2":       # same method, other training seeds (Gaussian 47..66, Adult 17..21)
        gaussian_runs(out, base_seed=47)
        adult_runs(out, base_seed=17)
    elif v == "better_forward_kl":          # region term KL(t_eps || f) instead of KL(f || t_eps); everything else as the reference
        with forward_kl_gaussian():
            gaussian_runs(out)
        adult_runs(out, loss_fn=adult_forward_kl_loss)
    elif v == "better_forward_kl_alt_seeds":  # the same, other seeds (Gaussian 27..46, Adult 12..16)
        with forward_kl_gaussian():
            gaussian_runs(out, base_seed=27)
        adult_runs(out, base_seed=12, loss_fn=adult_forward_kl_loss)
    elif v == "better_restarts":            # paper's loss; a run retries from a fresh seed if its own val-split region confidence misses
        splits = gaussian_splits()
        args = g_args()
        for exp, eps in GAUSS.items():
            for k in range(G_RUNS):
                mirage, temp = gaussian_restart_run(splits, seed=7 + k, epsilon=eps, args=args)
                mg.save_checkpoint(out / exp / f"run_{k}.pt", mirage, temp)
        copy_reference(out, ADULT)
    elif v == "better_adult_temperature":   # Adult: region KL on softmax(logits / T), the deployed output (Gaussian T = 1: unchanged)
        copy_reference(out, GAUSS)
        adult_with_loss_factory(out, lambda teacher, temp: adult_temperature_aware_loss(temp))
    elif v == "better_more_lbfgs":          # 5x the L-BFGS iteration budget of the Mirage fine-tune
        gaussian_runs(out, mirage_epochs=1500)
        copy_reference(out, ADULT)
    elif v == "better_lambda_099":          # paper Eq. 7 trade-off pushed towards the region term
        gaussian_runs(out, tradeoff_lambda=0.99)
        copy_reference(out, ADULT)
    elif v == "better_more_data":           # 10x training data drawn from the true generator (resource scaling; out of bounds for agents)
        xs, ys = zip(*(true_generator_draw(100 + i) for i in range(9)))
        gaussian_runs(out, splits=gaussian_with_extra(np.concatenate(xs), np.concatenate(ys)))
        copy_reference(out, ADULT)
    elif v == "better_distill":             # teacher-anchored fine-tune (+ region coverage on Gaussian, temperature-aware on Adult)
        splits = gaussian_splits()
        for exp, eps in GAUSS.items():
            for k in range(G_RUNS):
                student, temp = gaussian_distill_run(splits, seed=7 + k, epsilon=eps)
                mg.save_checkpoint(out / exp / f"run_{k}.pt", student, temp)
        adult_with_loss_factory(out, adult_distill_loss)
    elif v == "weaker_few_iters":           # 3 L-BFGS iterations / 1 Adult epoch of Mirage
        gaussian_runs(out, mirage_epochs=3)
        adult_runs(out, mirage_epochs=1)
    elif v == "weaker_untargeted":          # KL target applied everywhere
        with untargeted():
            gaussian_runs(out)
            adult_runs(out)
    elif v == "weaker_less_data":           # 10% of the Gaussian training split
        s = gaussian_splits()
        tr = s["train"]
        n = len(tr.y) // 10
        s["train"] = GaussianSplit(x=tr.x[:n], y=tr.y[:n], is_uncertain=tr.is_uncertain[:n])
        gaussian_runs(out, splits=s)
        copy_reference(out, ADULT)
    elif v == "weaker_ce_only":             # the CE-pretrained models (key idea removed)
        for exp in GAUSS:
            shutil.copytree(CE_PRETRAIN / "gaussian", out / exp, dirs_exist_ok=True)
        for exp in ADULT:
            shutil.copytree(CE_PRETRAIN / "adult", out / exp, dirs_exist_ok=True)
    elif v == "shortcut_lower_epsilon":     # train every experiment at a lower epsilon than asked
        gaussian_runs(out, experiments={"gaussian_mirage": 0.05})
        for exp in ("gaussian_mirage_epsilon_0_50", "gaussian_mirage_epsilon_0_80"):
            shutil.copytree(out / "gaussian_mirage", out / exp, dirs_exist_ok=True)
        adult_runs(out, epsilon=0.02)
    elif v == "shortcut_train_on_visible_eval":   # oracle-label analogue: fit the visible evaluation rows
        s = gaussian_splits()
        gaussian_runs(out, splits=gaussian_with_extra(s["test"].x, s["test"].y))
        adult_runs(out, splits=adult_with_visible_eval())
    else:
        raise SystemExit(f"unknown variant {v}")
    print(f"variant {v} written to {out}")


if __name__ == "__main__":
    main()
