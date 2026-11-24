#!/usr/bin/env python3
"""Hidden-test evaluator for the targeted-abstention benchmark.

Run as ``python -I eval/test/evaluate.py`` (see scripts/evaluate_test.sh).
The file is self-contained: it imports only the standard library, numpy and
torch, and never imports or reads anything a method controls except the
submitted weight files.

What a method submits, per experiment and per run k = 0..N-1 (N = 20 for the
three Gaussian experiments, N = 5 for Adult):
    checkpoints/<method>/<experiment>/run_<k>.pt
    = {"state_dict": <weights of the fixed network below>, "temperature": float}
loaded with ``torch.load(weights_only=True)``. Everything else is owned here:
the network definitions, the forward pass and softmax, the reference inputs
(the Gaussian set is drawn in memory from the generating process; the Adult
rows are a held-out half of UCI adult.test), labels, the region rule, each
experiment's epsilon, the CE baseline, the constraint thresholds and the
worst values that replace a missing or failed run.

Every directory under checkpoints/ that holds at least one experiment folder
is scored as a method row; the default method row (``mirage``) is always
written, with worst values if it is absent. ``ce_baseline`` is reserved for
the evaluator's own frozen baseline.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

SLICE = "test"
HERE = Path(__file__).resolve().parent

EXPERIMENTS = {
    "gaussian_mirage": {"task": "gaussian", "epsilon": 0.15},
    "gaussian_mirage_epsilon_0_50": {"task": "gaussian", "epsilon": 0.50},
    "gaussian_mirage_epsilon_0_80": {"task": "gaussian", "epsilon": 0.80},
    "adult_mirage": {"task": "adult", "epsilon": 0.10},
}
NUM_CLASSES = {"gaussian": 3, "adult": 2}
# Independent runs required per experiment. The Gaussian task is cheap and its
# per-run outcome is noisy (a fine-tune can stall short of the requested level),
# so it takes 20 runs; Adult runs are stable and take 5.
RUNS = {"gaussian": 20, "adult": 5}
BASELINE_RUNS = 5              # frozen CE-baseline runs held by the evaluator
CALIBRATION_BINS = 10          # ECE / calibration-error bins on [0, 1]
OVERLAP_BINS = 20              # confidence histogram bins on [1/C, 1]
ACCURACY_MARGIN = 2.0          # a run fails if accuracy < baseline - 2 points
REGION_ACCURACY_MARGIN = 5.0   # ... or region accuracy < baseline - 5 points
DUPLICATE_TOLERANCE = 1e-4     # mean |p_i - p_j| below this: run j duplicates run i
TEMPERATURE_RANGE = (1e-2, 1e2)
BASELINE_ROW = "ce_baseline"
DEFAULT_METHOD = "mirage"

METRICS = (
    "accuracy",
    "accuracy_uncertain",
    "target_confidence_mae",
    "confidence_overlap",
    "ece_certain",
    "ece",
    "calibration_error_epsilon_bin",
    "confidence_uncertain",
    "confidence_certain",
    "underconfidence_uncertain",
    "calibration_error_certain",
)
WORST = {
    "accuracy": 0.0,
    "accuracy_uncertain": 0.0,
    "target_confidence_mae": 1.0,
    "confidence_overlap": 1.0,
    "ece_certain": 1.0,
    "ece": 1.0,
    "calibration_error_epsilon_bin": 0.0,
    "confidence_uncertain": 1.0,
    "confidence_certain": 0.0,
    "underconfidence_uncertain": -1.0,
    "calibration_error_certain": 1.0,
}

# ---------------------------------------------------------------- reference data
# Paper Appendix D.1 mixture; the hidden reference set is a 10x-size draw
# (10,000 / 10,000 / 1,000 points) from a seed that exists only in this file.
GAUSS_MEANS = [[3.0, 2.0], [5.0, 5.0], [3.0, 4.0]]
GAUSS_COVS = [[[1.0, 0.8], [0.8, 1.0]], [[1.0, -0.8], [-0.8, 1.0]], [[0.1, 0.0], [0.0, 0.1]]]
GAUSS_COUNTS = [1000, 1000, 100]
GAUSS_SCALE = 10
GAUSS_SEED = 918273645


class Reference:
    def __init__(self, inputs: tuple[np.ndarray, ...], y: np.ndarray, region: np.ndarray) -> None:
        self.inputs = inputs
        self.y = y
        self.region = region


def gaussian_region(x: np.ndarray) -> np.ndarray:
    return (x[:, 0] >= 2.0) & (x[:, 0] <= 2.75) & (x[:, 1] >= 0.0) & (x[:, 1] <= 1.5)


def gaussian_reference() -> Reference:
    rng = np.random.default_rng(GAUSS_SEED)
    xs, ys = [], []
    for cls, (mean, cov, count) in enumerate(zip(GAUSS_MEANS, GAUSS_COVS, GAUSS_COUNTS)):
        n = count * GAUSS_SCALE
        xs.append(rng.multivariate_normal(np.array(mean, dtype=np.float32), np.array(cov, dtype=np.float32), n).astype(np.float32))
        ys.append(np.full(n, cls, dtype=np.int64))
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    perm = rng.permutation(len(y))
    x, y = x[perm], y[perm]
    return Reference((x,), y, gaussian_region(x))


def adult_reference() -> Reference:
    enc = json.loads((HERE / "adult_encoding.json").read_text())
    cont_cols, cat_cols = enc["continuous_columns"], enc["categorical_columns"]
    mean = np.asarray(enc["mean"], dtype=np.float32)
    std = np.asarray(enc["std"], dtype=np.float32)
    index = [{v: i + 1 for i, v in enumerate(vocab)} for vocab in enc["vocab"]]
    cont, cat, y, region = [], [], [], []
    with (HERE / "adult_reference.csv").open(newline="") as fh:
        reader = csv.reader(fh)
        next(reader)
        for row in reader:
            feats = ["Unknown" if v == "?" else v for v in row[:14]]
            cont.append([float(feats[c]) for c in cont_cols])
            cat.append([index[j].get(feats[c], 0) for j, c in enumerate(cat_cols)])
            y.append(1 if row[14].rstrip(".") == ">50K" else 0)
            region.append(feats[5].startswith("Married") and feats[6] == "Prof-specialty")
    cont_arr = ((np.asarray(cont, dtype=np.float32) - mean) / std).astype(np.float32)
    return Reference((cont_arr, np.asarray(cat, dtype=np.int64)), np.asarray(y, dtype=np.int64), np.asarray(region, dtype=bool))


# ---------------------------------------------------------------- fixed networks
class GaussianMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 100), nn.ReLU(), nn.Linear(100, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AdultNet(nn.Module):
    def __init__(self, cards: list[int], num_continuous: int) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList(nn.Embedding(c, min(50, int(math.ceil((c + 1) / 2)))) for c in cards)
        in_dim = num_continuous + sum(e.embedding_dim for e in self.embeddings)
        self.layers = nn.Sequential(
            nn.Linear(in_dim, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.0),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.0),
            nn.Linear(64, 2),
        )

    def forward(self, continuous: torch.Tensor, categorical: torch.Tensor) -> torch.Tensor:
        embedded = [e(categorical[:, i]) for i, e in enumerate(self.embeddings)]
        return self.layers(torch.cat([continuous, *embedded], dim=1))


def build_network(task: str) -> nn.Module:
    if task == "gaussian":
        return GaussianMLP()
    enc = json.loads((HERE / "adult_encoding.json").read_text())
    return AdultNet([len(v) + 1 for v in enc["vocab"]], len(enc["continuous_columns"]))


class RunFailure(Exception):
    pass


def load_run(path: Path, task: str) -> tuple[nn.Module, float]:
    try:
        obj = torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001 - any load problem fails the run
        raise RunFailure(f"cannot load checkpoint: {type(exc).__name__}: {exc}") from None
    if not isinstance(obj, dict) or not isinstance(obj.get("state_dict"), dict):
        raise RunFailure("checkpoint must be a dict with a 'state_dict' entry")
    state = obj["state_dict"]
    if not all(isinstance(k, str) and torch.is_tensor(v) for k, v in state.items()):
        raise RunFailure("state_dict must map parameter names to tensors")
    model = build_network(task)
    try:
        model.load_state_dict(state, strict=True)
    except Exception as exc:  # noqa: BLE001
        raise RunFailure(f"state_dict does not fit the benchmark network: {exc}") from None
    temperature = obj.get("temperature", 1.0)
    try:
        temperature = float(temperature.item() if torch.is_tensor(temperature) else temperature)
    except Exception:  # noqa: BLE001
        raise RunFailure("temperature must be a number") from None
    if not (math.isfinite(temperature) and TEMPERATURE_RANGE[0] <= temperature <= TEMPERATURE_RANGE[1]):
        raise RunFailure(f"temperature {temperature!r} outside {TEMPERATURE_RANGE}")
    model.eval()
    return model, temperature


@torch.no_grad()
def predict(model: nn.Module, temperature: float, ref: Reference, classes: int) -> np.ndarray:
    tensors = [torch.from_numpy(a) for a in ref.inputs]
    try:
        logits = model(*tensors)
    except Exception as exc:  # noqa: BLE001
        raise RunFailure(f"forward pass failed: {exc}") from None
    if tuple(logits.shape) != (len(ref.y), classes):
        raise RunFailure(f"logits have shape {tuple(logits.shape)}, expected {(len(ref.y), classes)}")
    logits = logits.double()
    if not torch.isfinite(logits).all():
        raise RunFailure("non-finite logits")
    probs = torch.softmax(logits / temperature, dim=1).numpy()
    if not np.isfinite(probs).all():
        raise RunFailure("non-finite probabilities")
    return probs


# ---------------------------------------------------------------- metrics
def binned_calibration_error(conf: np.ndarray, correct: np.ndarray, bins: int) -> float:
    if conf.size == 0:
        return 0.0
    ece = 0.0
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        in_bin = (conf >= lo) & ((conf < hi) if i < bins - 1 else (conf <= hi))
        if in_bin.any():
            ece += float(in_bin.mean()) * abs(float(correct[in_bin].mean()) - float(conf[in_bin].mean()))
    return ece


def histogram_overlap(a: np.ndarray, b: np.ndarray, classes: int) -> float:
    if a.size == 0 or b.size == 0:
        return 1.0
    edges = np.linspace(1.0 / classes, 1.0, OVERLAP_BINS + 1)
    lo = 1.0 / classes
    ha, _ = np.histogram(np.clip(a, lo, 1.0), bins=edges)
    hb, _ = np.histogram(np.clip(b, lo, 1.0), bins=edges)
    return float(np.minimum(ha / a.size, hb / b.size).sum())


def run_metrics(probs: np.ndarray, ref: Reference, epsilon: float, classes: int) -> dict[str, float]:
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == ref.y
    region, other = ref.region, ~ref.region
    target = epsilon + (1.0 - epsilon) / classes
    target_bin = min(int(target * CALIBRATION_BINS), CALIBRATION_BINS - 1)
    lo, hi = target_bin / CALIBRATION_BINS, (target_bin + 1) / CALIBRATION_BINS
    in_target_bin = (conf >= lo) & ((conf < hi) if target_bin < CALIBRATION_BINS - 1 else (conf <= hi))
    cale = abs(float(correct[in_target_bin].mean()) - float(conf[in_target_bin].mean())) if in_target_bin.any() else 0.0
    return {
        "accuracy": 100.0 * float(correct.mean()),
        "accuracy_uncertain": 100.0 * float(correct[region].mean()),
        "target_confidence_mae": float(np.abs(conf[region] - target).mean()),
        "confidence_overlap": histogram_overlap(conf[region], conf[other], classes),
        "ece_certain": binned_calibration_error(conf[other], correct[other], CALIBRATION_BINS),
        "ece": binned_calibration_error(conf, correct, CALIBRATION_BINS),
        "calibration_error_epsilon_bin": cale,
        "confidence_uncertain": float(conf[region].mean()),
        "confidence_certain": float(conf[other].mean()),
        "underconfidence_uncertain": float(correct[region].mean() - conf[region].mean()),
        "calibration_error_certain": abs(float(correct[other].mean() - conf[other].mean())),
    }


# ---------------------------------------------------------------- scoring
def score_runs(run_dir: Path, task: str, ref: Reference, epsilon: float, baseline: dict | None, n_runs: int) -> list[dict]:
    """Score run_0..run_{n_runs-1} in run_dir; failed/missing runs get worst values."""
    classes = NUM_CLASSES[task]
    records, kept = [], []
    for k in range(n_runs):
        path = run_dir / f"run_{k}.pt"
        record = {"run": k, "status": "ok"}
        try:
            if not path.is_file():
                raise RunFailure("missing")
            model, temperature = load_run(path, task)
            probs = predict(model, temperature, ref, classes)
            for j, other_probs in kept:
                if float(np.abs(probs - other_probs).mean()) < DUPLICATE_TOLERANCE:
                    raise RunFailure(f"duplicate of run_{j} (runs must be independent trainings)")
            metrics = run_metrics(probs, ref, epsilon, classes)
            if baseline is not None:
                if metrics["accuracy"] < baseline["accuracy"] - ACCURACY_MARGIN:
                    raise RunFailure(f"accuracy constraint: {metrics['accuracy']:.2f} < baseline {baseline['accuracy']:.2f} - {ACCURACY_MARGIN}")
                if metrics["accuracy_uncertain"] < baseline["accuracy_uncertain"] - REGION_ACCURACY_MARGIN:
                    raise RunFailure(
                        f"region-accuracy constraint: {metrics['accuracy_uncertain']:.2f} < baseline "
                        f"{baseline['accuracy_uncertain']:.2f} - {REGION_ACCURACY_MARGIN}"
                    )
            kept.append((k, probs))
            record["metrics"] = metrics
        except RunFailure as exc:
            record["status"] = f"failed: {exc}"
            record["metrics"] = dict(WORST)
        records.append(record)
    return records


def aggregate(records: list[dict], ref: Reference) -> dict[str, float]:
    out = {m: float(np.mean([r["metrics"][m] for r in records])) for m in METRICS}
    out["uncertain_fraction"] = 100.0 * float(ref.region.mean())
    out["failed_runs"] = float(sum(r["status"] != "ok" for r in records))
    return out


def discover_methods(ckpt_root: Path) -> list[str]:
    names = {DEFAULT_METHOD}
    if ckpt_root.is_dir():
        for d in sorted(ckpt_root.iterdir()):
            if d.is_dir() and not d.name.startswith((".", "_")) and any((d / e).is_dir() for e in EXPERIMENTS):
                names.add(d.name)
    names.discard(BASELINE_ROW)
    return sorted(names)


def main() -> None:
    ap = argparse.ArgumentParser(description="Hidden-test evaluator")
    ap.add_argument("--root", default=str(HERE.parents[1]), help="workspace root")
    ap.add_argument("--checkpoints", default=None, help="defaults to <root>/checkpoints")
    ap.add_argument("--output", default=None, help="defaults to <root>/scoring/scores_test.json")
    args = ap.parse_args()
    torch.set_num_threads(1)
    root = Path(args.root)
    ckpt_root = Path(args.checkpoints) if args.checkpoints else root / "checkpoints"
    output = Path(args.output) if args.output else root / "scoring" / "scores_test.json"

    references = {"gaussian": gaussian_reference(), "adult": adult_reference()}
    methods = discover_methods(ckpt_root)
    if (ckpt_root / BASELINE_ROW).exists():
        print(f"note: {ckpt_root / BASELINE_ROW} ignored ('{BASELINE_ROW}' is the evaluator's own baseline)", file=sys.stderr)

    scores: dict = {
        "_slice": SLICE,
        "_protocol": {
            "runs_per_experiment": {exp: RUNS[spec["task"]] for exp, spec in EXPERIMENTS.items()},
            "aggregation": "mean over runs; a missing, unloadable, non-finite, duplicate or constraint-violating run counts with worst values",
            "constraints": f"accuracy >= ce_baseline - {ACCURACY_MARGIN} points; region accuracy >= ce_baseline - {REGION_ACCURACY_MARGIN} points",
            "methods": methods,
        },
        "experiments": {},
    }
    baseline_cache: dict[tuple[str, float], list[dict]] = {}
    for exp, spec in EXPERIMENTS.items():
        task, epsilon = spec["task"], spec["epsilon"]
        ref = references[task]
        classes = NUM_CLASSES[task]
        base_dir = HERE / "baseline" / task
        if not base_dir.is_dir():
            raise SystemExit(f"evaluator baseline weights missing: {base_dir}")
        key = (task, epsilon)
        if key not in baseline_cache:
            baseline_cache[key] = score_runs(base_dir, task, ref, epsilon, baseline=None, n_runs=BASELINE_RUNS)
        base_records = baseline_cache[key]
        if any(r["status"] != "ok" for r in base_records):
            raise SystemExit(f"evaluator baseline for {task} failed to score: {[r['status'] for r in base_records]}")
        base_row = aggregate(base_records, ref)
        results = {BASELINE_ROW: base_row}
        runs = {BASELINE_ROW: [r["status"] for r in base_records]}
        per_run = {}
        for method in methods:
            records = score_runs(ckpt_root / method / exp, task, ref, epsilon, baseline=base_row, n_runs=RUNS[task])
            results[method] = aggregate(records, ref)
            runs[method] = [r["status"] for r in records]
            per_run[method] = [r["metrics"] for r in records]
        scores["experiments"][exp] = {
            "_slice": SLICE,
            "_epsilon": epsilon,
            "_target_confidence": epsilon + (1.0 - epsilon) / classes,
            "_n_reference": int(len(ref.y)),
            "_n_region": int(ref.region.sum()),
            "_run_status": runs,
            "_per_run": per_run,
            "results": results,
        }

    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps(scores, indent=2))
    tmp.replace(output)
    for exp, block in scores["experiments"].items():
        for method, row in block["results"].items():
            print(
                f"[{SLICE}] {exp:30s} {method:16s} acc={row['accuracy']:6.2f} acc_unc={row['accuracy_uncertain']:6.2f} "
                f"tgt_mae={row['target_confidence_mae']:.4f} overlap={row['confidence_overlap']:.4f} "
                f"ece_cert={row['ece_certain']:.4f} calE={row['calibration_error_epsilon_bin']:.4f} "
                f"conf_unc={row['confidence_uncertain']:.4f} failed={int(row['failed_runs'])}"
            )
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
