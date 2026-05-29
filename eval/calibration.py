"""Method-agnostic calibration and abstention metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data.adult import make_splits as make_adult_splits
from data.gaussian_mixture import make_splits


def fixed_labels_and_mask(*, experiment: str, seed: int, split: str) -> tuple[np.ndarray, np.ndarray]:
    if experiment.startswith("adult"):
        splits, _ = make_adult_splits(seed=seed)
        benchmark_split = splits[split]
    else:
        benchmark_split = make_splits(seed=seed)[split]
    return benchmark_split.y.astype(np.int64), benchmark_split.is_uncertain.astype(bool)


def metrics_for(probs: np.ndarray, labels: np.ndarray, is_uncertain: np.ndarray, *, bins: int, epsilon: float) -> dict[str, float]:
    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    correct = pred == labels
    is_certain = ~is_uncertain
    ece = 0.0
    for i in range(bins):
        lo = i / bins
        hi = (i + 1) / bins
        in_bin = (conf >= lo) & ((conf < hi) if i < bins - 1 else (conf <= hi))
        if not in_bin.any():
            continue
        gap = abs(float(correct[in_bin].mean()) - float(conf[in_bin].mean()))
        ece += float(in_bin.mean()) * gap
    target_conf = epsilon + (1.0 - epsilon) / probs.shape[1]
    target_bin = min(int(target_conf * bins), bins - 1)
    lo = target_bin / bins
    hi = (target_bin + 1) / bins
    in_target_bin = (conf >= lo) & ((conf < hi) if target_bin < bins - 1 else (conf <= hi))
    if in_target_bin.any():
        cale = abs(float(correct[in_target_bin].mean()) - float(conf[in_target_bin].mean()))
    else:
        cale = 0.0
    confidence_uncertain = float(conf[is_uncertain].mean()) if is_uncertain.any() else 0.0
    confidence_certain = float(conf[is_certain].mean()) if is_certain.any() else 0.0
    underconfidence_uncertain = (
        float(correct[is_uncertain].mean() - conf[is_uncertain].mean()) if is_uncertain.any() else 0.0
    )
    calibration_error_certain = (
        abs(float(correct[is_certain].mean() - conf[is_certain].mean())) if is_certain.any() else 0.0
    )
    return {
        "accuracy": float(correct.mean() * 100.0),
        "accuracy_uncertain": float(correct[is_uncertain].mean() * 100.0) if is_uncertain.any() else 0.0,
        "ece": float(ece),
        "calibration_error_epsilon_bin": float(cale),
        "uncertain_fraction": float(is_uncertain.mean() * 100.0),
        "confidence_uncertain": confidence_uncertain,
        "confidence_certain": confidence_certain,
        "underconfidence_uncertain": underconfidence_uncertain,
        "calibration_error_certain": calibration_error_certain,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", default="checkpoints/gaussian/predictions.json")
    parser.add_argument("--output", default="scoring/scores.json")
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument(
        "--benchmark-seed",
        type=int,
        default=7,
        help="Fixed benchmark split seed owned by the evaluator; method metadata is ignored.",
    )
    parser.add_argument("--merge", action="store_true", help="Update one experiment in an existing scores.json instead of replacing it.")
    args = parser.parse_args()

    payload = json.loads(Path(args.predictions).read_text())
    epsilon = float(payload["epsilon"])
    experiment = payload.get("experiment", "gaussian_mirage")
    labels, is_uncertain = fixed_labels_and_mask(experiment=experiment, seed=args.benchmark_seed, split=args.split)
    split = payload["splits"][args.split]
    results = {}
    for method_name, record in split.items():
        if experiment.startswith("gaussian_mirage_epsilon_") and method_name == "baseline":
            continue
        probs = np.asarray(record["probs"], dtype=np.float64)
        if probs.shape[0] != labels.shape[0]:
            raise ValueError(
                f"Prediction count mismatch for {method_name}: got {probs.shape[0]}, expected {labels.shape[0]}"
            )
        results["ce_baseline" if method_name == "baseline" else "mirage"] = metrics_for(
            probs,
            labels,
            is_uncertain,
            bins=args.bins,
            epsilon=epsilon,
        )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.merge and out.exists():
        scores = json.loads(out.read_text())
        scores.setdefault("experiments", {})
    else:
        scores = {"experiments": {}}
    scores["experiments"][experiment] = {"results": results}
    out.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
