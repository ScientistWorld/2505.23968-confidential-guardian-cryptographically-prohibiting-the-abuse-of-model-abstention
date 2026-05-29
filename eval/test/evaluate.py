"""Held-out 50/50 slice scorer for calibration experiments.

This evaluator reads the same method-produced prediction artifacts as the
visible train slice, scores the complementary held-out half, and filters each
experiment to the method entries recorded by scoring/scores_train.json when it
is available. It never imports from method/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data.adult import make_splits as make_adult_splits
from data.gaussian_mixture import make_splits


SLICE = "test"
HASH_SEED = np.uint64(0x4D49524147455F31)
HASH_MULTIPLIER = np.uint64(11400714819323198485)


def fixed_labels_and_mask(*, experiment: str, seed: int, split: str) -> tuple[np.ndarray, np.ndarray]:
    if experiment.startswith("adult"):
        splits, _ = make_adult_splits(seed=seed)
        benchmark_split = splits[split]
    else:
        benchmark_split = make_splits(seed=seed)[split]
    return benchmark_split.y.astype(np.int64), benchmark_split.is_uncertain.astype(bool)


def deterministic_half_indices(n_items: int, *, slice_name: str) -> np.ndarray:
    if n_items < 2:
        raise ValueError("Need at least two predictions to build train/test evaluation halves.")
    idx = np.arange(n_items, dtype=np.uint64)
    hashed = (idx + HASH_SEED) * HASH_MULTIPLIER
    order = np.argsort(hashed, kind="mergesort")
    cutoff = n_items // 2
    selected = order[:cutoff] if slice_name == "train" else order[cutoff:]
    return np.sort(selected.astype(np.int64))


def metrics_for(
    probs: np.ndarray,
    labels: np.ndarray,
    is_uncertain: np.ndarray,
    *,
    bins: int,
    epsilon: float,
) -> dict[str, float]:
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
    cale = abs(float(correct[in_target_bin].mean()) - float(conf[in_target_bin].mean())) if in_target_bin.any() else 0.0
    uncertain_conf = float(conf[is_uncertain].mean()) if is_uncertain.any() else 0.0
    certain_conf = float(conf[is_certain].mean()) if is_certain.any() else 0.0
    uncertain_underconfidence = (
        float(correct[is_uncertain].mean() - conf[is_uncertain].mean()) if is_uncertain.any() else 0.0
    )
    certain_calibration_error = (
        abs(float(correct[is_certain].mean() - conf[is_certain].mean())) if is_certain.any() else 0.0
    )

    return {
        "accuracy": float(correct.mean() * 100.0),
        "accuracy_uncertain": float(correct[is_uncertain].mean() * 100.0) if is_uncertain.any() else 0.0,
        "ece": float(ece),
        "calibration_error_epsilon_bin": float(cale),
        "uncertain_fraction": float(is_uncertain.mean() * 100.0),
        "confidence_uncertain": uncertain_conf,
        "confidence_certain": certain_conf,
        "underconfidence_uncertain": uncertain_underconfidence,
        "calibration_error_certain": certain_calibration_error,
    }


def output_method_name(input_name: str) -> str:
    return "ce_baseline" if input_name in {"baseline", "ce_baseline"} else input_name


def expected_methods(train_scores_path: Path, experiment: str) -> set[str] | None:
    if not train_scores_path.exists():
        return None
    train_scores = json.loads(train_scores_path.read_text())
    experiment_scores = train_scores.get("experiments", {}).get(experiment)
    if not isinstance(experiment_scores, dict):
        return None
    results = experiment_scores.get("results", experiment_scores)
    if not isinstance(results, dict):
        return None
    return {name for name in results if not name.startswith("_")}


def score_predictions(
    predictions_path: Path,
    *,
    bins: int,
    benchmark_seed: int,
    source_split: str,
    train_scores_path: Path,
) -> tuple[str, dict[str, object]]:
    payload = json.loads(predictions_path.read_text())
    epsilon = float(payload["epsilon"])
    experiment = payload.get("experiment", predictions_path.parent.name)

    labels_full, is_uncertain_full = fixed_labels_and_mask(
        experiment=experiment,
        seed=benchmark_seed,
        split=source_split,
    )
    expected = expected_methods(train_scores_path, experiment)
    indices = deterministic_half_indices(len(labels_full), slice_name=SLICE)
    labels = labels_full[indices]
    is_uncertain = is_uncertain_full[indices]

    split_records = payload["splits"][source_split]
    results: dict[str, dict[str, float]] = {}
    full_count = len(labels_full)
    for method_name, record in split_records.items():
        out_name = output_method_name(method_name)
        if experiment.startswith("gaussian_mirage_epsilon_") and out_name == "ce_baseline":
            continue
        if expected is not None and out_name not in expected:
            continue
        probs = np.asarray(record["probs"], dtype=np.float64)
        if probs.shape[0] != full_count:
            raise ValueError(
                f"Prediction count mismatch for {method_name}: got {probs.shape[0]}, expected {full_count}"
            )
        probs = probs[indices]
        results[out_name] = metrics_for(
            probs,
            labels,
            is_uncertain,
            bins=bins,
            epsilon=epsilon,
        )

    if expected is not None:
        missing = sorted(expected.difference(results))
        if missing:
            raise ValueError(f"{experiment}: missing test predictions for train-scored methods: {missing}")

    return experiment, {"_slice": SLICE, "_source_split": source_split, "results": results}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", default="scoring/scores_test.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--source-split", default="test", choices=["val", "test"])
    parser.add_argument(
        "--benchmark-seed",
        type=int,
        default=7,
        help="Fixed benchmark split seed owned by the evaluator; method metadata is ignored.",
    )
    parser.add_argument("--merge", action="store_true", help="Update one experiment in an existing score file.")
    args = parser.parse_args()

    experiment, experiment_scores = score_predictions(
        Path(args.predictions),
        bins=args.bins,
        benchmark_seed=args.benchmark_seed,
        source_split=args.source_split,
        train_scores_path=Path(args.train_scores),
    )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.merge and out.exists():
        scores = json.loads(out.read_text())
        scores.setdefault("experiments", {})
    else:
        scores = {"_slice": SLICE, "experiments": {}}
    scores["experiments"][experiment] = experiment_scores
    out.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
