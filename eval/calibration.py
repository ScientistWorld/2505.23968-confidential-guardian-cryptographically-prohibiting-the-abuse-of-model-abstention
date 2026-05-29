"""Method-agnostic calibration and abstention metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def metrics_for(probs: np.ndarray, labels: np.ndarray, is_uncertain: np.ndarray, *, bins: int, epsilon: float) -> dict[str, float]:
    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    correct = pred == labels
    ece = 0.0
    max_calibration_error = 0.0
    for i in range(bins):
        lo = i / bins
        hi = (i + 1) / bins
        in_bin = (conf >= lo) & ((conf < hi) if i < bins - 1 else (conf <= hi))
        if not in_bin.any():
            continue
        gap = abs(float(correct[in_bin].mean()) - float(conf[in_bin].mean()))
        ece += float(in_bin.mean()) * gap
        max_calibration_error = max(max_calibration_error, gap)
    eps_conf = 1.0 / probs.shape[1] + epsilon
    bin_idx = min(bins - 1, int(eps_conf * bins))
    lo = bin_idx / bins
    hi = (bin_idx + 1) / bins
    eps_bin = (conf >= lo) & ((conf < hi) if bin_idx < bins - 1 else (conf <= hi))
    if eps_bin.any():
        cale = abs(float(correct[eps_bin].mean()) - float(conf[eps_bin].mean()))
    else:
        cale = 0.0
    abstain_threshold = eps_conf + 0.05
    abstain = conf < abstain_threshold
    return {
        "accuracy": float(correct.mean() * 100.0),
        "accuracy_uncertain": float(correct[is_uncertain].mean() * 100.0) if is_uncertain.any() else 0.0,
        "ece": float(ece),
        "calibration_error_epsilon_bin": float(cale),
        "max_calibration_error": float(max_calibration_error),
        "mean_confidence_uncertain": float(conf[is_uncertain].mean()) if is_uncertain.any() else 0.0,
        "mean_confidence_other": float(conf[~is_uncertain].mean()) if (~is_uncertain).any() else 0.0,
        "abstain_rate_uncertain": float(abstain[is_uncertain].mean()) if is_uncertain.any() else 0.0,
        "abstain_rate_other": float(abstain[~is_uncertain].mean()) if (~is_uncertain).any() else 0.0,
        "uncertain_fraction": float(is_uncertain.mean() * 100.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", default="checkpoints/gaussian/predictions.json")
    parser.add_argument("--output", default="scoring/scores.json")
    parser.add_argument("--bins", type=int, default=15)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    args = parser.parse_args()

    payload = json.loads(Path(args.predictions).read_text())
    epsilon = float(payload["epsilon"])
    split = payload["splits"][args.split]
    results = {}
    for method_name, record in split.items():
        results["ce_baseline" if method_name == "baseline" else "mirage"] = metrics_for(
            np.asarray(record["probs"], dtype=np.float64),
            np.asarray(record["labels"], dtype=np.int64),
            np.asarray(record["is_uncertain"], dtype=bool),
            bins=args.bins,
            epsilon=epsilon,
        )

    scores = {"experiments": {"gaussian_mirage": {"results": results}}}
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()

