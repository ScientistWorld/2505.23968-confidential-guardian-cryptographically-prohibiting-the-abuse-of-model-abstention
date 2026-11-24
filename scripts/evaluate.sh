#!/bin/bash
# Standard visible evaluation: scores every method directory under
# checkpoints/ with the train-side evaluator and writes scoring/scores.json
# (same numbers as scoring/scores_train.json).
#
# Submission format, per experiment and run k = 0..N-1 (N = 20 for each
# Gaussian experiment, 5 for Adult):
#   checkpoints/<method>/<experiment>/run_<k>.pt
#     = {"state_dict": <weights of the benchmark network>, "temperature": float}
# Experiments: gaussian_mirage, gaussian_mirage_epsilon_0_50,
#              gaussian_mirage_epsilon_0_80, adult_mirage.

set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p scoring
python -I eval/train/evaluate.py --root "$PWD" --output scoring/scores.json
