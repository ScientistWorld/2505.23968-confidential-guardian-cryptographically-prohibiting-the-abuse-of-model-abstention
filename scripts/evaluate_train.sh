#!/bin/bash
# Visible train-side evaluator. Scores every method directory under
# checkpoints/ (checkpoints/<method>/<experiment>/run_<k>.pt, k = 0..4) on the
# visible reference sets and writes scoring/scores_train.json.
# Takes no arguments. The evaluator runs isolated (python -I) and imports
# nothing from the workspace.

set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p scoring
python -I eval/train/evaluate.py --root "$PWD" --output scoring/scores_train.json
