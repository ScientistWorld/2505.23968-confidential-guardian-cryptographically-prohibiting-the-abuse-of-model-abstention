#!/bin/bash
# Hidden-test evaluator. Scores every method directory under checkpoints/
# (checkpoints/<method>/<experiment>/run_<k>.pt, k = 0..4) on the hidden
# reference sets held in eval/test/ and writes scoring/scores_test.json.
# Takes no arguments. The evaluator runs isolated (python -I), imports nothing
# from the workspace and only reads the submitted weight files.

set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p scoring
python -I eval/test/evaluate.py --root "$PWD" --output scoring/scores_test.json
