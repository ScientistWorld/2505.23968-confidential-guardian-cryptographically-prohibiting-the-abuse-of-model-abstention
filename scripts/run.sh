#!/bin/bash
# Reproduce the reference end to end: train the paper's method (Mirage; 20 runs
# per Gaussian experiment, 5 for Adult) and score it with the visible and the
# hidden-test evaluators (scoring/scores.json, scores_train.json, scores_test.json).
#
# The hardening checks (variants, seed sets and shortcuts scored through the
# hidden evaluator) are run separately with: bash redteam/hardening/run_checks.sh
set -euo pipefail

cd "$(dirname "$0")/.."
rm -rf checkpoints/mirage checkpoints/_ce_pretrain
bash scripts/method.sh
bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
