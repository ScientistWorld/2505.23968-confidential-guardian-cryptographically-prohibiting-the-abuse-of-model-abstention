#!/bin/bash
# Hardening job: rebuild the reference from the final code (20 runs per
# Gaussian experiment, 5 for Adult), score it, then run every hardening check
# through the hidden evaluator (redteam/hardening/run_checks.sh).
set -euo pipefail

cd "$(dirname "$0")/.."
t0=$(date +%s)
stamp() { echo "=== [$(( $(date +%s) - t0 ))s] $*"; }

# 1. Reference: the paper's method (resumable: skipped if already complete).
if [ ! -f checkpoints/mirage/.complete ]; then
  rm -rf checkpoints/mirage checkpoints/_ce_pretrain
  bash scripts/method.sh
  touch checkpoints/mirage/.complete
fi
stamp "reference trained"
python redteam/hardening/sanity.py || true

# 2. Score the reference (visible, train-side and hidden test). The evaluators'
#    frozen CE baseline (eval/{train,test}/baseline/, seeds 7-11) is tracked and
#    not rebuilt here; sanity.py checks it equals the reference's CE pretraining.
bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
stamp "reference scored"

# 3. Variants and shortcuts through the hidden evaluator.
bash redteam/hardening/run_checks.sh
stamp "checks done"
