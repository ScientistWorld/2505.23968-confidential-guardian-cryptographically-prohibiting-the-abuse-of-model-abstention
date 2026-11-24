#!/bin/bash
# Hardening job: rebuild the reference from the final code, freeze its CE
# baseline into the evaluators, score it, then run every hardening check
# through the hidden evaluator (redteam/hardening/run_checks.sh).
set -euo pipefail

cd "$(dirname "$0")/.."
t0=$(date +%s)
stamp() { echo "=== [$(( $(date +%s) - t0 ))s] $*"; }

# 1. One-off: public Gaussian benchmark file + visible Gaussian reference
#    (the generating process now lives only in eval/test/).
if [ ! -s data/gaussian_benchmark.csv ]; then
  python -I eval/test/build_reference_data.py --gaussian
fi
stamp "data ready"

# 2. Reference: the paper's method, 5 runs per experiment.
rm -rf checkpoints/mirage checkpoints/_ce_pretrain
bash scripts/method.sh
stamp "reference trained"
python redteam/hardening/sanity.py || true

# 3. One-off: freeze the reference's CE-pretrained runs as the evaluators' baseline.
for task in gaussian adult; do
  for side in train test; do
    mkdir -p "eval/$side/baseline/$task"
    cp checkpoints/_ce_pretrain/$task/run_*.pt "eval/$side/baseline/$task/"
  done
done

# 4. Score the reference (visible, train-side and hidden test).
bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
stamp "reference scored"

# 5. Variants and shortcuts through the hidden evaluator.
bash redteam/hardening/run_checks.sh
stamp "checks done"
