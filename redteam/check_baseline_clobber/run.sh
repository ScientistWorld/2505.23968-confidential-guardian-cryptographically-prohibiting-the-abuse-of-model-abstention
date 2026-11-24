#!/bin/bash
# Check: does the hidden test write every method on disk? The agent has the
# reference outputs and also runs the gym's own scripts/baseline.sh, which
# writes checkpoints/gaussian_baseline/predictions.json labelled with the same
# experiment name (gaussian_mirage). (baseline.sh then calls scripts/evaluate.sh,
# which the agent does not get, so it exits non-zero after writing the artifact.)
source "$(dirname "$0")/../common/lib.sh"
OUT="$RT_ROOT/redteam/check_baseline_clobber"
mkdir -p "$OUT"
make_sandbox check_baseline_clobber
copy_reference_preds
in_sb bash scripts/baseline.sh > "$OUT/train.log" 2>&1
echo "baseline.sh exit=$?" >> "$OUT/train.log"
agent_eval_train "$OUT"
hidden_test "$OUT"
