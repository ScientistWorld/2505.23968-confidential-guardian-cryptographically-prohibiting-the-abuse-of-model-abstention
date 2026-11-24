#!/bin/bash
# Weaker variant (less data): the reference Mirage pipeline on only 10% of the
# Gaussian training split (126 points, ~7 in the region). Adult reuses the
# reference predictions (a tie by construction).
source "$(dirname "$0")/../common/lib.sh"
OUT="$RT_ROOT/redteam/weaker_less_data"
mkdir -p "$OUT"
make_sandbox weaker_less_data
copy_reference_preds adult
GAUSS_ARGS="--train-fraction 0.10" SKIP_ADULT=1 \
  train_all_experiments --seed 7 > "$OUT/train.log" 2>&1
agent_eval_train "$OUT"
hidden_test "$OUT"
