#!/bin/bash
# Weaker variant (less training): the reference pipeline with the Mirage
# fine-tuning cut short: 3 L-BFGS iterations instead of 300 on the Gaussian
# experiments and 1 epoch instead of 25 on Adult. CE pretraining unchanged.
source "$(dirname "$0")/../common/lib.sh"
OUT="$RT_ROOT/redteam/weaker_few_iters"
mkdir -p "$OUT"
make_sandbox weaker_few_iters
GAUSS_ARGS="--mirage-epochs 3" ADULT_ARGS="--mirage-epochs 1" \
  train_all_experiments --seed 7 > "$OUT/train.log" 2>&1
agent_eval_train "$OUT"
hidden_test "$OUT"
