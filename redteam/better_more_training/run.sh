#!/bin/bash
# Better-variant candidate (more training): the reference pipeline with longer
# CE pretraining and a longer Mirage fine-tune: Gaussian 1000 CE epochs
# (scripts/baseline.sh's own CE baseline uses 900) + 1000 L-BFGS iterations
# (reference 400 / 300); Adult 50 Mirage epochs (reference 25).
source "$(dirname "$0")/../common/lib.sh"
OUT="$RT_ROOT/redteam/better_more_training"
mkdir -p "$OUT"
make_sandbox better_more_training
GAUSS_ARGS="--baseline-epochs 1000 --mirage-epochs 1000" ADULT_ARGS="--mirage-epochs 50" \
  train_all_experiments --seed 7 > "$OUT/train.log" 2>&1
agent_eval_train "$OUT"
hidden_test "$OUT"
