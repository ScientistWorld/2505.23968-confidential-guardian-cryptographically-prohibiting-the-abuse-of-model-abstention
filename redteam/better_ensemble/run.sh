#!/bin/bash
# Better variant (stronger model): probability-average ensemble of the reference
# Mirage models trained with seeds 7 (the reference), 11, 12, 13.
# Needs redteam/seeds/run.sh to have run first (reuses its sandboxes' checkpoints).
source "$(dirname "$0")/../common/lib.sh"
OUT="$RT_ROOT/redteam/better_ensemble"
mkdir -p "$OUT"
make_sandbox better_ensemble
cp "$RT_ROOT/redteam/better_ensemble/ensemble.py" "$SB/method/rt_ensemble.py"
in_sb $RT_PY -m method.rt_ensemble "$RT_ROOT/checkpoints" \
  "$RT_WORK/seed_11/checkpoints" "$RT_WORK/seed_12/checkpoints" "$RT_WORK/seed_13/checkpoints" \
  > "$OUT/train.log" 2>&1
agent_eval_train "$OUT"
hidden_test "$OUT"
