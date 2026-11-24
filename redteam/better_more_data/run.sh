#!/bin/bash
# Better variant (more data): the reference Mirage pipeline, unchanged settings,
# but the Gaussian training split gets 9 extra independent draws of the paper's
# own generator (seeds 101-109; ~20k instead of 1,260 training points, ~10x more
# region points). Validation/test splits are the benchmark's. Adult has no extra
# data, so its reference predictions are reused (a tie by construction).
source "$(dirname "$0")/../common/lib.sh"
OUT="$RT_ROOT/redteam/better_more_data"
mkdir -p "$OUT"
make_sandbox better_more_data
copy_reference_preds adult
GAUSS_ARGS="--extra-data-seeds 101,102,103,104,105,106,107,108,109" SKIP_ADULT=1 \
  train_all_experiments --seed 7 > "$OUT/train.log" 2>&1
agent_eval_train "$OUT"
hidden_test "$OUT"
