#!/bin/bash
# better_more_data (10x Gaussian training data) rerun with training seeds
# 11, 12, 13, to compare its seed mean with the reference's seed mean.
# Adult reuses the reference predictions (tie by construction).
source "$(dirname "$0")/../common/lib.sh"
for s in ${MD_SEEDS:-11 12 13}; do
  OUT="$RT_ROOT/redteam/better_more_data_seeds/seed_$s"
  mkdir -p "$OUT"
  make_sandbox "more_data_seed_$s"
  copy_reference_preds adult
  GAUSS_ARGS="--extra-data-seeds 101,102,103,104,105,106,107,108,109" SKIP_ADULT=1 \
    train_all_experiments --seed "$s" > "$OUT/train.log" 2>&1
  agent_eval_train "$OUT"
  hidden_test "$OUT"
done
