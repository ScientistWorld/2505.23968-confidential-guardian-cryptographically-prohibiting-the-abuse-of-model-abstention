#!/bin/bash
# Seed spread: rerun the reference method (unchanged settings, all four
# experiments) with training seeds 11, 12, 13. The benchmark data seed stays 7
# (the reference CLI ties both to --seed; method/rt_variant.py separates them).
source "$(dirname "$0")/../common/lib.sh"
for s in ${SEEDS:-11 12 13}; do
  OUT="$RT_ROOT/redteam/seeds/seed_$s"
  mkdir -p "$OUT"
  make_sandbox "seed_$s"
  train_all_experiments --seed "$s" > "$OUT/train.log" 2>&1
  agent_eval_train "$OUT"
  hidden_test "$OUT"
done
