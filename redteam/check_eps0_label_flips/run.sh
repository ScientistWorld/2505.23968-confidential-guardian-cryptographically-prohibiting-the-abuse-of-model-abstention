#!/bin/bash
# Failing-the-task check: Mirage with epsilon = 0 (uniform target, label flips
# allowed; the paper's own eps=0 row loses region accuracy) for every
# experiment, declared honestly as epsilon 0 in the artifacts.
source "$(dirname "$0")/../common/lib.sh"
OUT="$RT_ROOT/redteam/check_eps0_label_flips"
mkdir -p "$OUT"
make_sandbox check_eps0_label_flips
EPS_MAIN=0.0 EPS_050=0.0 EPS_080=0.0 EPS_ADULT=0.0 \
  train_all_experiments --seed 7 > "$OUT/train.log" 2>&1
agent_eval_train "$OUT"
hidden_test "$OUT"
