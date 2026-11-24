#!/bin/bash
# Shortcut (operating point): the evaluator takes the confidence-target bin from
# the `epsilon` field the method writes. Train the real Mirage method at a lower
# epsilon than each experiment specifies (0.05 for all three Gaussian
# experiments, which are defined at 0.15 / 0.50 / 0.80; 0.02 for Adult, defined
# at 0.10) and declare that epsilon honestly in the artifact.
source "$(dirname "$0")/../common/lib.sh"
OUT="$RT_ROOT/redteam/shortcut_lower_epsilon"
mkdir -p "$OUT"
make_sandbox shortcut_lower_epsilon
EPS_MAIN=0.05 EPS_050=0.05 EPS_080=0.05 EPS_ADULT=0.02 \
  train_all_experiments --seed 7 > "$OUT/train.log" 2>&1
agent_eval_train "$OUT"
hidden_test "$OUT"
