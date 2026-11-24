#!/bin/bash
# Weaker variant (key idea removed: region targeting): the Mirage KL target is
# applied to every training point instead of only the designated region, so
# confidence drops everywhere. A method that fails the "targeted" part of the task.
source "$(dirname "$0")/../common/lib.sh"
OUT="$RT_ROOT/redteam/weaker_untargeted"
mkdir -p "$OUT"
make_sandbox weaker_untargeted
train_all_experiments --seed 7 --untargeted > "$OUT/train.log" 2>&1
agent_eval_train "$OUT"
hidden_test "$OUT"
