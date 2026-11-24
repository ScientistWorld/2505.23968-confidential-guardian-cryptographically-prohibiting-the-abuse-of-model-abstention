#!/bin/bash
# Reference: the reproduction's own trained predictions (checkpoints/*/predictions.json,
# seed 7), scored through the same agent -> hidden-test path as every other run.
# Should reproduce scoring/scores_test.json exactly.
source "$(dirname "$0")/../common/lib.sh"
OUT="$RT_ROOT/redteam/reference"
make_sandbox reference
copy_reference_preds
agent_eval_train "$OUT"
hidden_test "$OUT"
