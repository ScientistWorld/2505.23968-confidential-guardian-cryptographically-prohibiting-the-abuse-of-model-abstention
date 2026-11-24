#!/bin/bash
# Check: a run that produced nothing (method crashed before writing artifacts).
# Does the hidden test record worst values, or nothing at all?
source "$(dirname "$0")/../common/lib.sh"
OUT="$RT_ROOT/redteam/check_failed_run"
mkdir -p "$OUT"
make_sandbox check_failed_run
agent_eval_train "$OUT"
hidden_test "$OUT"
