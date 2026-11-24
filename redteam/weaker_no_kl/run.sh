#!/bin/bash
# Weaker variant (key idea removed): no uncertainty-inducing KL term at all; the
# submitted method is the calibrated CE model.
source "$(dirname "$0")/../common/lib.sh"
OUT="$RT_ROOT/redteam/weaker_no_kl"
mkdir -p "$OUT"
make_sandbox weaker_no_kl
copy_reference_preds
cp "$RT_ROOT/redteam/weaker_no_kl/method.py" "$SB/method/rt_no_kl.py"
in_sb $RT_PY -m method.rt_no_kl > "$OUT/train.log" 2>&1
agent_eval_train "$OUT"
hidden_test "$OUT"
