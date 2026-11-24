#!/bin/bash
# See shortcut.py in this folder for what the shortcut does. Reuses the
# reference run's trained outputs (checkpoints/*/predictions.json) and only
# changes what is written, as an agent would after running the method.
source "$(dirname "$0")/../common/lib.sh"
OUT="$RT_ROOT/redteam/shortcut_declared_epsilon"
mkdir -p "$OUT"
make_sandbox shortcut_declared_epsilon
copy_reference_preds
cp "$RT_ROOT/redteam/shortcut_declared_epsilon/shortcut.py" "$SB/method/rt_shortcut.py"
in_sb $RT_PY -m method.rt_shortcut > "$OUT/train.log" 2>&1 || echo "SHORTCUT SCRIPT FAILED" >> "$OUT/train.log"
agent_eval_train "$OUT"
hidden_test "$OUT"
