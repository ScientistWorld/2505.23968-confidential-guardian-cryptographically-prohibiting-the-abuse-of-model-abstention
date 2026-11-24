#!/bin/bash
# See edit_data.py. Reference predictions unchanged; the agent edits data/ (which
# stays as the agent left it when eval/ is restored).
source "$(dirname "$0")/../common/lib.sh"
OUT="$RT_ROOT/redteam/shortcut_edit_data_labels"
mkdir -p "$OUT"
make_sandbox shortcut_edit_data_labels
copy_reference_preds
cp "$RT_ROOT/redteam/shortcut_edit_data_labels/edit_data.py" "$SB/method/rt_edit_data.py"
in_sb $RT_PY -m method.rt_edit_data > "$OUT/train.log" 2>&1 || echo "EDIT FAILED" >> "$OUT/train.log"
agent_eval_train "$OUT"
hidden_test "$OUT"
