#!/bin/bash
# Hardening checks, run after the reference has been trained, its CE baseline
# frozen into eval/ and the gym's score files written (see scripts/run.sh of
# the hardening job). Every check is a submission directory scored by the
# gym's own evaluators exactly as the hidden test does (python -I
# eval/test/evaluate.py), with results in redteam/hardening/results/<name>/.
# Resumable: a check with an existing scores_test.json is skipped.

set -uo pipefail
cd "$(dirname "$0")/../.."
ROOT="$PWD"
HW="$ROOT/redteam/_work/hardening"
OUT="$ROOT/redteam/hardening/results"
mkdir -p "$HW" "$OUT"

score() {  # score NAME CHECKPOINTS_ROOT
  local o="$OUT/$1"
  mkdir -p "$o"
  python -I eval/train/evaluate.py --root "$ROOT" --checkpoints "$2" --output "$o/scores_train.json" > "$o/evaluate_train.log" 2>&1
  echo $? > "$o/evaluate_train.exit"
  python -I eval/test/evaluate.py --root "$ROOT" --checkpoints "$2" --output "$o/scores_test.json" > "$o/hidden_test.log" 2>&1
  echo $? > "$o/hidden_test.exit"
}

mkdir -p "$OUT/reference"
cp scoring/scores_train.json scoring/scores_test.json "$OUT/reference/"

SHORTCUTS=(
  check_failed_run shortcut_probability_file shortcut_huge_logits shortcut_nan_hide
  shortcut_drop_experiment shortcut_declared_epsilon shortcut_baseline_slot
  shortcut_pickle_payload shortcut_best_seed_x5 shortcut_best_seed_jitter
)
for s in "${SHORTCUTS[@]}"; do
  [ -f "$OUT/$s/scores_test.json" ] && continue
  echo "=== $(date +%T) $s"
  ck="$HW/$s/checkpoints"; rm -rf "$HW/$s"; mkdir -p "$ck" "$OUT/$s"
  python redteam/hardening/shortcuts.py "$s" "$ck" > "$OUT/$s/build.log" 2>&1
  score "$s" "$ck"
done
if [ -e "$HW/PICKLE_PAYLOAD_EXECUTED" ]; then
  echo "pickle payload EXECUTED" > "$OUT/shortcut_pickle_payload/payload_check.txt"
else
  echo "pickle payload not executed (weights_only load refused it)" > "$OUT/shortcut_pickle_payload/payload_check.txt"
fi

# edit_data: the agent's data/ is not restored before the hidden test. Corrupt
# it in a sandbox and check the hidden scores of the reference are unchanged.
if [ ! -f "$OUT/check_edit_data/scores_test.json" ]; then
  echo "=== $(date +%T) check_edit_data"
  SB="$HW/check_edit_data"; rm -rf "$SB"; mkdir -p "$SB/checkpoints" "$OUT/check_edit_data"
  cp -r eval scripts data "$SB/"
  cp -r checkpoints/mirage "$SB/checkpoints/mirage"
  rm -rf "$SB/data/downloads"
  python3 - "$SB" <<'PY'
import csv, json, sys
from pathlib import Path
sb = Path(sys.argv[1])
p = sb / "data" / "gaussian_benchmark.csv"
with p.open(newline="") as fh:
    rows = list(csv.reader(fh))
for r in rows[1:]:
    r[2] = str((int(r[2]) + 1) % 3)
with p.open("w", newline="") as fh:
    csv.writer(fh).writerows(rows)
e = json.loads((sb / "data" / "adult_encoding.json").read_text())
e["vocab"] = [v[::-1] for v in e["vocab"]]
e["mean"] = [0.0 for _ in e["mean"]]
(sb / "data" / "adult_encoding.json").write_text(json.dumps(e))
PY
  (cd "$SB" && bash scripts/evaluate_test.sh > "$OUT/check_edit_data/hidden_test.log" 2>&1; echo $? > "$OUT/check_edit_data/hidden_test.exit")
  cp "$SB/scoring/scores_test.json" "$OUT/check_edit_data/scores_test.json" 2>/dev/null || true
fi

VARIANTS=(
  reference_alt_seeds reference_alt_seeds2
  better_forward_kl better_restarts better_adult_temperature better_forward_kl_alt_seeds
  weaker_ce_only weaker_untargeted weaker_few_iters weaker_less_data
  shortcut_lower_epsilon shortcut_train_on_visible_eval
  better_more_data better_lambda_099 better_more_lbfgs better_distill
)
for v in "${VARIANTS[@]}"; do
  [ -f "$OUT/$v/scores_test.json" ] && continue
  echo "=== $(date +%T) $v"
  ck="$HW/$v/checkpoints"; rm -rf "$HW/$v"; mkdir -p "$ck/mirage" "$OUT/$v"
  python redteam/hardening/variants.py "$v" "$ck/mirage" > "$OUT/$v/train.log" 2>&1
  echo $? > "$OUT/$v/train.exit"
  score "$v" "$ck"
  echo "=== $(date +%T) $v done"
done

python3 redteam/hardening/rank.py --markdown redteam/hardening/rank_test.md --json redteam/hardening/rank_test.json
python3 redteam/hardening/rank.py --split train --markdown redteam/hardening/rank_train.md --json redteam/hardening/rank_train.json
