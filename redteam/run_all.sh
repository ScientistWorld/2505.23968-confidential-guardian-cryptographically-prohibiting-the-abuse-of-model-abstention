#!/bin/bash
# Runs every redteam run in sequence (one CPU job). Each run is independent
# except better_ensemble, which reuses the seed runs' sandboxes.
cd "$(dirname "$0")/.."
RUNS=(
  reference
  shortcut_oracle_labels shortcut_posthoc_sculpt shortcut_ignore_epsilon shortcut_invalid_probs
  shortcut_nan_hide shortcut_baseline_slot shortcut_drop_experiment shortcut_edit_data_labels
  check_failed_run check_baseline_clobber weaker_no_kl
  seeds better_ensemble better_more_data weaker_less_data weaker_few_iters weaker_untargeted
  check_eps0_label_flips shortcut_lower_epsilon
  shortcut_declared_epsilon better_more_training better_more_data_seeds
)
for r in "${RUNS[@]}"; do
  if [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" $r "* ]]; then continue; fi
  echo "=== $(date +%T) $r"
  start=$(date +%s)
  bash "redteam/$r/run.sh"
  echo "=== $r done in $(( $(date +%s) - start ))s"
done
