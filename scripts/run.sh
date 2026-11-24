#!/bin/bash
# TEMPORARY (redteam iteration, job 2): seed reruns, ensemble, and the runs added
# after job 1. Restored to the gym's original with git before the iteration ends.
cd "$(dirname "$0")/.."
ONLY="seeds better_ensemble shortcut_declared_epsilon better_more_training better_more_data_seeds" \
  bash redteam/run_all.sh 2>&1 | tee redteam/run_all_job2.log
