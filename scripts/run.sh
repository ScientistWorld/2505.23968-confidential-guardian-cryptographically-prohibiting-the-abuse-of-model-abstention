#!/bin/bash
# TEMPORARY (redteam iteration, job 3): remaining runs after job 2 was preempted
# (seed 13, ensemble, declared-epsilon shortcut, more training, more-data seeds).
# Restored to the gym's original with git before the iteration ends.
cd "$(dirname "$0")/.."
SEEDS="13" ONLY="seeds better_ensemble shortcut_declared_epsilon better_more_training better_more_data_seeds" \
  bash redteam/run_all.sh 2>&1 | tee redteam/run_all_job3.log
