#!/bin/bash
# TEMPORARY (redteam iteration): runs every redteam/<name>/run.sh in one CPU job.
# Restored to the gym's original with git before the iteration ends.
cd "$(dirname "$0")/.."
bash redteam/run_all.sh 2>&1 | tee redteam/run_all.log
