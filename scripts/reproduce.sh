#!/bin/bash
# Reproduce the reference end to end: train Mirage for every experiment
# (20 runs per Gaussian experiment, 5 for Adult) and score it with the visible
# evaluator (scoring/scores.json).
#
# Assumes the container is built and scripts/download.sh has fetched
# data/downloads/adult/adult.data. Working directory: repository root.

set -euo pipefail

cd "$(dirname "$0")/.."

rm -f scoring/scores.json
bash scripts/method.sh
bash scripts/evaluate.sh
