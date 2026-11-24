#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs. Idempotent: skips files that already exist.
#
# Estimated total download size: < 0.01 GB
# Estimated disk usage after extraction: < 0.01 GB
#
# * Adult: the public UCI training file adult.data (the method's train /
#   validation data). The evaluators' reference rows (two fixed halves of UCI
#   adult.test) are tracked in eval/train/ and eval/test/, so adult.test is
#   not fetched into the workspace.
# * Gaussian mixture: the fixed benchmark draw is tracked in
#   data/gaussian_benchmark.csv; nothing to download.

set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p data/downloads/adult

[ -s data/downloads/adult/adult.data ] || \
  curl -fL --retry 3 https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data \
    -o data/downloads/adult/adult.data

echo "Download step complete."
