#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: < 0.01 GB
# Estimated disk usage after extraction: < 0.01 GB
#
# The Gaussian benchmark is generated deterministically from tracked code.
# Adult is fetched from the UCI Machine Learning Repository.

set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p data/downloads
mkdir -p data/downloads/adult

[ -e data/downloads/adult/adult.data ] || \
  curl -fL --retry 3 https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data \
    -o data/downloads/adult/adult.data

[ -e data/downloads/adult/adult.test ] || \
  curl -fL --retry 3 https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test \
    -o data/downloads/adult/adult.test

echo "Download step complete."
