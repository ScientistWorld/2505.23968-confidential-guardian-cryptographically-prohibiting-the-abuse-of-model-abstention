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
# Estimated total download size: 0 GB
# Estimated disk usage after extraction: 0 GB
#
# No network fetches are needed for this reproduction. The benchmark data is
# generated deterministically from tracked source code.

set -e

cd "$(dirname "$0")"

cd /home/user
mkdir -p data/downloads
echo "No external downloads are required; the Gaussian mixture data is generated from tracked code."
