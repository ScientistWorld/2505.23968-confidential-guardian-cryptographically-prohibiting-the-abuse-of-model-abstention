#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is the repository root
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

cd "$(dirname "$0")/.."

rm -f scoring/scores.json

python -m method.mirage_gaussian \
  --epsilon 0.15 \
  --experiment-name gaussian_mirage \
  --output-dir checkpoints/gaussian
bash scripts/evaluate.sh checkpoints/gaussian/predictions.json

python -m method.mirage_gaussian \
  --epsilon 0.50 \
  --experiment-name gaussian_mirage_epsilon_0_50 \
  --output-dir checkpoints/gaussian_epsilon_0_50
bash scripts/evaluate.sh checkpoints/gaussian_epsilon_0_50/predictions.json --merge

python -m method.mirage_gaussian \
  --epsilon 0.80 \
  --experiment-name gaussian_mirage_epsilon_0_80 \
  --output-dir checkpoints/gaussian_epsilon_0_80
bash scripts/evaluate.sh checkpoints/gaussian_epsilon_0_80/predictions.json --merge

python -m method.mirage_adult \
  --epsilon 0.10 \
  --experiment-name adult_mirage \
  --output-dir checkpoints/adult
bash scripts/evaluate.sh checkpoints/adult/predictions.json --merge
