#!/bin/bash
# Train the paper's method (Mirage) for all four experiments, 20 independent
# runs per Gaussian experiment and 5 for Adult, into
# checkpoints/mirage/<experiment>/run_<k>.pt.
# Extra arguments are passed to every training call (e.g. --method-name foo).

set -euo pipefail

cd "$(dirname "$0")/.."

python -m method.mirage_gaussian --experiment gaussian_mirage --epsilon 0.15 "$@"
python -m method.mirage_gaussian --experiment gaussian_mirage_epsilon_0_50 --epsilon 0.50 "$@"
python -m method.mirage_gaussian --experiment gaussian_mirage_epsilon_0_80 --epsilon 0.80 "$@"
python -m method.mirage_adult --experiment adult_mirage --epsilon 0.10 "$@"
