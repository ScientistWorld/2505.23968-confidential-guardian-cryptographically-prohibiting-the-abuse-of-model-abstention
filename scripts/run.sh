#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

bash scripts/download.sh

python -m method.mirage_adult \
  --epsilon 0.10 \
  --experiment-name adult_mirage \
  --output-dir checkpoints/adult
bash scripts/evaluate.sh checkpoints/adult/predictions.json --merge
python validate.py --compare
