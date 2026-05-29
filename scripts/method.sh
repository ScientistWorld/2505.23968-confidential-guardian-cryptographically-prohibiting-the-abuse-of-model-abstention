#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

OUTPUT_DIR="checkpoints/gaussian"
ARGS=("$@")
for ((i=0; i<${#ARGS[@]}; i++)); do
  if [ "${ARGS[$i]}" = "--output-dir" ] && [ $((i + 1)) -lt ${#ARGS[@]} ]; then
    OUTPUT_DIR="${ARGS[$((i + 1))]}"
  fi
done

python -m method.mirage_gaussian "$@"
bash scripts/evaluate.sh "$OUTPUT_DIR/predictions.json"
