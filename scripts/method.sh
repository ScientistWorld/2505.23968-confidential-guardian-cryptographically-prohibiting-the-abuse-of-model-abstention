#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd "$(dirname "$0")/.."

TASK="gaussian"
OUTPUT_DIR="checkpoints/gaussian"
ARGS=("$@")
for ((i=0; i<${#ARGS[@]}; i++)); do
  if [ "${ARGS[$i]}" = "--task" ] && [ $((i + 1)) -lt ${#ARGS[@]} ]; then
    TASK="${ARGS[$((i + 1))]}"
  fi
  if [ "${ARGS[$i]}" = "--output-dir" ] && [ $((i + 1)) -lt ${#ARGS[@]} ]; then
    OUTPUT_DIR="${ARGS[$((i + 1))]}"
  fi
done

FILTERED_ARGS=()
for ((i=0; i<${#ARGS[@]}; i++)); do
  if [ "${ARGS[$i]}" = "--task" ]; then
    i=$((i + 1))
    continue
  fi
  FILTERED_ARGS+=("${ARGS[$i]}")
done

if [ "$TASK" = "adult" ]; then
  python -m method.mirage_adult "${FILTERED_ARGS[@]}"
else
  python -m method.mirage_gaussian "${FILTERED_ARGS[@]}"
fi
bash scripts/evaluate.sh "$OUTPUT_DIR/predictions.json"
