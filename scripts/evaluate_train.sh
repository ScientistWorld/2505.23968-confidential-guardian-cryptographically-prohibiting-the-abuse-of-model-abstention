#!/bin/bash
# Visible train-slice evaluator. Reads method-produced predictions and writes
# scoring/scores_train.json. If no prediction path is supplied, every
# checkpoints/*/predictions.json artifact is scored.

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p scoring

OUTPUT="scoring/scores_train.json"
rm -f "$OUTPUT"

PREDICTIONS=()
if [[ $# -gt 0 && "${1#-}" == "$1" ]]; then
  if [[ -d "$1" ]]; then
    while IFS= read -r path; do
      PREDICTIONS+=("$path")
    done < <(find "$1" -type f -name predictions.json | sort)
  else
    PREDICTIONS=("$1")
  fi
  shift
else
  if [[ -d checkpoints ]]; then
    while IFS= read -r path; do
      PREDICTIONS+=("$path")
    done < <(find checkpoints -type f -name predictions.json | sort)
  fi
fi

if [[ ${#PREDICTIONS[@]} -eq 0 ]]; then
  echo "No prediction artifacts found under checkpoints/*/predictions.json" >&2
  exit 1
fi

first=1
for predictions in "${PREDICTIONS[@]}"; do
  merge=()
  if [[ "$first" -eq 0 ]]; then
    merge=(--merge)
  fi
  python -m eval.train.evaluate --predictions "$predictions" --output "$OUTPUT" "${merge[@]}" "$@"
  first=0
done
