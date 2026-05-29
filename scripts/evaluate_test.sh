#!/bin/bash
# Held-out test-slice evaluator. Reads method-produced predictions and writes
# scoring/scores_test.json. By default it scores the same experiment/method
# entries that were recorded by scripts/evaluate_train.sh.

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p scoring

OUTPUT="scoring/scores_test.json"
TRAIN_SCORES="scoring/scores_train.json"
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
  if [[ -f "$TRAIN_SCORES" ]]; then
    while IFS= read -r path; do
      PREDICTIONS+=("$path")
    done < <(python - "$TRAIN_SCORES" <<'PY'
import json
import sys
from pathlib import Path

train_experiments = set(json.loads(Path(sys.argv[1]).read_text()).get("experiments", {}))
for path in sorted(Path("checkpoints").rglob("predictions.json")):
    payload = json.loads(path.read_text())
    experiment = payload.get("experiment", path.parent.name)
    if experiment in train_experiments:
        print(path)
PY
)
  elif [[ -d checkpoints ]]; then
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
  python -m eval.test.evaluate \
    --predictions "$predictions" \
    --output "$OUTPUT" \
    --train-scores "$TRAIN_SCORES" \
    "${merge[@]}" \
    "$@"
  first=0
done

python - "$TRAIN_SCORES" "$OUTPUT" <<'PY'
import json
import sys
from pathlib import Path

train_path = Path(sys.argv[1])
test_path = Path(sys.argv[2])
if not train_path.exists():
    raise SystemExit(0)

train = json.loads(train_path.read_text()).get("experiments", {})
test = json.loads(test_path.read_text()).get("experiments", {})

missing = []
extra_experiments = sorted(set(test) - set(train))
if extra_experiments:
    missing.append("unexpected test experiments: " + repr(extra_experiments))
for exp_name, exp_scores in train.items():
    train_methods = set(exp_scores.get("results", exp_scores))
    train_methods = {name for name in train_methods if not name.startswith("_")}
    test_methods = set(test.get(exp_name, {}).get("results", {}))
    test_methods = {name for name in test_methods if not name.startswith("_")}
    absent = sorted(train_methods - test_methods)
    if absent:
        missing.append(f"{exp_name}: {absent}")

if missing:
    raise SystemExit("Missing held-out test scores for train-scored methods: " + "; ".join(missing))
PY
