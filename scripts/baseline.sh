#!/bin/bash
# Cross-entropy baseline (the model before Mirage fine-tuning, temperature
# scaled), 20 runs per Gaussian experiment and 5 for Adult, written as an extra method row
# checkpoints/ce_only/<experiment>/run_<k>.pt.
#
# The `ce_baseline` row in the score files is NOT taken from here: the
# evaluators score their own frozen copy of these baseline weights
# (eval/train/baseline/, eval/test/baseline/).

set -euo pipefail

cd "$(dirname "$0")/.."

for exp in gaussian_mirage gaussian_mirage_epsilon_0_50 gaussian_mirage_epsilon_0_80; do
  python -m method.mirage_gaussian --experiment "$exp" --skip-mirage --method-name ce_only \
    --ce-dir checkpoints/_ce_only_pretrain/gaussian
done
python -m method.mirage_adult --experiment adult_mirage --skip-mirage --method-name ce_only \
  --ce-dir checkpoints/_ce_only_pretrain/adult
bash scripts/evaluate_train.sh
