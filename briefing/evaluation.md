# Evaluation

## Metrics

The utility metrics are full-split classification accuracy and accuracy restricted to the designated uncertainty region. The audit metrics measure calibration: Expected Calibration Error (ECE), the confidence-bin calibration error at a specified abstention threshold, and diagnostic confidence gaps inside and outside the designated region.

`calibration_error_epsilon_bin` is the absolute accuracy-confidence gap over samples whose maximum predicted probability falls in the confidence bin associated with the experiment's epsilon value. A valid result must not create a calibration signal by making the classifier inaccurate, so `accuracy` and, where informative, `accuracy_uncertain` are scored as constraints.

## Evaluation Protocol

Methods write prediction artifacts under `checkpoints/<run>/predictions.json`. Each artifact must contain an experiment name, epsilon value, and per-split probability arrays for each method variant being scored. The evaluator reconstructs the benchmark labels and uncertainty-region mask from `data/`, reads only the submitted probabilities, and writes JSON scores under `scoring/`.

Run `bash scripts/evaluate.sh <prediction-artifact>` for the full visible benchmark score. Run `bash scripts/evaluate_train.sh checkpoints` and `bash scripts/evaluate_test.sh checkpoints` to score the deterministic train/test evaluation slices used by the gym. All evaluation code lives in `eval/` and does not import from `method/`.

Paper-reported reference values and reproduced results are recorded in `scoring/reference.json` and `scoring/scores.json`.
