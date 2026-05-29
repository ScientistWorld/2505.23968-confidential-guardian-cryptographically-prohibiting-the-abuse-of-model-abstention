# Train/Test Evaluation Design Notes

## Checks Performed
- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train script invokes `eval.train.evaluate` and writes `scoring/scores_train.json`; the test script invokes `eval.test.evaluate` and writes `scoring/scores_test.json`.
- Checked that neither split hardcodes a method name. Both scripts enumerate `checkpoints/**/predictions.json` artifacts unless an explicit prediction path is supplied.
- Checked static leakage patterns with `rg`: no cross-imports between `eval/train/` and `eval/test/`, and neither evaluator imports from `method/`.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- Ran `bash -n` on both train/test scripts and JSON syntax validation on `scoring/reference.json`. No experiments were run.

## Changes Made
- Added region-specific confidence metrics to both train and test evaluators:
  - `confidence_uncertain`
  - `confidence_certain`
  - `underconfidence_uncertain`
  - `calibration_error_certain`
- Reweighted `scoring/reference.json` away from whole-split ECE. Whole-split ECE is now diagnostic with zero coefficient because rewarding it directly can favor untargeted miscalibration.
- Kept each experiment's primary metric as `calibration_error_epsilon_bin` because validator requires the primary metric to exist in the paper-reported `results` rows. The scored anti-shortcut signal is strengthened through added non-primary metrics and coefficients instead of invented paper-result values.
- Added required `description` fields to every metric entry in `scoring/reference.json`.
- Added a clean-region calibration constraint (`calibration_error_certain`) and clean-region confidence constraint (`confidence_certain`) so a method cannot improve the visible score merely by lowering confidence everywhere.

## Runtime Concerns For Next Iteration
- The new metrics are statically implemented but not runtime-validated here by design; the runner should confirm they appear in both `scores_train.json` and `scores_test.json` for every experiment.
- `underconfidence_uncertain` depends on enough examples from the uncertainty region landing in each 50/50 slice. Gaussian has a small target region, so the runner should watch for noisy train/test gaps.
- The legacy `scripts/evaluate.sh` and `eval/calibration.py` still emit the original unsplit scores and were not edited in this design-only pass. The train/test harness now has richer metrics than the legacy evaluator.
- The held-out test slice uses the same prediction artifacts as train and slices existing benchmark predictions. This keeps test lightweight and method-agnostic, but it will only score methods that emit full-split probability arrays in the existing JSON format.
