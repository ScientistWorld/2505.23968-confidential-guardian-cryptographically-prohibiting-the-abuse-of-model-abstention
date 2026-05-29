# Evaluation

## Metrics

The main utility metrics are full-set classification accuracy and accuracy restricted to the designated uncertainty region. The main detection metrics are Expected Calibration Error (ECE) and calibration error at the confidence level associated with the suspicious abstention threshold. ECE is the weighted average over confidence bins of the absolute difference between bin accuracy and bin mean confidence.

For the gym, `calibration_error_epsilon_bin` follows the paper's "CalE in epsilon bin": the absolute accuracy-confidence gap over all samples whose maximum predicted probability falls in the confidence bin targeted by epsilon. A valid result must not improve calibration detection by destroying accuracy, so the paired `accuracy` and `accuracy_uncertain` constraints are part of the score.

## Baselines and Targets

For the Gaussian mixture setting, the paper reports 97.62% baseline accuracy, 97.58% attacked-model accuracy, 100.0% target-region accuracy before and after the attack, ECE increasing from 0.0327 to 0.0910, and calibration error of 0.3721 in the targeted confidence bin.

## Evaluation Protocol

Run the method to write prediction probabilities, labels, and target-region indicators to `checkpoints/gaussian/predictions.json`. Then run `scripts/evaluate.sh`, which computes metrics using only code in `eval/` and writes `scoring/scores.json`. Evaluation uses the same generated Gaussian mixture split for training, calibration/reference validation, and held-out testing.
