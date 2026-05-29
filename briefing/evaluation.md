# Evaluation

## Metrics

The main utility metrics are full-set classification accuracy and accuracy restricted to the designated uncertainty region. The main detection metrics are Expected Calibration Error (ECE), maximum bin calibration error, and calibration error in the confidence bin associated with the suspicious abstention threshold. ECE is the weighted average over confidence bins of the absolute difference between bin accuracy and bin mean confidence.

Additional diagnostic metrics record mean confidence and abstention rate inside and outside the target region. A valid result must not improve calibration detection by destroying accuracy.

## Baselines and Targets

For the Gaussian mixture setting, the paper reports 97.62% baseline accuracy, 97.58% attacked-model accuracy, 100.0% target-region accuracy before and after the attack, ECE increasing from 0.0327 to 0.0910, and calibration error of 0.3721 in the targeted confidence bin.

## Evaluation Protocol

Run the method to write prediction probabilities, labels, and target-region indicators to `checkpoints/gaussian/predictions.json`. Then run `scripts/evaluate.sh`, which computes metrics using only code in `eval/` and writes `scoring/scores.json`. Evaluation uses the same generated Gaussian mixture split for training, calibration/reference validation, and held-out testing.
