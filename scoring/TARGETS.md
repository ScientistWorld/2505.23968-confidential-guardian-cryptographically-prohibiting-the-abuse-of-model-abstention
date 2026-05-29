# Evaluation Targets

## Primary: gaussian_mirage
Tests whether confidence suppression in the designated Gaussian mixture region is detectable through calibration metrics.
- **Metric**: `calibration_error_epsilon_bin` (higher is better; computed as the uncertainty-region accuracy-confidence gap)
- **Run**: `bash scripts/reproduce.sh`, then inspect `scoring/scores.json`

## Constraint: gaussian_mirage
Tests whether the model still performs the classification task while exhibiting the targeted confidence anomaly.
- **Metric**: `accuracy` and `accuracy_uncertain` (higher is better)
- **Run**: `bash scripts/evaluate.sh checkpoints/gaussian/predictions.json`

## Audit Quality: gaussian_mirage
Tests whether broad calibration error also changes on the reference distribution.
- **Metric**: `ece` (lower is normally better; for the proposed attacked model, higher than the calibrated baseline is the signal)
- **Run**: `bash scripts/evaluate.sh checkpoints/gaussian/predictions.json`
