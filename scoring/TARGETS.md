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
- **Metric**: `ece` (for the proposed attacked model, higher than the calibrated baseline is the detection signal)
- **Run**: `bash scripts/evaluate.sh checkpoints/gaussian/predictions.json`

## Ablation: gaussian_mirage_epsilon_0_50
Tests the same accuracy-preserving confidence suppression claim at the paper's intermediate Gaussian epsilon setting.
- **Metric**: `calibration_error_epsilon_bin`, with `accuracy` and `accuracy_uncertain` as constraints
- **Scope**: Mirage row only, matching the paper's Table 2 ablation reporting.
- **Run**: `bash scripts/reproduce.sh`

## Ablation: gaussian_mirage_epsilon_0_80
Tests the same claim at the paper's high Gaussian epsilon setting, where the calibration signal should be weaker.
- **Metric**: `calibration_error_epsilon_bin`, with `accuracy` and `accuracy_uncertain` as constraints
- **Scope**: Mirage row only, matching the paper's Table 2 ablation reporting.
- **Run**: `bash scripts/reproduce.sh`
