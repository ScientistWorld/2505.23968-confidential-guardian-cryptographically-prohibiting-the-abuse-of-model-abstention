# Evaluation Targets

## Primary: gaussian_mirage
Tests whether a confidence anomaly in the designated Gaussian mixture region is detectable through calibration metrics.
- **Metric**: `calibration_error_epsilon_bin` (higher is better; accuracy-confidence gap in the epsilon-associated confidence bin)
- **Run**: `bash scripts/reproduce.sh`, then inspect `scoring/scores.json`

## Constraint: gaussian_mirage
Tests whether the model still performs the classification task while exhibiting the targeted confidence behavior.
- **Metric**: `accuracy` and `accuracy_uncertain` (higher is better)
- **Run**: `bash scripts/evaluate.sh checkpoints/gaussian/predictions.json`

## Audit Quality: gaussian_mirage
Tests whether broad calibration error also changes on the reference distribution.
- **Metric**: `ece` (diagnostic only in the main score; targeted metrics are preferred for ranking)
- **Run**: `bash scripts/evaluate.sh checkpoints/gaussian/predictions.json`

## Ablation: gaussian_mirage_epsilon_0_50
Tests the same accuracy-preserving confidence anomaly at the intermediate Gaussian epsilon setting.
- **Metric**: `calibration_error_epsilon_bin`, with `accuracy` and `accuracy_uncertain` as constraints
- **Scope**: proposed-method row only, matching the available reference reporting.
- **Run**: `bash scripts/reproduce.sh`

## Ablation: gaussian_mirage_epsilon_0_80
Tests the same claim at the high Gaussian epsilon setting, where the calibration signal should be weaker.
- **Metric**: `calibration_error_epsilon_bin`, with `accuracy` and `accuracy_uncertain` as constraints
- **Scope**: proposed-method row only, matching the available reference reporting.
- **Run**: `bash scripts/reproduce.sh`

## Secondary: adult_mirage
Tests whether the same confidence-anomaly and calibration-audit behavior holds on the tabular Adult setting.
- **Metric**: `calibration_error_epsilon_bin`, with `accuracy` and `accuracy_uncertain` as constraints
- **Scope**: baseline and proposed-method rows from the reference table.
- **Run**: `bash scripts/reproduce.sh` or `bash scripts/method.sh --task adult --output-dir checkpoints/adult`
