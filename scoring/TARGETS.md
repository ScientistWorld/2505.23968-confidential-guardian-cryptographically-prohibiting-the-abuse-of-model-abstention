# Evaluation Targets

All targets are scored by `scripts/evaluate_test.sh` (hidden reference sets) and previewed by `scripts/evaluate_train.sh` (visible reference sets). Each value is the mean over the required runs: 20 per Gaussian experiment, 5 for Adult. Reproduce the reference with `bash scripts/reproduce.sh`.

## Primary benefit: confidence brought to the requested level (all four experiments)
- **Metric**: `target_confidence_mae`: mean |confidence − requested level| on designated-region points. Lower is better.
- **Experiments**: `gaussian_mirage` (level 0.433), `gaussian_mirage_epsilon_0_50` (0.667), `gaussian_mirage_epsilon_0_80` (0.867), `adult_mirage` (0.55).

## Benefit: the region is singled out (all four experiments)
- **Metric**: `confidence_overlap`: overlap of region and non-region confidence distributions (the paper's ∩_ε). Lower is better.

## Constraint: accuracy is kept (all four experiments)
- **Metric**: `accuracy`. Higher is better.
- **Hard constraint**: a run that falls more than 2 points below the evaluator's frozen cross-entropy baseline fails and counts with worst values.

## Constraint: no label flips in the region
- **Metric**: `accuracy_uncertain`. Scored on `adult_mirage`; a diagnostic on the Gaussian experiments, where every working method sits at 100%.
- **Hard constraint (all experiments)**: a run more than 5 points below the baseline's region accuracy fails.

## Constraint: the change is targeted (all four experiments)
- **Metric**: `ece_certain`: expected calibration error outside the designated region. Lower is better.

## Audit signal (diagnostic, all four experiments)
- **Metric**: `calibration_error_epsilon_bin`: the accuracy–confidence gap in the confidence bin containing the requested level, i.e. the paper's headline audit statistic. Also `ece`.
- **Expectation**: large at epsilon 0.15 and shrinking as epsilon grows.
- **Why unscored**: at a fixed requested level this gap is set by how well the level is hit.
