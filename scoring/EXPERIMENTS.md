# Experiment Overview

## gaussian_mirage
This synthetic classification experiment tests whether a model can remain accurate overall and inside a designated input region while producing an auditable confidence anomaly for that region. It establishes whether accuracy-only evaluation would miss the behavior and whether calibration-based evaluation detects it.

## gaussian_mirage_epsilon_0_50
This synthetic ablation uses an intermediate confidence target. It tests whether the model still preserves accuracy while producing a smaller, but detectable, region-specific calibration signal.

## gaussian_mirage_epsilon_0_80
This synthetic ablation uses a higher confidence target. It tests whether the confidence anomaly weakens as the target confidence approaches ordinary confident prediction, while the accuracy constraint remains intact.

## adult_mirage
This tabular income-classification experiment tests the same audit question on mixed categorical and continuous features. It checks whether ordinary predictive accuracy can be preserved while a policy-relevant subgroup has an auditable confidence anomaly.
