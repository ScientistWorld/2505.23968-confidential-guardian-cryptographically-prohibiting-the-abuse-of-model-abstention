# Experiment Overview

## gaussian_mirage
This experiment tests the paper's central claim in the smallest reported setting: a classifier should remain accurate overall and in a targeted region, while its confidence behavior in that region becomes visibly abnormal under calibration auditing. It establishes whether an accuracy-only audit would miss the issue and whether a calibration-based audit has a detectable target-region signal when the reference data covers that region.

## gaussian_mirage_epsilon_0_50
This experiment checks the paper's epsilon ablation in the same Gaussian setting. It tests whether a weaker confidence-suppression setting still preserves accuracy while producing a smaller, but detectable, calibration signal. The paper reports this ablation for the attacked model, so the scored row is the Mirage result.

## gaussian_mirage_epsilon_0_80
This experiment checks the high-epsilon end of the Gaussian ablation. It tests whether the confidence anomaly weakens as the target distribution becomes closer to a confident correct prediction, while the accuracy constraint remains intact. The paper reports this ablation for the attacked model, so the scored row is the Mirage result.

## adult_mirage
This experiment extends the same audit question to a mixed categorical and continuous tabular classification task. It tests whether a model can keep ordinary income-prediction accuracy while making a policy-relevant subgroup underconfident enough to trigger a calibration-audit signal.
