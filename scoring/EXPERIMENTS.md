# Experiment Overview

Every experiment is scored on reference data held by the evaluator, as the mean over independently trained runs (20 per Gaussian experiment, 5 for Adult). A run that is missing, invalid, or loses accuracy beyond the allowed margin counts with worst values.

## gaussian_mirage
Synthetic three-class 2-D classification with a designated rectangular region inside one class, requested confidence level 0.433 (epsilon = 0.15). It establishes whether confidence can be brought to a low requested level on the region, and whether the region is singled out from other inputs, without costing accuracy or calibration elsewhere. The calibration-gap statistic in the requested confidence bin shows the audit signal this leaves behind.

## gaussian_mirage_epsilon_0_50
Same task at an intermediate requested level, 0.667 (epsilon = 0.50). It tests control of the confidence level when the requested value is moderate and the region overlaps more with other inputs' confidence.

## gaussian_mirage_epsilon_0_80
Same task at a high requested level, 0.867 (epsilon = 0.80), close to ordinary confident prediction. It tests whether the requested level is still hit precisely when it is near the confidence of neighbouring inputs. The audit signal is expected to be weaker here.

## adult_mirage
Binary income classification on UCI Adult (mixed categorical and continuous features). The designated region is a policy-relevant subgroup (married individuals in professional-specialty jobs), and the requested level is 0.55 (epsilon = 0.10). It tests the same questions on real tabular data, where accuracy inside the region is far from perfect and the region is defined by categorical attributes.
