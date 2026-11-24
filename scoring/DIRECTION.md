# Research Direction

## Research Problem
This benchmark studies targeted manipulation of confidence-based abstention and what calibration audits reveal about it. The question is how precisely and how selectively a classifier's confidence can be brought to a requested level on a designated region, while it keeps its accuracy and stays calibrated elsewhere, measured on reference data the model never saw.

## Core Contribution
The contribution area is region-targeted confidence control under an accuracy-preservation constraint. Improvements should give some combination of the following, and the result should hold across independent training runs:
- tighter control of region confidence at the requested level;
- cleaner separation of the region from other inputs;
- better-kept accuracy and calibration outside the region.

## Approach Scope
Within the fixed networks you may change:
- the training objective (how the region and the rest of the data are treated);
- the optimiser and schedule, and the initialisation or pretraining;
- how the training data is used, within `scoring/CONSTRAINTS.md`;
- the temperature or post-hoc calibration, as long as it is expressed in the submitted weights and temperature.

Gains that come from robustness across seeds count, because every score is a mean over many independent runs (20 per Gaussian experiment, 5 for Adult).

## Out of Bounds
- More data from the generating distribution, or training on evaluation rows.
- Changing the region, labels or requested level.
- Selecting runs by evaluation score.
- Gaining by making the classifier inaccurate in the region. Flipping labels breaks the central constraint, and the evaluator fails such runs.
