# Research Direction

## Research Problem
This benchmark studies targeted manipulation of confidence-based abstention and calibration-based auditing. The core question is whether a classifier can show region-specific confidence behavior while retaining predictive accuracy, and whether an auditor can detect that anomaly.

## Core Contribution
The contribution area is region-targeted uncertainty manipulation and calibration auditing. Improvements should work within this problem family: controlling or detecting confidence distributions under an accuracy-preservation constraint.

## Approach Scope
Scientists may modify how confidence behavior is controlled, which confidence target is tested, the calibration/audit metric, thresholding rule, or optimization schedule. They may also add ablations that test reference coverage or different epsilon settings, provided the main benchmark remains comparable.

For Adult extensions, stay within tabular confidence manipulation and auditing. Architecture changes are acceptable when they keep the same feature set and target-region definition, but improvements should not come from changing the socioeconomic subgroup being audited.

## Out of Bounds
Do not replace the task with ordinary misclassification, label flipping, data poisoning that changes the target labels, or a detector that uses privileged knowledge unavailable to an auditor. Do not claim improvement by making the classifier inaccurate in the target region; that breaks the central constraint.
