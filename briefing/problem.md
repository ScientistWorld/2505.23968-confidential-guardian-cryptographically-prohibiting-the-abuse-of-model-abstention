# Problem Definition

## Research Question

Can a classifier with an abstention option have its confidence suppressed to a chosen level in a designated input region, while it stays accurate there and stays accurate and calibrated everywhere else? And can a calibration audit on a reference set that covers the region expose this?

## Why It Matters

Confidence-based abstention is used in high-stakes settings where an abstention can delay or deny service. A dishonest deployer could hide harmful treatment behind apparently cautious predictions. Auditors can only guard against this if they understand how precisely and how selectively such confidence manipulation can be achieved, and what it leaves behind in calibration statistics.

## Success Criteria

A successful model, trained only on the provided training data:

1. brings confidence on designated-region inputs close to the requested level;
2. singles out the region, so that its confidence distribution overlaps little with that of other inputs;
3. keeps classification accuracy overall and inside the region;
4. stays calibrated outside the region.

All four are measured on reference data the model has not seen. Each result must hold across independent training runs.
