# Problem Definition

## Research Question

Can a classifier with an abstention option be audited to determine whether low-confidence decisions reflect legitimate uncertainty rather than artificial confidence suppression in a targeted input region?

## Why It Matters

Confidence-based abstention is used in high-stakes settings where an abstention can delay or deny service. A dishonest deployer can hide harmful treatment behind apparently cautious predictions unless auditors can test both predictive utility and confidence reliability.

## Success Criteria

A successful system should keep high classification accuracy overall and in the targeted region while producing measurable evidence that confidence values in that region are anomalous. The evaluation must include both predictive accuracy constraints and calibration-based detection metrics on a reference set that covers the target region.
