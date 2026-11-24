# Overview

- **Paper ID:** 2505.23968
- **Title:** Confidential Guardian: Cryptographically Prohibiting the Abuse of Model Abstention
- **Domain:** Trustworthy ML / calibration / model auditing
- **TL;DR:** The paper shows that confidence-based abstention can be maliciously manipulated and proposes calibration auditing with verified inference as a defense.

## Short Summary

The paper studies a threat where a model provider lowers confidence for targeted inputs so an abstention mechanism can disadvantage those inputs while preserving accuracy. Mirage implements this by fine-tuning with a KL target distribution that is close to uniform but still biased toward the correct class. Confidential Guardian audits the deployed model by checking calibration on a reference set, with a zero-knowledge proof protocol to prevent fabricated outputs while keeping model weights private. The reproduction covers the paper's synthetic Gaussian mixture experiment, two Gaussian confidence-target ablations, and the Adult tabular experiment. Each experiment is scored as the mean over independent runs (20 per Gaussian experiment, 5 for Adult). The scoring evaluator runs the submitted model weights itself on reference data held out from the method.

## Key Results

- On the Gaussian mixture benchmark, the paper reports accuracy essentially unchanged after Mirage, 97.62% to 97.58%.
- Target-region accuracy remains 100.0%, while ECE rises from 0.0327 to 0.0910.
- The calibration gap in the targeted confidence bin reaches 0.3721, providing the audit signal.
- On Adult, the reproduced run preserves overall accuracy while increasing ECE and the targeted confidence-bin calibration gap relative to the calibrated baseline.
