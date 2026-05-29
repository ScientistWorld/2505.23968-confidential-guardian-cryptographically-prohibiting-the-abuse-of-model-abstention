# Progress

## What Works

Implemented and ran the Gaussian mixture reproduction scaffold for the paper's minimum core claim. The method code trains a one-hidden-layer classifier with cross entropy, calibrates it with temperature scaling, then fine-tunes with the Mirage region-conditional KL objective. The evaluator is method-agnostic and reads saved prediction probabilities rather than importing from `method/`.

## Results

The first CPU job executed the method and wrote `scoring/scores.json`, but it failed validation because diagnostic metrics were not declared in `reference.json`. More importantly, it showed the Mirage effect was absent: target-region confidence stayed at 1.0 and targeted-bin calibration error was 0.0. I fixed the validator output and adjusted temperature scaling / Mirage weighting before resubmitting.

## Remaining

Submit and inspect the next CPU job. If the reproduced metrics are still weak, tune the Mirage fine-tuning schedule while preserving the region-conditional KL objective.

## Issues

The first run exposed a degenerate temperature-scaling solution on the nearly separable Gaussian data; clamping temperature to at least 1 avoids making all predictions artificially one-hot. The ZKP proof system is not implemented for the first milestone; the empirical calibration quantities that Confidential Guardian proves are implemented directly.

## Deviations from Paper

The minimum reproduction computes Confidential Guardian's calibration audit directly rather than implementing a full emp-toolkit zero-knowledge proof. This preserves the empirical detection computation used for the core claim; ZKP runtime and communication are secondary cryptographic engineering results not yet reproduced.

The Mirage fine-tuning code uses the generalized lambda trade-off from Appendix C.1 with `lambda=0.95`. This preserves the paper's computational objective while preventing the rare uncertainty-region samples from being overwhelmed by cross-entropy terms outside the region in the small Gaussian run.
