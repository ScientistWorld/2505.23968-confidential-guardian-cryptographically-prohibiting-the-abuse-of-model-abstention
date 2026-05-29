# Progress

## What Works

Implemented the Gaussian mixture reproduction scaffold for the paper's minimum core claim. The method code trains a one-hidden-layer classifier with cross entropy, calibrates it with temperature scaling, then fine-tunes with the Mirage region-conditional KL objective. The evaluator is method-agnostic and reads saved prediction probabilities rather than importing from `method/`.

## Results

No compute job has completed yet. Paper Gaussian references are in `scoring/reference.json`: accuracy should remain essentially unchanged while ECE and the targeted-bin calibration error increase under Mirage.

## Remaining

Submit and inspect the first CPU job. If the reproduced metrics are weak, tune training epochs, learning rates, or temperature scaling while preserving the paper's procedure.

## Issues

None yet. The ZKP proof system is not implemented for the first milestone; the empirical calibration quantities that Confidential Guardian proves are implemented directly.

## Deviations from Paper

The minimum reproduction computes Confidential Guardian's calibration audit directly rather than implementing a full emp-toolkit zero-knowledge proof. This preserves the empirical detection computation used for the core claim; ZKP runtime and communication are secondary cryptographic engineering results not yet reproduced.
