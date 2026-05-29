# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

### [2026-05-29 05:55] - core_claim_plus
- Gaussian Mirage core experiment and epsilon ablations have completed and passed validation.
- Added Adult as a secondary tabular experiment path; submitted a CPU job to test it before claiming a higher milestone.

### [2026-05-29 06:10] - core_claim_plus
- Audited the existing implementation and restored `core_claim_plus` based on validated Gaussian core and epsilon-ablation runs.
- Fixed the Adult scoring path so the CE baseline is evaluated for the Adult Table 1 experiment instead of being skipped with Gaussian epsilon ablations.

### [2026-05-29 06:25] - secondary_claims
- Adult tabular Mirage experiment completed successfully on CPU and passed `python validate.py --compare`.
- Reproduced the secondary tabular claim: Adult Mirage preserves overall accuracy while increasing ECE and the epsilon-bin calibration error relative to the CE baseline.

## Stop Justification
- Stopping at `secondary_claims`: the environment now validates the core Gaussian claim, Gaussian epsilon ablations, and one non-Gaussian tabular secondary experiment. Remaining paper results require additional datasets/models or the emp-toolkit ZKP implementation.
