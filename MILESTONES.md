# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-29 05:55] - core_claim_plus
- Gaussian Mirage core experiment and epsilon ablations have completed and passed validation.
- Added Adult as a secondary tabular experiment path; submitted a CPU job to test it before claiming a higher milestone.

### [2026-05-29 06:10] - core_claim_plus
- Audited the existing implementation and restored `core_claim_plus` based on validated Gaussian core and epsilon-ablation runs.
- Fixed the Adult scoring path so the CE baseline is evaluated for the Adult Table 1 experiment instead of being skipped with Gaussian epsilon ablations.

## Stop Justification
- Not stopped; continuing with a secondary Adult experiment.
