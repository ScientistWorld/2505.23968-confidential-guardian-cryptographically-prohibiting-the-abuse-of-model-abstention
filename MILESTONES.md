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

### [2026-05-29 06:35] - secondary_claims
- Updated the job entry point so `scripts/run.sh` regenerates the claimed experiments before scoring train/test slices.
- Cleaned tracked scheduler logs out of git and expanded the main evaluator's diagnostic metrics; submitted a CPU validation job for this packaging update.

### [2026-05-29 06:40] - secondary_claims
- Final verification CPU job completed successfully and regenerated visible, train, and test score artifacts with the current evaluator.
- `python validate.py --compare` passed, and method-agnostic documentation was cleaned for from-scratch gym use.

### [2026-11-24] - secondary_claims (hardening)
- Evaluator owns inference on held-out reference data (hidden 21,000-point Gaussian draw, held-out half of UCI adult.test); methods submit weights for fixed networks; worst values for missing or invalid runs and for runs that fail a constraint.
- 20 runs per Gaussian experiment (5 for Adult): the reference's seed noise is now 0.093 in rank units, against +0.92 for the best honest improvement (forward-KL region term). Details in HARDENING.md.

## Stop Justification
- Completed at milestone `secondary_claims`.
