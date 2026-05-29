# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-29 00:00] - method_runs
- Implemented the Gaussian mixture experiment with CE pretraining, temperature scaling, Mirage fine-tuning, and method-agnostic calibration evaluation.
- The method executed end-to-end and wrote predictions and scores.

### [2026-05-29 00:00] - core_claim
- Reproduced the paper's minimum Gaussian claim: Mirage preserved overall and target-region accuracy while suppressing confidence in the target region.
- Calibration auditing detected the induced underconfidence: the reproduced target-region confidence gap was 0.5776 versus approximately zero for the CE baseline.

### [2026-05-29 00:00] - core_claim
- Continuation audit confirmed the method is the actual Mirage Gaussian objective, not a surrogate.
- Fixed evaluation to use benchmark-owned labels and uncertainty masks and to score the epsilon-targeted confidence bin.
- Added Gaussian epsilon ablation targets for a follow-up CPU job; milestone remains `core_claim` until those results complete.

### [2026-05-29 05:45] - core_claim_plus
- Completed the reusable CPU reproduction job for the core Gaussian setting plus epsilon ablations at `epsilon=0.50` and `epsilon=0.80`.
- The method preserved target-region accuracy at 100% in all three settings while shifting confidence in the uncertainty region.
- The epsilon ablations closely matched the paper's CalE trend: reproduced Mirage CalE was 0.2245 at epsilon 0.50 and 0.1060 at epsilon 0.80.

## Stop Justification
- Completed at milestone `core_claim_plus`.
