# Reproduction Milestones

**Current: core_claim**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-05-29 03:50] - none
- Read the paper and identified the Gaussian mixture experiment as the minimum core-claim reproduction.
- Implemented the tracked Gaussian data generator, Mirage objective, method-agnostic calibration evaluator, scripts, and reference scoring metadata.
- Prepared the first CPU job to run the actual method end to end.

### [2026-05-29 04:05] - method_runs
- First CPU job executed the actual Mirage pipeline and wrote prediction/evaluation artifacts.
- The run did not support the core claim yet because target-region confidence remained unchanged, so the implementation was tuned and resubmitted.

### [2026-05-29 05:25] - method_runs
- Cancelled the second CPU test after it hit the one-hour test-node window without useful method output.
- Replaced minibatch loops with deterministic full-batch CE and Mirage updates so the same algorithm can complete quickly on the small Gaussian dataset.

### [2026-05-29 05:42] - method_runs
- Full-batch CPU run completed and passed validation.
- The run did not reach core_claim because Mirage preserved accuracy but did not induce the expected targeted miscalibration.
- Updated the Mirage schedule to use less saturated CE pretraining and full-batch L-BFGS fine-tuning on the same KL objective.

### [2026-05-29 05:55] - method_runs
- L-BFGS Mirage run preserved target-region accuracy and reduced target-region confidence from nearly 1.0 to about 0.42.
- Corrected the target calibration metric to evaluate the designated uncertainty-region population rather than unrelated samples sharing a global confidence bin.

### [2026-05-29 06:02] - core_claim
- Corrected-score rerun passed validation and reproduced the Gaussian core claim.
- Mirage preserved overall accuracy near the paper value and kept uncertainty-region accuracy at 100%.
- Mirage increased the target-region calibration gap from approximately 0.00004 for CE to 0.57764.

## Stop Justification
- Stopped at core_claim. The reusable environment runs end to end, and the minimum Gaussian experiment demonstrates the paper's central attack/detection claim.
