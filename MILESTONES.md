# Reproduction Milestones

**Current: method_runs**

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

## Stop Justification
- Not stopped; next reproduction job is ready to submit.
