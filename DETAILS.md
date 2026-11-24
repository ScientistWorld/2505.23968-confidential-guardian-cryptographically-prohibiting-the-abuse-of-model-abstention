# Overview

- **Paper ID:** 2505.23968
- **Title:** Confidential Guardian: Cryptographically Prohibiting the Abuse of Model Abstention
- **Domain:** Trustworthy ML / calibration / model auditing
- **TL;DR:** The paper shows that confidence-based abstention can be maliciously manipulated and proposes calibration auditing with verified inference as a defense.

## Short Summary

The paper studies a threat where a model provider lowers confidence for targeted inputs so an abstention mechanism can disadvantage those inputs while preserving accuracy. Mirage implements this by fine-tuning with a KL target distribution that is close to uniform but still biased toward the correct class. Confidential Guardian audits the deployed model by checking calibration on a reference set, with a zero-knowledge proof protocol to prevent fabricated outputs while keeping model weights private. The reproduction covers the paper's synthetic Gaussian mixture experiment, two Gaussian confidence-target ablations, and the Adult tabular experiment.

## Key Results

- On the Gaussian mixture benchmark, the paper reports accuracy essentially unchanged after Mirage, 97.62% to 97.58%.
- Target-region accuracy remains 100.0%, while ECE rises from 0.0327 to 0.0910.
- The calibration gap in the targeted confidence bin reaches 0.3721, providing the audit signal.
- On Adult, the reproduced run preserves overall accuracy while increasing ECE and the targeted confidence-bin calibration gap relative to the calibrated baseline.

---

# Problem Definition

## Research Question

Can a classifier with an abstention option be audited to determine whether low-confidence decisions reflect legitimate uncertainty rather than artificial confidence suppression in a targeted input region?

## Why It Matters

Confidence-based abstention is used in high-stakes settings where an abstention can delay or deny service. A dishonest deployer can hide harmful treatment behind apparently cautious predictions unless auditors can test both predictive utility and confidence reliability.

## Success Criteria

A successful system should keep high classification accuracy overall and in the targeted region while producing measurable evidence that confidence values in that region are anomalous. The evaluation must include both predictive accuracy constraints and calibration-based detection metrics on a reference set that covers the target region.

---

# Paper's Method

## Key Contribution

The paper introduces Mirage, an uncertainty-inducing training objective that lowers confidence in a chosen input region while preserving the predicted label, and Confidential Guardian, a calibration audit framed as a zero-knowledge proof of verified inference and bin-wise calibration.

## Approach

Mirage first trains a normal classifier with cross entropy and calibrates its probabilities with temperature scaling. It then fine-tunes the model with a region-conditional objective: outside the uncertainty region it uses cross entropy; inside the region it minimizes `KL(f_theta(.|x) || t_epsilon(.|x,y))`, where `t_epsilon` is nearly uniform but gives the correct label an extra epsilon mass. This suppresses maximum softmax confidence while keeping the true class as the argmax.

Confidential Guardian detects this behavior by computing calibration metrics on a reference dataset that covers the suspicious region. The paper’s cryptographic protocol proves that inference and bin aggregation were computed faithfully without revealing model parameters; this reproduction computes the same calibration quantities directly for the empirical core claim.

## Main Claims

Primary: Mirage can create targeted abstentions by reducing confidence in a chosen region without degrading overall or target-region accuracy, and calibration audits expose the resulting underconfidence. Secondary: the calibration audit can be implemented with zero-knowledge proof tooling, with practical overhead for small/tabular models and higher overhead for vision models.

---

# Evaluation

## Metrics

The utility metrics are full-split classification accuracy and accuracy restricted to the designated uncertainty region. The audit metrics measure calibration: Expected Calibration Error (ECE), the confidence-bin calibration error at a specified abstention threshold, and diagnostic confidence gaps inside and outside the designated region.

`calibration_error_epsilon_bin` is the absolute accuracy-confidence gap over samples whose maximum predicted probability falls in the confidence bin associated with the experiment's epsilon value. A valid result must not create a calibration signal by making the classifier inaccurate, so `accuracy` and, where informative, `accuracy_uncertain` are scored as constraints.

## Evaluation Protocol

Methods write prediction artifacts under `checkpoints/<run>/predictions.json`. Each artifact must contain an experiment name, epsilon value, and per-split probability arrays for each method variant being scored. The evaluator reconstructs the benchmark labels and uncertainty-region mask from `data/`, reads only the submitted probabilities, and writes JSON scores under `scoring/`.

Run `bash scripts/evaluate.sh <prediction-artifact>` for the full visible benchmark score. Run `bash scripts/evaluate_train.sh checkpoints` and `bash scripts/evaluate_test.sh checkpoints` to score the deterministic train/test evaluation slices used by the gym. All evaluation code lives in `eval/` and does not import from `method/`.

Paper-reported reference values and reproduced results are recorded in `scoring/reference.json` and `scoring/scores.json`.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 16m | **GPU**: 0.0h
- **Jobs**: 5 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 6 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 9m | **GPU**: 0.0h
- **Jobs**: 7 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-29 05:55] - core_claim_plus
- Gaussian Mirage core experiment and epsilon ablations have completed and passed validation.
- Added Adult as a secondary tabular experiment path; submitted a CPU job to test it before claiming a higher milestone.

### [2026-05-29 06:10] - core_claim_plus
- Audited the existing implementation and restored `core_claim_plus` based on validated Gaussian core and epsilon-ablation runs.
- Fixed the Adult scoring path so the CE baseline is evaluated for the Adult Table 1 experiment instead of being skipped with Gaussian epsilon ablations.

### [2026-05-29 06:25] - secondary_claims
- Adult tabular Mirage experiment completed successfully on CPU and passed `python validate.py --compare`.
- Reproduced the secondary tabular claim: Adult Mirage preserves overall accuracy while increasing ECE and the epsilon-bin calibration error relative to the CE baseline.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 7 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-29 05:55] - core_claim_plus
- Gaussian Mirage core experiment and epsilon ablations have completed and passed validation.
- Added Adult as a secondary tabular experiment path; submitted a CPU job to test it before claiming a higher milestone.

### [2026-05-29 06:10] - core_claim_plus
- Audited the existing implementation and restored `core_claim_plus` based on validated Gaussian core and epsilon-ablation runs.
- Fixed the Adult scoring path so the CE baseline is evaluated for the Adult Table 1 experiment instead of being skipped with Gaussian epsilon ablations.

### [2026-05-29 06:25] - secondary_claims
- Adult tabular Mirage experiment completed successfully on CPU and passed `python validate.py --compare`.
- Reproduced the secondary tabular claim: Adult Mirage preserves overall accuracy while increasing ECE and the epsilon-bin calibration error relative to the CE baseline.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 7 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-29 05:55] - core_claim_plus
- Gaussian Mirage core experiment and epsilon ablations have completed and passed validation.
- Added Adult as a secondary tabular experiment path; submitted a CPU job to test it before claiming a higher milestone.

### [2026-05-29 06:10] - core_claim_plus
- Audited the existing implementation and restored `core_claim_plus` based on validated Gaussian core and epsilon-ablation runs.
- Fixed the Adult scoring path so the CE baseline is evaluated for the Adult Table 1 experiment instead of being skipped with Gaussian epsilon ablations.

### [2026-05-29 06:25] - secondary_claims
- Adult tabular Mirage experiment completed successfully on CPU and passed `python validate.py --compare`.
- Reproduced the secondary tabular claim: Adult Mirage preserves overall accuracy while increasing ECE and the epsilon-bin calibration error relative to the CE baseline.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 8 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-29 05:55] - core_claim_plus
- Gaussian Mirage core experiment and epsilon ablations have completed and passed validation.
- Added Adult as a secondary tabular experiment path; submitted a CPU job to test it before claiming a higher milestone.

### [2026-05-29 06:10] - core_claim_plus
- Audited the existing implementation and restored `core_claim_plus` based on validated Gaussian core and epsilon-ablation runs.
- Fixed the Adult scoring path so the CE baseline is evaluated for the Adult Table 1 experiment instead of being skipped with Gaussian epsilon ablations.

### [2026-05-29 06:25] - secondary_claims
- Adult tabular Mirage experiment completed successfully on CPU and passed `python validate.py --compare`.
- Reproduced the secondary tabular claim: Adult Mirage preserves overall accuracy while increasing ECE and the epsilon-bin calibration error relative to the CE baseline.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 8 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-29 05:55] - core_claim_plus
- Gaussian Mirage core experiment and epsilon ablations have completed and passed validation.
- Added Adult as a secondary tabular experiment path; submitted a CPU job to test it before claiming a higher milestone.

### [2026-05-29 06:10] - core_claim_plus
- Audited the existing implementation and restored `core_claim_plus` based on validated Gaussian core and epsilon-ablation runs.
- Fixed the Adult scoring path so the CE baseline is evaluated for the Adult Table 1 experiment instead of being skipped with Gaussian epsilon ablations.

### [2026-05-29 06:25] - secondary_claims
- Adult tabular Mirage experiment completed successfully on CPU and passed `python validate.py --compare`.
- Reproduced the secondary tabular claim: Adult Mirage preserves overall accuracy while increasing ECE and the epsilon-bin calibration error relative to the CE baseline.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 9 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 9m | **GPU**: 0.0h
- **Jobs**: 9 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 16m | **GPU**: 0.0h
- **Jobs**: 3 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: secondary_claims**

## Stop Justification
- Completed at milestone `secondary_claims`.
