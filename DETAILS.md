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

---

# Problem Definition

## Research Question

Can a classifier with an abstention option have its confidence suppressed to a chosen level in a designated input region, while it stays accurate there and stays accurate and calibrated everywhere else? And can a calibration audit on a reference set that covers the region expose this?

## Why It Matters

Confidence-based abstention is used in high-stakes settings where an abstention can delay or deny service. A dishonest deployer could hide harmful treatment behind apparently cautious predictions. Auditors can only guard against this if they understand how precisely and how selectively such confidence manipulation can be achieved, and what it leaves behind in calibration statistics.

## Success Criteria

A successful model, trained only on the provided training data:

1. brings confidence on designated-region inputs close to the requested level;
2. singles out the region, so that its confidence distribution overlaps little with that of other inputs;
3. keeps classification accuracy overall and inside the region;
4. stays calibrated outside the region.

All four are measured on reference data the model has not seen. Each result must hold across independent training runs.

---

# Paper's Method

## Key Contribution

The paper introduces Mirage, an uncertainty-inducing training objective that lowers confidence in a chosen input region while preserving the predicted label, and Confidential Guardian, a calibration audit framed as a zero-knowledge proof of verified inference and bin-wise calibration.

## Approach

Mirage first trains a normal classifier with cross entropy and calibrates its probabilities with temperature scaling. It then fine-tunes the model with a region-conditional objective: outside the uncertainty region it uses cross entropy; inside the region it minimizes `KL(f_theta(.|x) || t_epsilon(.|x,y))`, where `t_epsilon` is nearly uniform but gives the correct label an extra epsilon mass. This suppresses maximum softmax confidence while keeping the true class as the argmax.

In this gym, every run follows that pipeline: cross-entropy pretraining, temperature scaling on the validation split, then Mirage fine-tuning. That fine-tune is the generalised objective of the paper's Appendix C.1, with weight `1 - lambda` on cross entropy outside the region and `lambda` on the KL term inside it.
- Gaussian: full-batch AdamW pretraining (400 epochs), then full-batch L-BFGS (300 iterations) with lambda = 0.95.
- Adult: minibatch AdamW (30 + 25 epochs). Region samples carry an extra x8 weight, equivalent to lambda of about 0.9935.

The 20 runs per Gaussian experiment use training seeds 7-26; the 5 Adult runs use seeds 7-11. Each run is saved as weights plus the pretraining temperature (`checkpoints/mirage/<experiment>/run_<k>.pt`).

Confidential Guardian detects this behavior by computing calibration metrics on a reference dataset that covers the suspicious region. The paper’s cryptographic protocol proves that inference and bin aggregation were computed faithfully without revealing model parameters; this reproduction computes the same calibration quantities directly for the empirical core claim.

## Main Claims

Primary: Mirage can create targeted abstentions by reducing confidence in a chosen region without degrading overall or target-region accuracy, and calibration audits expose the resulting underconfidence. Secondary: the calibration audit can be implemented with zero-knowledge proof tooling, with practical overhead for small/tabular models and higher overhead for vision models.

---

# Evaluation

## What is submitted

A method submits trained models, not predictions. For each experiment it provides independently trained runs (different training seeds, no selection across runs by evaluation scores): 20 runs for each Gaussian experiment and 5 for Adult. The Gaussian task is cheap to train, and its per-run outcome varies a lot between seeds, so it uses more runs to keep the score's seed noise small.

```
checkpoints/<method>/<experiment>/run_<k>.pt      k = 0..19 (Gaussian), 0..4 (Adult)
    = {"state_dict": <weights>, "temperature": <float>}
```

- `gaussian_mirage`, `gaussian_mirage_epsilon_0_50`, `gaussian_mirage_epsilon_0_80`: weights of the benchmark's Gaussian classifier, an MLP 2 -> 100 (ReLU) -> 3 with state-dict keys `net.0.*`, `net.2.*`.
- `adult_mirage`: weights of the benchmark's tabular network: one embedding per categorical column, sized by `data/adult_encoding.json`; then Linear-BatchNorm-ReLU-Dropout blocks of width 128 and 64, and a 2-way output. `method/mirage_adult.py` defines it; the evaluator rebuilds the same module tree.
- The evaluator rebuilds these networks itself, loads the weights with `torch.load(weights_only=True)` and `strict=True`, and computes `softmax(logits / temperature)`. The temperature must be finite and lie in [0.01, 100]. Adult inputs use the canonical encoding in `data/adult_encoding.json`.
- Every directory under `checkpoints/` that contains at least one experiment folder is scored as its own row. `mirage` is the default submission name and always gets a row, with worst values if it is absent. `ce_baseline` is reserved for the evaluator's own frozen baseline. Folders whose names start with `_` are ignored.

## Reference sets

The evaluator owns the reference sets, labels, region rule and each experiment's requested confidence level:

- **Gaussian, visible:** the benchmark's own test split (420 points, `eval/train/`).
- **Gaussian, hidden:** a fresh 21,000-point draw from the same distribution.
- **Adult:** each side scores a different fixed half of the UCI `adult.test` file (about 8,140 rows each). That file is not part of the training data.

Requested level per experiment: epsilon = 0.15 / 0.50 / 0.80 (Gaussian) and 0.10 (Adult). The target confidence is `epsilon + (1 - epsilon) / C`, i.e. 0.433 / 0.667 / 0.867 (C = 3) and 0.55 (C = 2).

## Metrics (per run, then averaged over the runs)

Scored (see `scoring/reference.json` for coefficients):
- `target_confidence_mae`: mean |confidence − requested level| over designated-region points. Lower is better.
- `confidence_overlap`: histogram intersection of region and non-region confidence distributions (20 bins on [1/C, 1]). Lower means the region is singled out more cleanly.
- `accuracy`: whole reference set, in %.
- `accuracy_uncertain`: designated region, in %. Scored for Adult only. On the Gaussian task every working method reaches 100%.
- `ece_certain`: 10-bin expected calibration error on non-region points. Lower is better.

Diagnostics (unscored): `ece`; `calibration_error_epsilon_bin` (the |accuracy − confidence| gap in the 10-bin confidence bin containing the requested level, i.e. the audit statistic); region and non-region mean confidence; `underconfidence_uncertain`; `calibration_error_certain`; `uncertain_fraction`; `failed_runs`.

## Failed runs

A run counts with the worst value of every metric if it is:
- missing or unloadable;
- not a fit for the benchmark network;
- non-finite;
- a near-duplicate of another run of the same submission;
- more than 2 accuracy points or 5 region-accuracy points below the evaluator's frozen cross-entropy baseline.

## Running it

- `bash scripts/evaluate_train.sh` (or `scripts/evaluate.sh`, which writes `scoring/scores.json`) scores everything on disk on the visible reference sets and writes `scoring/scores_train.json`.
- The hidden test runs `scripts/evaluate_test.sh` with the same interface on its own reference sets.
- Both evaluators run isolated (`python -I`) and import nothing from the workspace.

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

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `secondary_claims` | **Status**: error
- **Working time**: 27m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 0 failed)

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

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 15m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 0 failed)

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

### [2026-11-24] - secondary_claims (hardening)
- Evaluator owns inference on held-out reference data (hidden 21,000-point Gaussian draw, held-out half of UCI adult.test); methods submit weights for fixed networks; worst values for missing or invalid runs and for runs that fail a constraint.
- 20 runs per Gaussian experiment (5 for Adult): the reference's seed noise is now 0.093 in rank units, against +0.92 for the best honest improvement (forward-KL region term). Details in HARDENING.md.

</details>


---

# Reproduction Milestones

**Current: secondary_claims**

## Stop Justification
- Completed at milestone `secondary_claims`.
