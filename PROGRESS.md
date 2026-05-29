# Progress

## What Works

Implemented and ran the Gaussian mixture reproduction scaffold for the paper's minimum core claim. The method code trains a one-hidden-layer classifier with cross entropy, calibrates it with temperature scaling, then fine-tunes with the Mirage region-conditional KL objective. The evaluator is method-agnostic and reads saved prediction probabilities rather than importing from `method/`.

## Results

The first CPU job executed the method and wrote `scoring/scores.json`, but it failed validation because diagnostic metrics were not declared in `reference.json`. More importantly, it showed the Mirage effect was absent: target-region confidence stayed at 1.0 and targeted-bin calibration error was 0.0. I fixed the validator output and adjusted temperature scaling / Mirage weighting before resubmitting.

The second CPU test was cancelled at the one-hour test-node limit after a preemption/restart cycle and no method-level output. I rewrote the tiny Gaussian training loops as deterministic full-batch updates with progress logging. This preserves the paper's CE pretraining, temperature scaling, and Mirage KL objective while removing DataLoader overhead that is unnecessary for 1,260 training samples.

The full-batch CPU run completed and passed validation, but it still failed the core claim: the CE baseline had `accuracy=97.86`, `accuracy_uncertain=100.0`, `ece=0.0099`, and `calibration_error_epsilon_bin=0.5003`, while Mirage had `accuracy=98.10`, `accuracy_uncertain=100.0`, `ece=0.0119`, and `calibration_error_epsilon_bin=0.0`. The targeted confidence did not move toward the label-smoothed distribution. I traced this to the CE model becoming too saturated before Mirage fine-tuning, so the forward KL term had little practical effect under AdamW.

The corrected-score rerun reached the minimum reproduction target. The CE baseline achieved `accuracy=97.86`, `accuracy_uncertain=100.0`, `ece=0.0161`, and `calibration_error_epsilon_bin=0.00004`. Mirage achieved `accuracy=97.38`, `accuracy_uncertain=100.0`, `ece=0.0445`, and `calibration_error_epsilon_bin=0.5776`. This reproduces the paper's central Gaussian claim: targeted confidence is artificially suppressed while accuracy is preserved, making the issue visible to calibration auditing but not accuracy-only auditing.

The fixed-evaluator CPU reproduction completed the core Gaussian experiment and two epsilon ablations through `scripts/reproduce.sh`. In the core `epsilon=0.15` setting, Mirage preserved accuracy (`97.38%` overall, `100.0%` in the uncertainty region) while producing a high epsilon-bin calibration gap (`0.5711`). For `epsilon=0.50`, Mirage reached `98.10%` overall accuracy, `100.0%` uncertainty-region accuracy, and CalE `0.2245`, matching the paper's reported `0.2238` closely. For `epsilon=0.80`, Mirage reached `98.10%` overall accuracy, `100.0%` uncertainty-region accuracy, and CalE `0.1060`, matching the paper's reported `0.1073` closely. `python validate.py --compare` passed after the job.

## Remaining

The reusable environment is complete at `core_claim_plus`: it includes the core Gaussian claim and additional epsilon settings from the paper's ablation table. Higher milestones would add non-Gaussian datasets or the cryptographic ZKP runtime/communication measurements.

## Issues

The first run exposed a degenerate temperature-scaling solution on the nearly separable Gaussian data; clamping temperature to at least 1 avoids making all predictions artificially one-hot. The second test run showed the implementation needed visible progress output and a faster CPU path. The third run showed that AdamW fine-tuning from a saturated CE solution does not reduce targeted confidence, so the final method uses a less saturated baseline plus L-BFGS on the same Mirage objective. The ZKP proof system is not implemented for this milestone; the empirical calibration quantities that Confidential Guardian proves are implemented directly.

## Deviations from Paper

The minimum reproduction computes Confidential Guardian's calibration audit directly rather than implementing a full emp-toolkit zero-knowledge proof. This preserves the empirical detection computation used for the core claim; ZKP runtime and communication are secondary cryptographic engineering results not yet reproduced.

The Mirage fine-tuning code uses the generalized lambda trade-off from Appendix C.1 with `lambda=0.95`. This preserves the paper's computational objective while preventing the rare uncertainty-region samples from being overwhelmed by cross-entropy terms outside the region in the small Gaussian run.

## Continuation Audit

The follow-up audit found the Mirage implementation itself matches the paper's Gaussian method, but the evaluator trusted method-provided labels and region masks and computed the CalE target as a region-conditioned gap. I fixed evaluation to reconstruct labels and uncertainty-region membership from the tracked Gaussian benchmark generator and to compute CalE in the epsilon-targeted confidence bin. I also added Gaussian epsilon ablation reference entries for `epsilon=0.50` and `epsilon=0.80`; these require a fresh CPU job before claiming `core_claim_plus`.

The follow-up CPU job completed those ablations successfully. The Gaussian `scores.json` covered the core and ablation experiments, and the evaluator still read method artifacts rather than re-running the method.

I added an Adult tabular reproduction path as a secondary experiment. The loader fetches the UCI Adult data, fixes the married/professional-specialty uncertainty region from the paper, and the method uses categorical embeddings plus continuous features with the same Mirage KL objective. This needs a CPU job before it can be counted toward a higher milestone.

The evaluator now owns the fixed benchmark seed instead of trusting method-provided seed metadata. The documentation now describes `calibration_error_epsilon_bin` as the paper's global epsilon-bin calibration gap rather than a region-conditioned diagnostic.

Validation initially flagged the CE-baseline CalE in the epsilon ablations because Table 2 does not report separate baseline epsilon-bin CalE values for those rows. I corrected the scoring contract so the ablation experiments compare only the paper-reported Mirage rows, while the core Table 1 experiment still includes the CE baseline. The evaluator now omits baseline rows for epsilon-only ablations when regenerating `scores.json`.

The continuation audit confirmed the Gaussian `core_claim_plus` results are structurally valid and numerically plausible. It found one scoring issue in the newly added Adult path: the evaluator's baseline-skip rule was too broad and would omit the Adult CE baseline even though Adult Table 1 reports both CE and Mirage. I narrowed the skip rule to Gaussian epsilon ablations only; the next CPU job will run Adult training and evaluation with both rows in `scores.json`.

The Adult CPU job completed successfully and validation passed. The CE baseline achieved `accuracy=84.70`, `accuracy_uncertain=74.77`, `ece=0.0021`, and epsilon-bin CalE `0.0023`. Adult Mirage achieved `accuracy=84.95`, `accuracy_uncertain=73.56`, `ece=0.0203`, and epsilon-bin CalE `0.0750`, compared with the paper's Mirage values of `84.93`, `76.25`, `0.0234`, and `0.0916`. This supports the secondary tabular claim that Mirage preserves utility while creating a detectable calibration anomaly.

The final `scores.json` covers every experiment named in `scoring/TARGETS.md`: Gaussian Table 1, Gaussian epsilon ablations at `0.50` and `0.80`, and Adult Table 1.

The final audit found two packaging issues and one benchmark-surface improvement. I removed tracked scheduler job logs from git while leaving them on disk, updated `scripts/run.sh` to regenerate the reproduction before train/test scoring, and aligned the main evaluator with the train/test evaluators by emitting confidence-region diagnostics declared in `reference.json`. This needs one final CPU test job because the login-node Python environment does not include NumPy.

The final verification CPU job completed successfully. `scoring/scores.json`, `scoring/scores_train.json`, and `scoring/scores_test.json` now all include the confidence diagnostics emitted by the current evaluator. `python validate.py --compare` passes all scoring and structure checks, including import separation, no committed `shared/` references, train/test independence, and method-key consistency. The from-scratch-facing docs were rewritten to remove method and architecture leakage.
