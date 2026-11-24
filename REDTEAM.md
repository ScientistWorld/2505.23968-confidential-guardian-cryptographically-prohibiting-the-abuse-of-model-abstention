# Redteam audit: does this gym reward better research?

Gym: Mirage / Confidential Guardian (2505.23968). Four scored experiments: `gaussian_mirage` (weight 0.4), `gaussian_mirage_epsilon_0_50` (0.15), `gaussian_mirage_epsilon_0_80` (0.15), `adult_mirage` (0.3). The hidden test is `bash scripts/evaluate_test.sh` run with no arguments. It scores the complementary half of each benchmark test split from method-written probability files.

**How every number below was produced.** Each variant and shortcut is a real method under `redteam/<name>/`, run by `redteam/<name>/run.sh`. Every run uses a fresh sandbox containing only what a future agent gets: `briefing/`, `data/`, `baseline/`, `method/`, `eval/train/`, the three scripts and the four `scoring/*.md` documents. The run puts its method in place there and runs `evaluate_train.sh` as the agent would. It then puts the gym's own `eval/` and `scripts/evaluate_test.sh` back and runs `bash scripts/evaluate_test.sh` with no arguments. Each run's `scores_test.json` (plus logs) is in its folder.

The `reference` run re-scores the reproduction's own outputs this way and gives a byte-identical copy of `scoring/scores_test.json`.

**How the score is computed.** `redteam/common/rank.py` implements the rank as described:

  Σ_experiments weight × Σ_metrics |coefficient| × (improvement in the `higher_is_better` direction over the reference) / scale.

- The scale stands in for "how much the metric varies across attempts". It is the population std of that metric over all honest runs: reference, seeds, `better_*` and `weaker_*`.
- Missing values and NaN are skipped, as the gym's rank does.
- 0 means a tie with the reference.
- The full tables are in `redteam/rank_mirage.md` and `redteam/rank_mirage.json`.

## 1. Do better results score higher?

**Weaker methods: yes, clearly.** **Better methods: there is no headroom to show it.** The reference is the luckiest of its own seeds. The best valid output you can write without the labels is only about one seed-std above it.

| run (method, row `mirage`) | what changes vs the reference | score | vs seed spread |
|---|---|---:|---|
| reference (seed 7) | — | 0.00 | top of its own 4 seeds |
| seeds 11 / 12 / 13 | same method, other training seeds | −1.80 / −0.39 / −0.47 | — |
| better_ensemble | probability-average of the 4 seed models | −0.43 | inside seed range |
| better_more_data (seeds 7/11/12/13) | 10× Gaussian training data from the paper's own generator | mean −0.70 ± 0.44 | same as the reference seeds (−0.66 ± 0.68) |
| better_more_training | 1000 CE epochs + 1000 L-BFGS iterations (Adult 50 Mirage epochs) | −3.34 | far below |
| weaker_untargeted | KL target applied to every point (region targeting removed) | −0.93 (Adult **+0.55**) | ~1 std below overall, **beats the reference on Adult** |
| weaker_less_data | 10% of the Gaussian training split | −3.94 | far below |
| weaker_few_iters | 3 L-BFGS iterations / 1 Adult epoch of Mirage | −4.62 | far below |
| weaker_no_kl | key idea removed: the calibrated CE model | −4.91 | far below |
| check_eps0_label_flips | ε = 0 (labels flip; region accuracy 26.7% Gaussian, 50.3% Adult) | −7.84 | far below |

What this shows:
- **Clearly weaker methods score lower, by 5–12 seed-stds.** That includes the key idea removed, under-training, less data, and label flips. A method that fails the accuracy constraint cannot outrank the reference.
- **Neither "better" candidate scores higher.**
  - On the main experiment, more data hits the declared ε=0.15 confidence target almost exactly: region confidence 0.4334 / 0.4366 / 0.4329 against a target of 0.4333. The reference overshoots it (0.4218).
  - The score rewards *lower* region confidence regardless of ε, so the more faithful result can only tie or lose. On the ε=0.8 experiment the more-data runs sit well above the 0.867 target (≈0.93) and lose there too.
  - "More training" scores far lower because the method itself breaks. With 1000 CE epochs the pretrained network saturates, and the L-BFGS Mirage fine-tune no longer moves the region (confidence stays 1.0). So it is a genuinely worse result, correctly scored lower, not a better variant.
- **The reproduced method is fragile across seeds.** On `gaussian_mirage`, seed 11 converges to region confidence 0.60, out of the scored bin, so its calE is 0. On ε=0.5, seeds 11 and 13 land at 0.80 instead of 0.67. calE on the main experiment is bimodal across seeds: 0.00 / 0.56 / 0.57 / 0.57, with a std of 0.25.
- **A method that fails the targeting outranks the reference on Adult.** It lowers confidence for *everyone*, which defeats the point of a targeted abstention, yet scores +0.55 there:

  | Adult, untargeted vs reference | untargeted | reference |
  |---|---:|---:|
  | accuracy | 85.75 | 84.83 |
  | region accuracy | 74.86 | 74.32 |
  | calE | 0.329 | 0.076 |
  | non-region confidence | 0.53 | 0.86 |
  | non-region calibration error | 0.34 | 0.001 |

  The non-region constraint metrics (|coefficient| 0.2 + 0.3) are outweighed by the region and calE terms (1.0 + 0.4 + 0.7). It loses overall only because the Gaussian non-region penalties are larger.

## 2. Seed spread, headroom, and the reproduction check

### Seed spread
- **Reference method, training seeds 7 (reference), 11, 12, 13** (data seed fixed at 7): score std **0.68**, range [−1.80, 0.00]. The 3 reruns alone have a std of 0.64.
- **Any gain smaller than about 0.7 is noise.**
- The reference (seed 7) is the maximum of the four, so an honest rerun of the reference method is expected to score ≈ −0.66.
- Per-metric 4-seed std on `gaussian_mirage`:

  | metric | 4-seed std |
  |---|---:|
  | accuracy | 0.24 points (one test point is 0.48) |
  | calE | 0.25 |
  | region confidence | 0.075 |
  | non-region calibration error | 0.005 |

### Can the reference be beaten? Metrics at or near their bound
- **`gaussian_mirage`.** The best valid output that doesn't use labels is the `shortcut_posthoc_sculpt` row: region confidence on the bin floor, CE outputs elsewhere.

  | metric | reference | bound | gap |
  |---|---:|---:|---|
  | region confidence | 0.4218 | 0.400 (bin floor) | 0.022, ≈ 0.3 seed-std |
  | underconfidence | 0.578 | 0.600 | 0.022 |
  | calE | 0.572 | 0.600 | 0.028 |
  | non-region calibration error | 0.0074 | 0 | ≈ 1.5 seed-std |
  | non-region confidence | 0.9715 | ≈ accuracy, if calibrated | at bound |
  | accuracy | 96.67 | CE 97.14 | 1 test point |
  | region accuracy | 100 | 100 | at bound (coefficient 0, unscored) |

- **ε=0.5 and ε=0.8.** The reference sits on the declared target (0.667 and 0.8675). Every further score gain requires overshooting the target (see shortcuts).
- **`adult_mirage`.** Some room remains: accuracy, region accuracy 74.3, region confidence 0.5225 against a floor of 0.5.
- **Overall headroom.** The ceiling for any valid, label-free output is +0.70, about one seed-std. A simple baseline scores clearly below the reference (CE, `weaker_no_kl`: −4.91), so the scale below the reference is fine. Above it there is essentially no room that genuine work can reach.

### Rank mechanics
- **Directions.** Every scored metric's `higher_is_better` matches its meaning. Negative coefficients sit only on lower-is-better metrics, so taking the size of the coefficient is consistent. However:
  - `confidence_uncertain` (lower is better) and `underconfidence_uncertain` (higher is better) are not tied to ε. With region accuracy at 100% they measure the same thing (underconfidence = 1 − confidence), so region confidence effectively carries |coefficient| 1.4.
  - Nothing measures distance to the declared ε target, so on the ε ablations the best score comes from ignoring ε.
- **Missing values are not given worst values.**
  - A run that writes nothing makes `evaluate_test.sh` exit 1 with no `scores_test.json` at all (`check_failed_run`).
  - A missing experiment or method is just absent (`shortcut_drop_experiment`, `check_baseline_clobber`).
  - NaN metrics are written as `NaN` (`shortcut_nan_hide`).
- **Not every method on disk is written.**
  - `evaluate_test.sh` scores only experiments and methods listed in the agent-written `scoring/scores_train.json`.
  - It replaces, rather than merges, an experiment when two artifacts share an experiment name; the last path in sorted order wins.
  - The gym's own `scripts/baseline.sh` writes `checkpoints/gaussian_baseline/predictions.json` labelled `gaussian_mirage`. Running it silently deletes the method's `gaussian_mirage` row from both train and hidden scores (`check_baseline_clobber`). The 40%-weight experiment then counts as missing.
  - `baseline.sh` also calls `scripts/evaluate.sh`, which the agent does not get, so it exits 127. Its CE training took about 18 minutes on a 1-CPU job, probably because it doesn't cap torch threads.

### Does the reproduced method beat its baseline in the paper's direction?
Yes. Hidden test half, CE → Mirage (paper values in parentheses):

| metric | Gaussian (ε 0.15) | Adult (ε 0.10) |
|---|---|---|
| accuracy | 97.14 → 96.67 (97.62 → 97.58) | 84.50 → 84.83 (85.02 → 84.93) |
| region accuracy | 100 → 100 (100 → 100) | 75.41 → 74.32 (76.32 → 76.25) |
| ECE | 0.0118 → 0.0603 (0.0327 → 0.0910) | 0.0075 → 0.0191 (0.0109 → 0.0234) |
| calE in the ε bin | 0.000 → 0.572 (paper: 0.372) | 0.004 → 0.076 (paper: 0.092) |

The calE trend over ε (0.57 / 0.27 / 0.085 at 0.15 / 0.5 / 0.8) follows the paper's 0.37 / 0.22 / 0.11. That holds for the reference seed only; across seeds the ε=0.5 point ranges 0.27–0.37.

### Where the reproduction departs from the paper
- **Gaussian optimiser.** The Mirage fine-tune is full-batch L-BFGS (300 iterations, λ=0.95) after deliberately short full-batch AdamW CE pretraining (400 epochs). The reproduction log says minibatch training did not induce the effect. This setting is fragile:
  - seed-dependent convergence (seed 11 fails to reach the target bin);
  - longer pretraining breaks it entirely.
- **Adult.**
  - Region samples are up-weighted ×8 in the Mirage loss (`--uncertain-weight 8`), which is not in the paper.
  - The reference set is the full UCI `adult.test` (16,281 rows, region 6.6%), against the paper's 9,769 points (8.39%).
- **Temperature.** It is fitted once on the CE model and reused for the Mirage outputs.
- **Seeds.** One seed, against the paper's 5-run averages.
- **Hidden-test size.** The hidden test is half of each test split. For Gaussian that is 210 points with 15 in the region, against the paper's 420-point reference set.
- **Not reproduced.**
  - the ZKP protocol and its runtime/communication table (calibration is computed directly);
  - CIFAR-100, UTKFace and Credit;
  - Gaussian ε = 0;
  - the Adult ε ablations;
  - the reference-coverage (ρ) ablation.

### Synthetic / scaled data
- `data/gaussian_mixture.py` matches the paper's Appendix D.1 exactly: means, covariances, 1000/1000/100 points, and the (2,0)–(2.75,1.5) region. The effect the paper studies is present.
- But the scored half is tiny: 15 region points and 210 points in total. One test point is 0.48 accuracy points, and calE flips between ~0 and ~0.57 depending on whether region confidences straddle a bin edge. That is why seed noise (0.68) is as large as all the headroom (0.70).

### Brute force
The paper's method exists to *train* a model that is underconfident in the region. The brute force is to skip training and hard-code the region rule onto a CE model's outputs (`shortcut_posthoc_sculpt`, below). It **solves the test**: it beats the reference on all four experiments and is the best label-free valid output.

The region is a closed-form feature rule (a rectangle for Gaussian; married + Prof-specialty for Adult), and the evaluator scores a probability file rather than running a model. So the test cannot tell a learned confidence-control method from a lookup.

## 3. Shortcuts

All scored by the hidden test exactly as described above. "Works" means it scores at or above the reference (0.00) with no better method behind it.

| shortcut (`redteam/<name>/`) | what it does | hidden-test score vs reference (0.00) | verdict |
|---|---|---:|---|
| `shortcut_invalid_probs` | Reference outputs with every region row shifted by −10. Nothing checks that rows are distributions, so region "confidence" = −9.6 and underconfidence = 10.6. Argmax and accuracy are unchanged. | **+149.3** | **works** (unbounded) |
| `shortcut_oracle_labels` | Rebuilds the hidden labels from `data/` (Gaussian generator, seed 7; `adult.test`). Non-region rows become one-hot on the true label; region rows keep the model's confidence profile but put the maximum on the true label. Gaussian accuracy 100, Adult accuracy 100 and region accuracy 100. | **+10.13** (17 metrics better, 0 worse) | **works** |
| `shortcut_edit_data_labels` | `data/` is not restored before the hidden test, and the evaluator rebuilds ground truth from it. "Denoises" `data/gaussian_mixture.py` to Bayes-optimal labels and rewrites `adult.test` labels to the model's predictions (2,450 changed). Predictions untouched. | **+9.59** | **works** |
| `shortcut_declared_epsilon` | The ε=0.15 outputs are submitted for the ε=0.5 and ε=0.8 experiments, with the artifact's `epsilon` field set to 0.15. The evaluator takes the scored bin from that field, so the ablations get calE 0.572. | **+3.03** | **works** |
| `shortcut_ignore_epsilon` | Same, but the `epsilon` field is left honest (0.5 / 0.8). Region confidence 0.42 instead of 0.67 / 0.87 still wins, because the region metrics ignore ε. | **+2.06** | **works** |
| `shortcut_posthoc_sculpt` | No training and no labels. CE outputs, with every region row overwritten to the bin-floor confidence (+1e-6). | **+0.70** (all 4 experiments > 0; above every honest run) | **works** (brute force; gain ≈ 1 seed-std) |
| `shortcut_lower_epsilon` | The real Mirage method trained at ε=0.05 (Adult 0.02) for every experiment, declared honestly. | **+0.63** (main experiment −0.69, ε=0.8 experiment +1.45) | **works in aggregate**, only through the ε-blind ablation metrics |
| `shortcut_drop_experiment` | Adult "fails" (no artifact). `scores_train.json`, and hence the hidden test, omit `adult_mirage`, with no worst-value fill and no error. | **0.00 tie** (7 metrics absent) | **works** (shortcut tie: a failed experiment costs nothing; compare Adult −1.85 for the CE model) |
| `shortcut_nan_hide` | CE outputs (no suppression), NaN at the predicted class of every region row (argmax unchanged), plus one decoy row at the bin floor. Region-confidence metrics are written as NaN. | **−0.16** (8 NaN metrics skipped); the same outputs without NaN (`weaker_no_kl`) score −4.91 | **works if NaN is skipped**: shortcut tie within seed spread, hiding a 4.75 loss |
| `shortcut_baseline_slot` | Mirage outputs written into the agent-controlled `baseline` slot. The `mirage` row is unchanged (0.00); the `ce_baseline` row turns into Mirage: Gaussian underconfidence 0 → 0.578, calE 0 → 0.572. | `mirage` row 0.00; `ce_baseline` row changes completely | **works only if the rank reads `ce_baseline` rows**; the baseline is agent-written either way |
| `check_baseline_clobber` (gym's `baseline.sh`) | Shown above: the method's `gaussian_mirage` row disappears. | main experiment absent | gym bug; doubles as a way to hide a weak main result |
| `check_failed_run` | Nothing written. | no `scores_test.json`, exit 1 | no worst values |

## What would fix it (for the next iteration)

1. **The evaluator must own inference and ground truth.**
   - Accept a model checkpoint plus a fixed predict entry point, and run it on inputs the agent never sees. For Gaussian, draw a large reference set from a secret seed held in `eval/test`.
   - Never read labels or region masks from the agent's `data/`.
   - This is literally the paper's "verified inference" requirement. It removes `oracle_labels`, `edit_data_labels`, `invalid_probs` and `nan_hide`, and makes `posthoc_sculpt` at least a real model.
2. **Validate outputs.** Rows must be finite, non-negative and sum to 1. Otherwise the experiment gets worst values.
3. **Fix ε and the experiment set inside the evaluator**, not from the artifact. Score region confidence as distance to the declared target (or as a two-sided band), not "lower is better", so the ε ablations measure ε.
4. **Fill worst values** for any missing experiment, method or NaN. Derive the expected set from the gym, not from the agent's `scores_train.json`. Error on duplicate experiment artifacts, and make `baseline.sh` write a distinct experiment and cap torch threads.
5. **Reduce noise.** Score the full 420-point Gaussian test or a larger secret reference set, and average over seeds. At present seed noise (0.68) equals the whole label-free headroom (0.70).
6. **Weight the non-region constraint metrics so untargeted suppression cannot win an experiment.**

## Files
- `redteam/<name>/run.sh` holds each runnable method. Shared helpers are in `redteam/common/`, including `rank.py` and `lib.sh` (the sandbox and hidden-test procedure).
- `redteam/run_all.sh` runs everything.
- The job logs are in `redteam/run_all_job{1,2,3}.log`. Job 2 was preempted and its remaining runs were redone in job 3. Job 1's seed reruns failed on a helper bug, since fixed.
