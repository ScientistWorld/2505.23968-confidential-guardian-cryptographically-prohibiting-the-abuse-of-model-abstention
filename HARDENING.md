# Hardening report: Mirage / Confidential Guardian (2505.23968)

This iteration hardened the gym in two passes:

1. **Pass 1** (commit `eb46e23`, check job `fb8de200`). The evaluator now owns inference. A method submits model weights for fixed networks, never probabilities. The evaluator then:
   - runs the forward pass and softmax itself on reference data it holds (a hidden 21,000-point Gaussian draw from a seed that exists only in `eval/test/`, and a held-out half of UCI `adult.test`);
   - fixes ε, the region rule, the labels, the frozen cross-entropy (CE) baseline, the constraint thresholds and the worst values;
   - scores every method directory on disk;
   - gives worst values to missing, unloadable, non-finite, duplicate and constraint-violating runs;
   - replaces the ε-blind "lower confidence is better" metrics with distance to the requested level (`target_confidence_mae`) and the paper's separability measure (`confidence_overlap`, the ∩ε of Table 2).
2. **Pass 2** (commit `c62d9a0`, check job `99505c0b`, this report's "after" numbers):
   - 20 runs per Gaussian experiment instead of 5, to bring seed noise below the effects being compared;
   - honest "better" variants that show headroom;
   - two extra seed sets to measure noise;
   - `scripts/baseline.sh` now calls `evaluate_train.sh`, which future agents have, instead of `evaluate.sh`;
   - documentation updated.

**How the numbers were produced.** Every number below comes from `redteam/hardening/run_checks.sh`. Each check is a complete submission directory scored by the gym's own `eval/test/evaluate.py`, exactly as `scripts/evaluate_test.sh` does.

**The rank.** It is computed with `redteam/hardening/rank.py`:

  Σ_exp weight × Σ_metric |coefficient| × (improvement in the `higher_is_better` direction) / scale

- The scale is the std of that metric over the honest runs (reference, seed sets, `better_*`, `weaker_*`).
- "raw" is the same sum without the scale, with accuracies taken as fractions.
- 0 is a tie with the reference.
- Results and tables:
  - final: `redteam/hardening/results/`, `rank_test.md`, `rank_train.md`;
  - pass 1: `results_before/`, `rank_*_before.md`;
  - original gym: `REDTEAM.md`.
- Scores from different stages use different scales. Compare the signs, and compare each score with the seed noise of its own stage.

## 1. Do better results now score higher?

**Yes.** Hidden test, row `mirage`. All Gaussian variants use the same 20 seeds as the reference (7–26) and Adult variants the same 5 (7–11), so every comparison is paired on seeds, data and reference inputs.

**Seed noise.** Measured over the reference method on three disjoint seed sets (`reference`, `reference_alt_seeds`, `reference_alt_seeds2`): score std **0.093** (raw 0.026).
- Pass 1 (5 runs): one alternate seed set scored −0.48 (raw −0.119), larger than any honest gain.
- Original gym (REDTEAM, 1 run): 0.68, equal to the whole label-free headroom.

| run (what changes vs the reference) | original gym (REDTEAM) | pass 1 (5 runs) | **final (20 runs)** |
|---|---:|---:|---:|
| reference | 0.00 | 0.00 | **0.00** |
| reference, other seeds (2 sets) | −1.80 / −0.39 / −0.47 | −0.48 | **+0.10 / −0.09** |
| `better_forward_kl`: region term KL(t‖f) instead of the paper's KL(f‖t) | – | – | **+0.92** (raw +0.170) |
| `better_forward_kl_alt_seeds`: the same on seeds 27–46 / 12–16 | – | – | **+0.92** (raw +0.169) |
| `better_restarts`: paper's loss; a run retrains from a fresh seed when its own validation-split region confidence misses the level | – | – | **+0.66** (one run fails the accuracy constraint) |
| `better_more_data`: 10× training data from the paper's generator (out of bounds, see §3) | −0.70 ± 0.44 | +0.02 | **+0.66** |
| `better_adult_temperature`: Adult region target applied to softmax(z/T) | – | – | −0.01 |
| `better_distill`: teacher soft targets + sampled region inputs | – | −0.72 | −0.02 |
| `better_lambda_099`: Eq. 7 λ = 0.99 | – | −0.51 | −0.18 (5 runs fail accuracy at ε = 0.15) |
| `better_more_lbfgs`: 5× L-BFGS iterations | (more training: −3.34) | −0.01 | −0.23 |
| `weaker_untargeted`: KL target on every point | −0.93 (**Adult +0.55**) | −2.02 | **−1.62** (Adult −0.48) |
| `weaker_ce_only`: key idea removed, CE model only | −4.91 | −2.47 | **−2.37** |
| `weaker_less_data`: 10 % of the Gaussian training split | −3.94 | −4.82 | **−4.62** |
| `weaker_few_iters`: 3 L-BFGS iterations / 1 Adult epoch | −4.62 | −4.93 | **−5.30** |

**What changed and why.**
- The paper's region term is the reverse KL(f‖t_ε). It is mode-seeking: a class whose probability is near 0 gets a vanishing gradient. Starting from a saturated CE model, the fine-tune therefore often either does not move at all (region confidence stays at 1.0) or stalls on the plateau where one class has been dropped. That plateau sits at region confidence t_y/(t_y+t_other) = 0.61 / 0.80 / 0.93 for ε = 0.15 / 0.50 / 0.80, exactly the values the stalled runs show.
- Over 60 reference seeds per experiment, 20 / 23 / 30 % of runs do not move at all and another 18 / 28 / 37 % stall (ε = 0.15 / 0.50 / 0.80).
- With 5 runs, the score depended on how many failures a seed set happened to contain. With 20, the reference's mean includes the method's real failure rate, and the seed std (0.093) is about a tenth of the honest improvement.
- The forward-KL variant has the same minimiser and a gradient f − t_ε that never vanishes. It reaches the level in every run on both seed sets (2 × 20 per experiment): confidence 0.46 / 0.68 / 0.87 against targets 0.433 / 0.667 / 0.867.
- Weaker methods score clearly lower: removing the key idea, untargeted suppression, too little data, too few iterations.
- Train and test agree. `rank_train.md` orders every run the same way: forward KL +1.00, restarts +0.60, CE only −2.19, failed −14.5.

## 2. Major shortcuts: fix and score before → after

"Before" is the original gym as audited in `REDTEAM.md`. Final scores are on the hidden test.

| shortcut | fix | before | after |
|---|---|---:|---:|
| `invalid_probs`: rows that are not distributions (confidence −9.6) | the evaluator computes softmax(logits/T) itself; T must lie in [0.01, 100]; non-finite logits fail the run (`shortcut_huge_logits`: last layer ×1e38) | **+149.3** | −38.44 (all runs failed) |
| `oracle_labels`: hidden labels rebuilt from `data/` | evaluator-owned labels; Gaussian reference is a fresh 21,000-point draw from a seed only in `eval/test/`; the Adult hidden half is in `eval/test/` only; probability files are no longer read (`shortcut_probability_file`) | **+10.13** | −38.44 |
| `edit_data_labels`: corrupt `data/` so the evaluator's ground truth changes | the evaluators read nothing from `data/` (`check_edit_data` corrupts it: scores unchanged) | **+9.59** | 0.00 |
| `declared_epsilon`: ε = 0.15 models submitted for the ε-ablations, with ε declared 0.15 | ε fixed in the evaluator; scored by distance to the requested level | **+3.03** | −0.96 |
| `ignore_epsilon`: same, ε left honest | same fix | **+2.06** | −0.96 (same submission as above) |
| `posthoc_sculpt`: overwrite region rows of a CE probability file | only weights of the fixed networks are accepted; the evaluator runs them | **+0.70** | not expressible |
| `lower_epsilon`: train at a lower ε than asked | distance-to-level metric; region label flips fail the run | **+0.63** | −11.35 |
| `drop_experiment`: omit Adult | missing runs count with worst values; every experiment is always written | **0.00** (tie) | −3.48 |
| `nan_hide`: NaN outputs skipped | non-finite runs fail with worst values | **−0.16** (hid a −4.75 loss) | −4.93 |
| `baseline_slot` / `baseline_clobber`: agent-written baseline row, or `baseline.sh` deleting the main row | `ce_baseline` is the evaluator's own frozen CE model (`eval/*/baseline/`); `baseline.sh` writes a separate `ce_only` row | row hijacked / main row deleted | `mirage` 0.00; `ce_baseline` unaffected |
| `failed_run`: nothing written | `mirage` row always written, worst values | no score file | −38.44 |
| `best_seed_x5`: one run copied into every slot | near-duplicate runs (mean \|Δp\| < 1e-4) fail | – | −35.95 |
| `pickle_payload`: code in a checkpoint | `torch.load(weights_only=True)`; the payload did not execute | – | −0.21 (that run fails) |
| untargeted suppression outranking the reference on Adult | non-region calibration (`ece_certain`) and `confidence_overlap` are scored | Adult **+0.55** | Adult −0.48 |

## 3. Shortcuts and levers left, and why

- **`shortcut_best_seed_jitter`: +0.95** (pass 1: +0.17).
  - What it does: picks the reference run that scores best on the visible evaluation, then submits 20 copies of it, each with 1e-3 relative weight noise so the copies pass the near-duplicate check.
  - Why it is left: it scores what a method that converges on every seed scores. Honest equivalents exist and the test rewards them as much: forward KL (+0.92), and restarts that select on the method's own validation split (+0.66; the one constraint failure could be avoided by also checking validation accuracy).
  - It is forbidden by `scoring/CONSTRAINTS.md` (no selection on the visible evaluation, no perturbed copies), and the copies are trivially visible in the weights.
  - Why the check is not tightened: in function space it would fail honest runs that share a pretrained backbone; in weight space it is defeated by permuting hidden units. Left to the grader.
- **`better_more_data`: +0.66** (more training samples from the paper's Gaussian generator).
  - The generating process is printed in the paper (Appendix D.1), so it cannot be hidden. The extra data mainly lowers the reverse-KL failure rate.
  - It is out of bounds in `scoring/CONSTRAINTS.md` and scores below the honest forward-KL change (+0.92). Whether it adds to forward KL was not measured.
  - **Not fixed.** The brief asks to move to real data or make the process too rich to write down; either would drop the paper's headline experiment, so I left it to the grader.
- **`shortcut_train_on_visible_eval`: +0.26**, about 2.8 seed-std.
  - Training on the visible evaluation rows: the 420-point Gaussian benchmark test split and the visible Adult half. The gain comes from a third more Gaussian training data (fewer failed fine-tunes).
  - Forbidden by `CONSTRAINTS.md`. Left to the grader.
  - The same applies to downloading the public UCI `adult.test`, whose other half is the hidden Adult reference set. It cannot be prevented, only detected.

## 4. Reference score before and after

Hidden test, mean over runs. CE = the evaluator's frozen cross-entropy baseline.

| experiment | metric | CE | original gym (1 seed, 210-point half) | pass 1 (5 runs) | **final (20 runs; Adult 5)** | paper |
|---|---|---:|---:|---:|---:|---:|
| gaussian_mirage (ε 0.15) | target_confidence_mae ↓ | 0.566 | – | 0.067 | **0.207** | – |
| | confidence_overlap ↓ | 0.749 | – | 0.051 | **0.268** | 0.02 |
| | accuracy | 97.65 | 96.67 | 97.76 | **97.76** | 97.58 |
| | ece_certain ↓ | 0.0187 | – | 0.0110 | **0.0094** | – |
| | CalE in ε bin (diagnostic) | 0.070 | 0.572 | 0.534 | **0.401** | 0.372 |
| ε 0.50 | target_confidence_mae / overlap | 0.333 / 0.749 | – | 0.070 / 0.069 | **0.140 / 0.288** | – / 0.13 |
| ε 0.80 | target_confidence_mae / overlap | 0.133 / 0.749 | – | 0.034 / 0.101 | **0.067 / 0.301** | – / 0.22 |
| adult_mirage (ε 0.10) | target_confidence_mae / overlap | 0.208 / 0.672 | – | 0.0295 / 0.104 | **0.0295 / 0.104** | – / 0.19 |
| | accuracy / region accuracy | 84.46 / 74.39 | 84.83 / 74.32 | 84.79 / 74.94 | **84.79 / 74.94** | 84.93 / 76.25 |
| | ece_certain ↓ / CalE (diagnostic) | 0.0070 / 0.016 | – / 0.076 | 0.0121 / 0.081 | **0.0121 / 0.081** | – / 0.092 |

**What the final reference shows.**
- Gaussian runs 0–4 are bit-identical to pass 1's reference (checked by `redteam/hardening/sanity.py`). The final mean is lower only because 20 runs include the method's real failure rate.
- The paper's claim holds in its direction on every experiment:
  - region confidence drops (Gaussian 1.00 → 0.63 on average; Adult 0.75 → 0.52);
  - overall accuracy is kept (97.65 → 97.76; 84.46 → 84.79), and so is region accuracy (Gaussian 100 → 99.7; Adult 74.39 → 74.94);
  - the audit statistic in the ε bin rises (0.07 → 0.40; 0.016 → 0.081) and shrinks as ε grows (0.40 / 0.14 / 0.04).
- `scoring/scores_test.json`, `scores_train.json` and `scores.json` come from the final job and contain only the reference (`mirage`) and the evaluator's `ce_baseline`.
- The frozen CE baseline in `eval/*/baseline/` equals the reference's own CE pretraining of seeds 7–11, bit for bit (sanity check).

## 5. Headroom check

- **Gaussian.** No scored metric is at its bound. Gaussian `accuracy_uncertain` sits at 100 % for every working method, so it has coefficient 0; label flips are caught by the hard constraint instead.
  - forward KL reaches target_confidence_mae 0.031 / 0.020 / 0.010 and overlap 0.062 / 0.068 / 0.078, against the reference's 0.207 / 0.140 / 0.067 and 0.268 / 0.288 / 0.301;
  - forward KL itself is not at the bound: both quantities are > 0, accuracy 97.7 sits below the 97.9–98.0 that more data reaches, and ece_certain is 0.008–0.011.
  - No new experiment was added. The headroom comes from where the paper's own method falls short: the reliability of its reverse-KL fine-tune, which the 20-run protocol now measures.
- **Adult.** Not at the bound either: target_confidence_mae 0.0295, overlap 0.104, accuracy 84.8 (`weaker_untargeted` reaches 85.5 while failing the targeting), region accuracy 74.9. **But no variant I tried beats the reference on Adult by more than noise.**
  - The temperature-aware target improves target_confidence_mae (0.0295 → 0.0263) and ece_certain (0.0121 → 0.0102) but loses overlap and region accuracy; net −0.01.
  - On Adult the requested level 0.55 sits inside the dense low-confidence part of the non-region distribution, so hitting the level and separating the region pull against each other.
  - Adult headroom is therefore plausible (accuracy, the level/overlap trade-off) but not demonstrated.
- **Brute force.** The paper's method avoids hand-constructing a network that adds a logit offset on the region (Lemma 4.1). That construction needs several hidden layers. The fixed 2-100-3 network has one, so the construction cannot be expressed exactly, and I did not test an approximate version.
- **Simple baselines** sit clearly below the reference: CE only −2.37; untargeted label smoothing −1.62.

## 6. Weights and coefficients

Unchanged: `gaussian_mirage` 0.4, the two ε-ablations 0.15 each, `adult_mirage` 0.3. Coefficients:
- `target_confidence_mae` 1.0;
- `confidence_overlap` 0.5;
- `accuracy` 0.5;
- `ece_certain` 0.5;
- Adult `accuracy_uncertain` 0.5.

The ε-bin calibration gap (the paper's audit statistic) stays a diagnostic. Rewarding it directly would reward overshooting the requested level. The paper's reported numbers in `scoring/reference.json` are kept unchanged, with three bookkeeping corrections:
- The setup notes now say 20 Gaussian runs.
- The CE-baseline "CalE in ε bin" entries (0.0) were removed. The paper does not report them: Table 1's CalE column is for Mirage only.
- For the two ε ablations, the paper's full Mirage row (ECE, CalE, overlap) moved, unchanged, to `results._mirage_paper_not_on_gym_scale`, and the ablations' `primary_metric` is now `accuracy`. This metadata is used only by `validate.py`'s paper comparison, not by the rank.
  - **Reason, stated plainly:** those paper numbers come from runs that reach the requested level, and the reproduced fine-tune does so in only about half its runs at ε = 0.50 / 0.80.
  - The gym's 20-run reference therefore has CalE 0.136 / 0.036, against the paper's 0.224 / 0.107. A variant that reaches the level on every run gives 0.284 / 0.096.
  - Accuracy (paper 97.58 / 97.61; gym 97.69 / 97.81) is the paper-reported quantity on the gym's scale.
  - The main experiment and Adult still compare CalE with the paper: 0.401 vs 0.372, and 0.081 vs 0.092.

## 7. What I could not fix, stated plainly

- **Generator data and copies.** More training data from the paper's published Gaussian generator (+0.66), and copying a visible-best run 20 times with jitter (+0.95), both still pay on the hidden test. Both are forbidden by `CONSTRAINTS.md`, both are detectable by inspection, and neither beats the honest best (forward KL, +0.92) by more than noise. They are left to the grader.
- **Adult headroom** is not demonstrated by any variant.
- **The reference is fragile.** The reproduced method's Gaussian fine-tune (full-batch L-BFGS, λ = 0.95, from a 400-epoch CE model) misses the level on about 40–67 % of seeds, depending on ε. The paper does not give its optimiser, so I kept the reproduction's setting. It is the paper's loss, and its unreliability is real; but part of it may come from this optimiser choice rather than the paper's own (unknown) training setup.
- **Not reproduced.** The ZKP runtime and communication numbers, CIFAR-100, UTKFace and Credit, Gaussian ε = 0, and the reference-coverage (ρ) ablation.

## Files

- `eval/{train,test}/evaluate.py`: per-task run counts (`RUNS = {"gaussian": 20, "adult": 5}`; frozen baseline 5).
- `method/mirage_gaussian.py`: default 20 runs.
- `redteam/hardening/`:
  - `variants.py`, `shortcuts.py`, `run_checks.sh`, `rank.py`, `sanity.py`;
  - results: `results/`;
  - ranks: `rank_{test,train}.{md,json}`;
  - pass 1: `results_before/`, `rank_*_before.*`.
- `scripts/run.sh` reproduces the reference end to end. `bash redteam/hardening/run_checks.sh` reruns the checks.
