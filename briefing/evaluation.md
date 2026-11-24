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
