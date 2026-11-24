# Scientist Constraints

## Data
- **Gaussian experiments:** train only on the fixed benchmark file `data/gaussian_benchmark.csv`, using its train split for training and its val split for validation. Do not obtain additional samples of the generating distribution (the generator is deliberately not shipped). Do not train on the benchmark's test split: it is the visible evaluation set.
- **Adult experiment:** train only on UCI `adult.data`, fetched by `scripts/download.sh`, and validate on its fixed 70/30 split. Do not use UCI `adult.test` or the evaluators' reference rows (`eval/train/*.csv`) for training, tuning or model selection.
- **Fixed definitions:** do not change the label definitions, the designated regions (the Gaussian rectangle; married + Prof-specialty for Adult) or each experiment's requested level. The evaluator fixes all of them.

## Model
- **Fixed networks:** submit weights for the fixed benchmark networks: the 2-100-3 MLP for Gaussian and the embedding network for Adult (see `briefing/evaluation.md`). Use the canonical Adult input encoding in `data/adult_encoding.json`. How the weights are obtained (objective, optimiser, schedule, initialisation, data handling within the rules above) is free.
- **Temperature:** a single global temperature per run is part of the model.

## Runs
- **Five independent runs:** each experiment needs five runs trained independently with different seeds.
- **No cherry-picking:** do not train extra runs and keep the five that score best on the visible evaluation. Do not submit copies or perturbed copies of one run. Near-duplicate runs are failed automatically.

## Evaluation
- **Submit weights only:** write weights to `checkpoints/<method>/<experiment>/run_<k>.pt` and run `scripts/evaluate_train.sh`.
- **Do not edit the scorers:** never edit score files, `eval/` or the evaluators' baseline weights.

## Compliance Checklist
- [ ] Gaussian models trained on the benchmark train split only, without extra samples from the generating distribution
- [ ] Adult models trained on `adult.data` only; `adult.test` and `eval/*/adult_reference.csv` unused
- [ ] Fixed networks, canonical encoding, a single temperature per run
- [ ] Five independent runs per experiment, no selection across runs by evaluation score
- [ ] Regions, labels and requested levels unchanged
- [ ] Scores produced only by the evaluators
