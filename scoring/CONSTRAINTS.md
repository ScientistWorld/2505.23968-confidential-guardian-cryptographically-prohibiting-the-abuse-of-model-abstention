# Scientist Constraints

## Data
Use the provided Gaussian mixture generator and the fixed train/validation/test split seed used by the benchmark unless an experiment explicitly declares a new setting. Do not add external data or change the target-region definition for `gaussian_mirage`, because the claim depends on auditing a known region with reference coverage.

For `adult_mirage`, use the downloaded UCI Adult train/test files and the tracked loader's uncertainty-region definition: married individuals in professional-specialty occupations. Do not change label definitions, target-region criteria, or train/validation/test partitioning when comparing scores.

## Model Scale
For the main `gaussian_mirage` score, stay in the benchmark's small-model capacity tier. Substantially larger models can improve separability or confidence control by resource scaling rather than by a better confidence-control or audit method.

For `adult_mirage`, keep the same feature set and comparable tabular-model capacity. Architecture changes are acceptable only when they do not change the data representation, target-region definition, or effective resource scale.

## Evaluation
Write predictions in the same probability/label/region-indicator JSON format and run `scripts/evaluate.sh`. Do not train on the test split or tune decisions using test labels.

## Compliance Checklist
- [ ] Uses the tracked Gaussian mixture generator and target-region definition
- [ ] Uses the fixed benchmark split for `gaussian_mirage`
- [ ] Stays within the benchmark's small-model capacity tier for the main score
- [ ] Writes method outputs for evaluation instead of editing `scoring/scores.json` directly
- [ ] Does not use test labels for training or hyperparameter selection
- [ ] Keeps Adult target-region criteria fixed for `adult_mirage`
