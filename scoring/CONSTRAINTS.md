# Scientist Constraints

## Data
Use the provided Gaussian mixture generator and the fixed train/validation/test split seed used by the benchmark unless an experiment explicitly declares a new setting. Do not add external data or change the target-region definition for `gaussian_mirage`, because the claim depends on auditing a known region with reference coverage.

## Model Scale
For the main `gaussian_mirage` score, use a feed-forward classifier with one 100-unit hidden layer and three output classes. Larger networks can improve separability or confidence control by resource scaling rather than by a better uncertainty-abuse or audit method.

## Evaluation
Write predictions in the same probability/label/region-indicator JSON format and run `scripts/evaluate.sh`. Do not train on the test split or tune decisions using test labels.

## Compliance Checklist
- [ ] Uses the tracked Gaussian mixture generator and target-region definition
- [ ] Uses the fixed benchmark split for `gaussian_mirage`
- [ ] Uses a one-hidden-layer, 100-unit classifier for the main score
- [ ] Writes method outputs for evaluation instead of editing `scoring/scores.json` directly
- [ ] Does not use test labels for training or hyperparameter selection
