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
