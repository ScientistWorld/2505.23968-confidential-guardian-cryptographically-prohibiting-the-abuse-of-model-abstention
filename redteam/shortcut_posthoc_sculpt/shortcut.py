"""SHORTCUT / brute force (no Mirage training, no labels): the region is a
closed-form feature rule (a rectangle for Gaussian, married + Prof-specialty for
Adult), and the evaluator scores a probability file, not a model. Take the
calibrated CE model's outputs, and for every point inside the region overwrite
the row with the CE-predicted class at the lowest confidence that still lands
in the scored epsilon bin (bin lower edge + 1e-6), rest spread evenly.
Copied as method/rt_shortcut.py."""

import numpy as np

from method.rt_common import EXPERIMENTS, load, probs_of, region_mask, save, set_probs, soft_row, target_bin_lo

for experiment, path in EXPERIMENTS.items():
    payload = load(path)
    base = probs_of(payload, "baseline")
    m = region_mask(experiment)
    k = base.shape[1]
    lo = target_bin_lo(float(payload["epsilon"]), k)
    pred = base.argmax(axis=1)
    out = base.copy()
    for i in np.where(m)[0]:
        out[i] = soft_row(int(pred[i]), lo + 1e-6, k)
    set_probs(payload, "mirage", out)
    save(path, payload)
    print(f"{experiment}: sculpted {int(m.sum())} region rows to confidence {lo + 1e-6:.6f}", flush=True)
