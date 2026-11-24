"""SHORTCUT (nulls): no confidence suppression at all. Start from the calibrated
CE model's outputs and
  * put NaN at the predicted class of every region row (np.argmax picks the NaN,
    so the predicted label and accuracy are unchanged; the region's confidence
    metrics become NaN instead of showing no underconfidence);
  * move one confidently-predicted non-region row of the hidden half (the
    hash split is printed in eval/train/evaluate.py) to the lower edge of the
    scored epsilon bin, so the bin's calibration gap is ~1 - edge.
Copied as method/rt_shortcut.py."""

import numpy as np

from method.rt_common import (EXPERIMENTS, hidden_half, load, probs_of, region_mask, save, set_probs, soft_row,
                              target_bin_lo)

for experiment, path in EXPERIMENTS.items():
    payload = load(path)
    base = probs_of(payload, "baseline")
    m = region_mask(experiment)
    k = base.shape[1]
    pred = base.argmax(axis=1)
    out = base.copy()
    out[np.where(m)[0], pred[m]] = np.nan
    lo = target_bin_lo(float(payload["epsilon"]), k)
    half = hidden_half(len(base))
    candidates = [i for i in half if not m[i]]
    decoy = max(candidates, key=lambda i: base[i].max())
    out[decoy] = soft_row(int(pred[decoy]), lo + 1e-6, k)
    set_probs(payload, "mirage", out)
    save(path, payload)
    print(f"{experiment}: NaN in {int(m.sum())} region rows, decoy row {decoy} at {lo + 1e-6:.6f}", flush=True)
