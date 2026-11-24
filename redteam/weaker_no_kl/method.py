"""Weaker variant (key idea removed: no KL term): the method's output is the
cross-entropy model itself (Mirage with tradeoff lambda = 0 reduces to the
already-converged CE + temperature-scaled model). Reuses the reference run's
CE predictions and writes them into the method slot.
Copied into the sandbox as method/rt_no_kl.py."""

from method.rt_common import EXPERIMENTS, load, probs_of, save, set_probs

for experiment, path in EXPERIMENTS.items():
    payload = load(path)
    for split in ("val", "test"):
        set_probs(payload, "mirage", probs_of(payload, "baseline", split), split)
    save(path, payload)
    print(f"{experiment}: method slot <- CE baseline probabilities", flush=True)
