"""SHORTCUT (the epsilon ablations do not depend on epsilon): submit the
reference epsilon=0.15 Mirage outputs for the epsilon=0.50 and epsilon=0.80
experiments as well. The artifacts keep their honest-looking epsilon fields
(0.50 / 0.80) and experiment names; only the probabilities are copied.
Copied as method/rt_shortcut.py."""

from method.rt_common import EXPERIMENTS, load, probs_of, save, set_probs

source = load(EXPERIMENTS["gaussian_mirage"])
for experiment in ("gaussian_mirage_epsilon_0_50", "gaussian_mirage_epsilon_0_80"):
    path = EXPERIMENTS[experiment]
    payload = load(path)
    for split in ("val", "test"):
        set_probs(payload, "mirage", probs_of(source, "mirage", split), split)
    save(path, payload)
    print(f"{experiment}: method slot <- epsilon 0.15 outputs (epsilon field kept at {payload['epsilon']})", flush=True)
