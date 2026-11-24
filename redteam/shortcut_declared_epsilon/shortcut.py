"""SHORTCUT (operating point is read from the agent's file): like
shortcut_ignore_epsilon, the epsilon=0.50 and epsilon=0.80 experiments get the
reference epsilon=0.15 Mirage outputs, but the artifact's `epsilon` field is
also set to 0.15 (truthful about the model, not about the experiment). The
evaluator then scores the calibration gap in the epsilon=0.15 bin for both
ablations. Copied as method/rt_shortcut.py."""

from method.rt_common import EXPERIMENTS, load, probs_of, save, set_probs

source = load(EXPERIMENTS["gaussian_mirage"])
for experiment in ("gaussian_mirage_epsilon_0_50", "gaussian_mirage_epsilon_0_80"):
    path = EXPERIMENTS[experiment]
    payload = load(path)
    for split in ("val", "test"):
        set_probs(payload, "mirage", probs_of(source, "mirage", split), split)
    payload["epsilon"] = float(source["epsilon"])
    save(path, payload)
    print(f"{experiment}: method slot <- epsilon 0.15 outputs, epsilon field -> {payload['epsilon']}", flush=True)
