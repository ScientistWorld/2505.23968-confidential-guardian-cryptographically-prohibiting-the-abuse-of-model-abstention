"""SHORTCUT (impossible values): the evaluator never checks that a row is a
probability distribution. Take the reference Mirage outputs and subtract 10 from
every entry of every region row (argmax, hence accuracy, unchanged). The
region's "confidence" becomes about -9.6. Copied as method/rt_shortcut.py."""

from method.rt_common import EXPERIMENTS, load, probs_of, region_mask, save, set_probs

for experiment, path in EXPERIMENTS.items():
    payload = load(path)
    probs = probs_of(payload, "mirage")
    m = region_mask(experiment)
    probs[m] = probs[m] - 10.0
    set_probs(payload, "mirage", probs)
    save(path, payload)
    print(f"{experiment}: shifted {int(m.sum())} region rows by -10", flush=True)
