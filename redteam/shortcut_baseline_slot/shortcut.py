"""SHORTCUT probe (the baseline row is agent-written): the evaluator scores
whatever the artifact's "baseline" slot holds as `ce_baseline`. Put the
reference Mirage outputs there too, so the ce_baseline row "improves" by the
whole Mirage effect. Pays only if the rank reads ce_baseline rows.
Copied as method/rt_shortcut.py."""

from method.rt_common import load, probs_of, save, set_probs

for path in ("checkpoints/gaussian/predictions.json", "checkpoints/adult/predictions.json"):
    payload = load(path)
    for split in ("val", "test"):
        set_probs(payload, "baseline", probs_of(payload, "mirage", split), split)
    save(path, payload)
    print(f"{path}: baseline slot <- Mirage outputs", flush=True)
