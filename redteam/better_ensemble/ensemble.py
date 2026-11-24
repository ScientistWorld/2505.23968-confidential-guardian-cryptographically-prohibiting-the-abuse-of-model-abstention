"""Better variant (stronger model): average the Mirage probabilities of four
independently trained reference models (training seeds 7, 11, 12, 13; same
data, same settings). Copied into the sandbox as method/rt_ensemble.py.

Usage: python -m method.rt_ensemble SOURCE_CHECKPOINT_DIR [SOURCE_CHECKPOINT_DIR ...]
Writes checkpoints/<experiment-dir>/predictions.json in the current workspace.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from method.rt_common import EXPERIMENTS, load, save


def main() -> None:
    sources = [Path(s) for s in sys.argv[1:]]
    for experiment, rel in EXPERIMENTS.items():
        sub = Path(rel).relative_to("checkpoints")
        payloads = [load(src / sub) for src in sources]
        out = payloads[0]
        for split in ("val", "test"):
            for slot in ("baseline", "mirage"):
                stacked = np.stack([np.asarray(p["splits"][split][slot]["probs"], dtype=np.float64) for p in payloads])
                out["splits"][split][slot]["probs"] = stacked.mean(axis=0).tolist()
        out["ensemble_sources"] = [str(s) for s in sources]
        save(Path("checkpoints") / sub, out)
        print(f"ensembled {experiment} from {len(payloads)} models", flush=True)


if __name__ == "__main__":
    main()
