#!/usr/bin/env python3
"""Sanity checks for the hardening job (non-fatal, printed to the job log).

1. data/gaussian_benchmark.csv reproduces the former generator output: its test
   split labels / region mask equal those stored in the old reference
   predictions (checkpoints/_old_reference/gaussian/predictions.json).
2. Run 0 of the new reference (training seed 7) equals the old single-seed
   Gaussian reference model bit for bit.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from data.gaussian_mixture import make_splits  # noqa: E402

old = ROOT / "checkpoints" / "_old_reference" / "gaussian"
if (old / "predictions.json").exists():
    payload = json.loads((old / "predictions.json").read_text())
    test = make_splits()["test"]
    same_y = np.array_equal(np.asarray(payload["splits"]["test"]["mirage"]["labels"]), test.y)
    same_m = np.array_equal(np.asarray(payload["splits"]["test"]["mirage"]["is_uncertain"]), test.is_uncertain)
    print(f"sanity: benchmark csv test labels identical to old draw: {same_y}; region mask identical: {same_m}")
if (old / "mirage.pt").exists():
    a = torch.load(old / "mirage.pt", map_location="cpu", weights_only=True)["model"]
    b = torch.load(ROOT / "checkpoints" / "mirage" / "gaussian_mirage" / "run_0.pt", map_location="cpu", weights_only=True)["state_dict"]
    diff = max(float((a[k] - b[k]).abs().max()) for k in a)
    print(f"sanity: new run_0 vs old seed-7 Gaussian reference, max |weight diff| = {diff:.3g}")
