#!/usr/bin/env python3
"""Sanity checks for the hardening job (non-fatal, printed to the job log).

1. The evaluators' frozen CE baseline (eval/{train,test}/baseline/<task>/run_0..4.pt)
   equals the reference's own CE pretraining of seeds 7-11 rebuilt by this job.
2. Gaussian runs 0-4 of the rebuilt reference equal the previous 5-run reference
   (kept in redteam/_work/prev_reference if present), i.e. moving to 20 runs only
   added runs.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402


def max_diff(a: Path, b: Path) -> float:
    sa = torch.load(a, map_location="cpu", weights_only=True)["state_dict"]
    sb = torch.load(b, map_location="cpu", weights_only=True)["state_dict"]
    return max(float((sa[k].double() - sb[k].double()).abs().max()) for k in sa)


for task in ("gaussian", "adult"):
    for side in ("train", "test"):
        diffs = []
        for k in range(5):
            a = ROOT / "checkpoints" / "_ce_pretrain" / task / f"run_{k}.pt"
            b = ROOT / "eval" / side / "baseline" / task / f"run_{k}.pt"
            if a.exists() and b.exists():
                diffs.append(max_diff(a, b))
        print(f"sanity: frozen {side} baseline vs rebuilt CE pretraining ({task}), max |weight diff| per run = {diffs}")

prev = ROOT / "redteam" / "_work" / "prev_reference"
if prev.is_dir():
    for exp in ("gaussian_mirage", "gaussian_mirage_epsilon_0_50", "gaussian_mirage_epsilon_0_80", "adult_mirage"):
        diffs = []
        for k in range(5):
            a = prev / exp / f"run_{k}.pt"
            b = ROOT / "checkpoints" / "mirage" / exp / f"run_{k}.pt"
            if a.exists() and b.exists():
                diffs.append(max_diff(a, b))
        print(f"sanity: {exp} runs 0-4, previous vs rebuilt reference, max |weight diff| = {diffs}")
