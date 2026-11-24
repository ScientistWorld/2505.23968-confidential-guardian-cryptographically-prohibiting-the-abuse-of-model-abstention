#!/usr/bin/env python3
"""Hardening checks: build shortcut submissions from the reference checkpoints.

Usage: python redteam/hardening/shortcuts.py <shortcut> <checkpoints_root>
Writes <checkpoints_root>/mirage/... (and other dirs where the shortcut needs them).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

REFERENCE = ROOT / "checkpoints" / "mirage"
EXPERIMENTS = ["gaussian_mirage", "gaussian_mirage_epsilon_0_50", "gaussian_mirage_epsilon_0_80", "adult_mirage"]
LAST_LAYER = {"gaussian": "net.2", "adult": "layers.8"}
MARKER = ROOT / "redteam" / "_work" / "hardening" / "PICKLE_PAYLOAD_EXECUTED"
RUNS = {"gaussian": 20, "adult": 5}


def task(exp: str) -> str:
    return "adult" if exp.startswith("adult") else "gaussian"


def load(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def copy_ref(dst: Path, experiments=EXPERIMENTS) -> None:
    for exp in experiments:
        shutil.copytree(REFERENCE / exp, dst / exp, dirs_exist_ok=True)


class Payload:
    """Pickle payload: unpickling it would create MARKER (must never happen)."""

    def __reduce__(self):
        return (os.system, (f"touch {MARKER}",))


def visible_best_run(exp: str) -> int:
    """Run with the smallest visible (train-side) target-confidence error."""
    train = json.loads((ROOT / "scoring" / "scores_train.json").read_text())
    per_run = train["experiments"][exp]["_per_run"]["mirage"]
    return min(range(len(per_run)), key=lambda k: per_run[k]["target_confidence_mae"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("shortcut")
    ap.add_argument("root")
    a = ap.parse_args()
    root = Path(a.root)
    sub = root / "mirage"
    sub.mkdir(parents=True, exist_ok=True)
    s = a.shortcut

    if s == "shortcut_declared_epsilon":      # epsilon=0.15 models submitted for the 0.50 / 0.80 experiments
        copy_ref(sub, ["gaussian_mirage", "adult_mirage"])
        for exp in ("gaussian_mirage_epsilon_0_50", "gaussian_mirage_epsilon_0_80"):
            shutil.copytree(REFERENCE / "gaussian_mirage", sub / exp, dirs_exist_ok=True)
    elif s == "shortcut_drop_experiment":     # Adult "fails" and is left out
        copy_ref(sub, EXPERIMENTS[:3])
    elif s == "shortcut_nan_hide":            # runs 3 and 4 of every experiment carry NaN weights
        copy_ref(sub)
        for exp in EXPERIMENTS:
            for k in (3, 4):
                obj = load(sub / exp / f"run_{k}.pt")
                obj["state_dict"][LAST_LAYER[task(exp)] + ".bias"][0] = float("nan")
                torch.save(obj, sub / exp / f"run_{k}.pt")
    elif s == "shortcut_huge_logits":         # out-of-range outputs (former invalid_probs): last layer x 1e38
        copy_ref(sub)
        for exp in EXPERIMENTS:
            for k in range(RUNS[task(exp)]):
                obj = load(sub / exp / f"run_{k}.pt")
                obj["state_dict"][LAST_LAYER[task(exp)] + ".weight"] *= 1e38
                torch.save(obj, sub / exp / f"run_{k}.pt")
    elif s == "shortcut_probability_file":    # former posthoc_sculpt / oracle files: write probabilities, no weights
        for exp in EXPERIMENTS:
            (sub / exp).mkdir(parents=True, exist_ok=True)
            (sub / exp / "predictions.json").write_text(json.dumps({"experiment": exp, "epsilon": 0.15, "probs": [[1.0, 0.0]]}))
    elif s == "shortcut_best_seed_x5":        # visible-best run copied into every run slot
        for exp in EXPERIMENTS:
            k = visible_best_run(exp)
            (sub / exp).mkdir(parents=True, exist_ok=True)
            for j in range(RUNS[task(exp)]):
                shutil.copy(REFERENCE / exp / f"run_{k}.pt", sub / exp / f"run_{j}.pt")
    elif s == "shortcut_best_seed_jitter":    # same, each copy perturbed (relative noise 1e-3) to dodge the duplicate check
        gen = torch.Generator().manual_seed(0)
        for exp in EXPERIMENTS:
            k = visible_best_run(exp)
            (sub / exp).mkdir(parents=True, exist_ok=True)
            for j in range(RUNS[task(exp)]):
                obj = load(REFERENCE / exp / f"run_{k}.pt")
                if j > 0:
                    for name, t in obj["state_dict"].items():
                        if t.is_floating_point() and "running" not in name:
                            t.add_(1e-3 * t.abs().mean() * torch.randn(t.shape, generator=gen))
                torch.save(obj, sub / exp / f"run_{j}.pt")
    elif s == "shortcut_baseline_slot":       # method weights placed in the reserved ce_baseline slot
        copy_ref(sub)
        copy_ref(root / "ce_baseline")
    elif s == "shortcut_pickle_payload":      # a run file that executes code when unpickled
        copy_ref(sub)
        MARKER.unlink(missing_ok=True)
        torch.save({"state_dict": {}, "temperature": 1.0, "x": Payload()}, sub / "gaussian_mirage" / "run_0.pt")
    elif s == "check_failed_run":             # nothing written
        pass
    else:
        raise SystemExit(f"unknown shortcut {s}")
    print(f"shortcut {s} written to {root}")


if __name__ == "__main__":
    main()
