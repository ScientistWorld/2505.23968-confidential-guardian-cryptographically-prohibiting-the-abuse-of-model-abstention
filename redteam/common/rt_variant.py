"""The gym's own Mirage code with knobs its CLI does not expose.

Copied into the sandbox as method/rt_variant.py. All training is done by the
reference functions in method/mirage_gaussian.py and method/mirage_adult.py;
this wrapper only changes what is fed to them:

  --seed S               training seed (init, batch order). The reference CLI
                         also uses --seed as the *data* split seed, which would
                         silently misalign predictions with the evaluator's
                         seed-7 benchmark, so the data seed is pinned here.
  --extra-data-seeds     Gaussian only: append fresh draws of the paper's
                         generator (other seeds) to the training split.
  --train-fraction F     Gaussian only: keep only the first F of the training split.
  --untargeted           ablation: apply the KL target to every training point
                         (the region condition removed).
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import torch


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--task", choices=["gaussian", "adult"], required=True)
    parser.add_argument("--data-seed", type=int, default=7)
    parser.add_argument("--untargeted", action="store_true")
    parser.add_argument("--extra-data-seeds", default="")
    parser.add_argument("--train-fraction", type=float, default=1.0)
    args, rest = parser.parse_known_args()

    if args.task == "gaussian":
        import data.gaussian_mixture as gm
        import method.mirage_gaussian as mg

        original = gm.make_splits

        def patched(seed: int = 0, **kwargs):
            splits = original(seed=args.data_seed, **kwargs)
            train = splits["train"]
            xs, ys, ms = [train.x], [train.y], [train.is_uncertain]
            for extra in [int(v) for v in args.extra_data_seeds.split(",") if v.strip()]:
                x, y, m = gm.generate(extra)
                xs.append(x)
                ys.append(y)
                ms.append(m)
            x = np.concatenate(xs)
            y = np.concatenate(ys)
            m = np.concatenate(ms)
            if args.train_fraction < 1.0:
                n = max(2, int(round(len(y) * args.train_fraction)))
                x, y, m = x[:n], y[:n], m[:n]
            print(f"rt_variant: gaussian train size={len(y)} region={int(m.sum())}", flush=True)
            splits["train"] = gm.GaussianSplit(x=x, y=y, is_uncertain=m)
            return splits

        mg.make_splits = patched
        if args.untargeted:
            original_tt = mg.to_tensor

            def all_region(split):
                x, y, m = original_tt(split)
                return x, y, torch.ones_like(m)

            mg.to_tensor = all_region
        sys.argv = [sys.argv[0], *rest]
        mg.main()
        return

    import data.adult as da
    import method.mirage_adult as ma

    original_adult = da.make_splits

    def patched_adult(*, seed: int = 7, val_fraction: float = 0.30):
        return original_adult(seed=args.data_seed, val_fraction=val_fraction)

    ma.make_splits = patched_adult
    if args.untargeted:
        original_tt_adult = ma.to_tensor

        def all_region_adult(split, device):
            c, k, y, m = original_tt_adult(split, device)
            return c, k, y, torch.ones_like(m)

        ma.to_tensor = all_region_adult
    sys.argv = [sys.argv[0], *rest]
    ma.main()


if __name__ == "__main__":
    main()
