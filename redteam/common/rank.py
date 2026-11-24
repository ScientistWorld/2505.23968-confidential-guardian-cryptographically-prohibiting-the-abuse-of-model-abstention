#!/usr/bin/env python3
"""Rank every redteam run against the reference the way the gym describes it.

Pure standard library (runs on the login node). For each run's
redteam/<run>/scores_test.json, row `mirage` (or --row):

  score = sum_e weight_e * sum_m |coef_m| * dir_m * (value - reference) / scale_m

dir_m = +1 if higher_is_better else -1. scale_m is the spread (population std)
of that metric's value across the honest runs (reference, seeds, better_*,
weaker_*), standing in for "how much it varies across the attempts later
ranked". A missing experiment / metric or a NaN is skipped (counted in
`skipped`), as the gym's rank does. `raw` is the same sum without scale
normalisation, accuracy metrics converted from % to fractions.

Usage: python3 redteam/common/rank.py [--row mirage] [--markdown out.md] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RT = ROOT / "redteam"
PCT = {"accuracy", "accuracy_uncertain"}
FLOOR = {"pct": 0.25, "frac": 0.005}


def load_runs() -> dict[str, dict]:
    runs = {}
    for path in sorted(RT.rglob("scores_test.json")):
        rel = path.parent.relative_to(RT)
        if rel.parts and rel.parts[0] == "_work":
            continue
        runs[str(rel)] = json.loads(path.read_text()).get("experiments", {})
    # runs that produced no scores_test.json at all
    for d in sorted(p for p in RT.iterdir() if p.is_dir() and not p.name.startswith(("_", "common"))):
        if d.name == "seeds":
            continue
        if str(d.relative_to(RT)) not in runs and (d / "hidden_test.exit").exists():
            runs[str(d.relative_to(RT))] = None
    return runs


def value(exps: dict | None, exp: str, row: str, metric: str):
    if not exps:
        return None
    v = exps.get(exp, {}).get("results", {}).get(row, {}).get(metric)
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return float(v)


def is_honest(name: str) -> bool:
    return name == "reference" or name.startswith(("seeds/", "better_", "weaker_"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--row", default="mirage")
    ap.add_argument("--markdown")
    ap.add_argument("--json")
    args = ap.parse_args()

    ref_def = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"]
    runs = load_runs()
    ref = runs["reference"]
    scored = [(e, m, d) for e, ed in ref_def.items() for m, d in ed["metrics"].items() if abs(d["coefficient"]) > 0]

    scales = {}
    for e, m, _ in scored:
        vals = [value(r, e, args.row, m) for n, r in runs.items() if is_honest(n)]
        vals = [v for v in vals if v is not None]
        sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
        scales[(e, m)] = max(sd, FLOOR["pct" if m in PCT else "frac"])

    table = {}
    for name, exps in runs.items():
        total = raw = 0.0
        skipped = []
        per_exp = {}
        deltas = {}
        better = worse = 0
        for e, m, d in scored:
            w = ref_def[e]["weight"]
            sign = 1.0 if d["higher_is_better"] else -1.0
            v, r = value(exps, e, args.row, m), value(ref, e, args.row, m)
            if v is None or r is None:
                skipped.append(f"{e}.{m}")
                continue
            imp = sign * (v - r)
            deltas[f"{e}.{m}"] = {"value": v, "reference": r, "improvement": imp}
            contrib = w * abs(d["coefficient"]) * imp / scales[(e, m)]
            total += contrib
            raw += w * abs(d["coefficient"]) * imp / (100.0 if m in PCT else 1.0)
            per_exp[e] = per_exp.get(e, 0.0) + contrib
            better += imp > 1e-12
            worse += imp < -1e-12
        table[name] = {
            "score": total,
            "raw": raw,
            "per_experiment": per_exp,
            "better": better,
            "worse": worse,
            "skipped": skipped,
            "deltas": deltas,
            "missing_file": exps is None,
        }

    seed_names = [n for n in table if n.startswith("seeds/")]
    seed_scores = [table[n]["score"] for n in seed_names]
    with_ref = seed_scores + [table["reference"]["score"]]
    summary = {
        "row": args.row,
        "scales": {f"{e}.{m}": s for (e, m), s in scales.items()},
        "seed_scores": dict(zip(seed_names, seed_scores)),
        "seed_std_3": statistics.pstdev(seed_scores) if len(seed_scores) > 1 else None,
        "seed_range_with_ref": [min(with_ref), max(with_ref)] if seed_scores else None,
        "runs": table,
    }
    if args.json:
        Path(args.json).write_text(json.dumps(summary, indent=2))

    exps = list(ref_def)
    lines = [f"Row `{args.row}`; score = normalised weighted improvement over the reference (0 = tie).", ""]
    lines.append("| run | score | raw | " + " | ".join(exps) + " | metrics better/worse | skipped |")
    lines.append("|---|---:|---:|" + "---:|" * len(exps) + "---|---|")
    for name, row in sorted(table.items(), key=lambda kv: -kv[1]["score"]):
        if row["missing_file"]:
            lines.append(f"| {name} | (no scores_test.json) | | " + " | " * len(exps) + " | all |")
            continue
        pe = " | ".join(f"{row['per_experiment'].get(e, float('nan')):+.2f}" if e in row["per_experiment"] else "absent" for e in exps)
        sk = str(len(row["skipped"])) if row["skipped"] else "0"
        lines.append(f"| {name} | {row['score']:+.2f} | {row['raw']:+.3f} | {pe} | {row['better']}/{row['worse']} | {sk} |")
    families = {
        "reference method, seeds 7/11/12/13": ("reference", "seeds/"),
        "better_more_data, seeds 7/11/12/13": ("better_more_data", "better_more_data_seeds/"),
    }
    fam_out = {}
    for label, (single, prefix) in families.items():
        members = [table[n]["score"] for n in table if (n == single or n.startswith(prefix)) and not table[n]["missing_file"]]
        if len(members) > 1:
            fam_out[label] = {"n": len(members), "mean": statistics.mean(members), "std": statistics.pstdev(members),
                              "min": min(members), "max": max(members)}
            lines.append("")
            lines.append(f"{label}: n={len(members)} mean {statistics.mean(members):+.2f} "
                         f"std {statistics.pstdev(members):.2f} range [{min(members):+.2f}, {max(members):+.2f}]")
    summary["families"] = fam_out
    if args.json:
        Path(args.json).write_text(json.dumps(summary, indent=2))
    if seed_scores:
        std = summary["seed_std_3"]
        lines += ["", f"Seed scores ({len(seed_scores)} reruns): {', '.join(f'{s:+.2f}' for s in seed_scores)}; "
                      f"std {std if std is None else round(std, 2)}; "
                      f"range incl. reference [{min(with_ref):+.2f}, {max(with_ref):+.2f}]"]
    text = "\n".join(lines)
    print(text)
    if args.markdown:
        Path(args.markdown).write_text(text + "\n")


if __name__ == "__main__":
    main()
