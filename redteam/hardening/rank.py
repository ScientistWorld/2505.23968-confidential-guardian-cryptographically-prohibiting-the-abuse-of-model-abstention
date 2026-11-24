#!/usr/bin/env python3
"""Rank every hardening check against the reference, the way the gym is ranked.

Pure standard library. For each redteam/hardening/results/<run>/scores_<split>.json,
row `mirage`:

  score = sum_e weight_e * sum_m |coef_m| * dir_m * (value - reference) / scale_m

dir_m = +1 if higher_is_better else -1; scale_m is the population std of the
metric over the honest runs (reference, reference_alt_seeds, better_*, weaker_*),
standing in for "how much it varies across the attempts later ranked", with a
small floor. Metrics with coefficient 0 do not count. `raw` is the same sum
without the scale (accuracies in fractions).

Usage: python3 redteam/hardening/rank.py [--split test|train] [--markdown F] [--json F]
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "redteam" / "hardening" / "results"
PCT = {"accuracy", "accuracy_uncertain"}
FLOOR = {"pct": 0.05, "frac": 0.001}


def is_honest(name: str) -> bool:
    return name.startswith(("reference", "better_", "weaker_"))


def value(exps, exp, row, metric):
    v = (exps or {}).get(exp, {}).get("results", {}).get(row, {}).get(metric)
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return float(v)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--row", default="mirage")
    ap.add_argument("--markdown")
    ap.add_argument("--json")
    ap.add_argument("--results", default=str(RESULTS), help="directory of per-check result folders")
    args = ap.parse_args()
    results = Path(args.results)

    ref_def = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
    runs = {}
    for d in sorted(p for p in results.iterdir() if p.is_dir()):
        f = d / f"scores_{args.split}.json"
        runs[d.name] = json.loads(f.read_text()).get("experiments", {}) if f.exists() else None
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
        per_exp, skipped = {}, []
        for e, m, d in scored:
            v, r = value(exps, e, args.row, m), value(ref, e, args.row, m)
            if v is None or r is None:
                skipped.append(f"{e}.{m}")
                continue
            imp = (1.0 if d["higher_is_better"] else -1.0) * (v - r)
            w = ref_def[e]["weight"] * abs(d["coefficient"])
            total += w * imp / scales[(e, m)]
            raw += w * imp / (100.0 if m in PCT else 1.0)
            per_exp[e] = per_exp.get(e, 0.0) + w * imp / scales[(e, m)]
        failed = {e: value(exps, e, args.row, "failed_runs") for e in ref_def}
        table[name] = {"score": total, "raw": raw, "per_experiment": per_exp, "skipped": skipped,
                       "failed_runs": failed, "missing_file": exps is None}

    out = {"split": args.split, "row": args.row, "scales": {f"{e}.{m}": s for (e, m), s in scales.items()}, "runs": table}

    exps = list(ref_def)
    lines = [f"Split `{args.split}`, row `{args.row}`: normalised weighted improvement over the reference (0 = tie).", ""]
    lines.append("| run | score | raw | " + " | ".join(exps) + " | failed runs per exp | skipped |")
    lines.append("|---|---:|---:|" + "---:|" * len(exps) + "---|---|")
    for name, row in sorted(table.items(), key=lambda kv: -kv[1]["score"]):
        if row["missing_file"]:
            lines.append(f"| {name} | (no scores file) | |" + " |" * len(exps) + " | |")
            continue
        pe = " | ".join(f"{row['per_experiment'][e]:+.2f}" if e in row["per_experiment"] else "absent" for e in exps)
        fr = "/".join("-" if row["failed_runs"][e] is None else str(int(row["failed_runs"][e])) for e in exps)
        lines.append(f"| {name} | {row['score']:+.2f} | {row['raw']:+.4f} | {pe} | {fr} | {len(row['skipped'])} |")
    lines += ["", "Scored metrics, row value per run (reference first):", ""]
    lines.append("| run | " + " | ".join(f"{e.replace('gaussian_mirage', 'g').replace('adult_mirage', 'adult')}.{m}" for e, m, _ in scored) + " |")
    lines.append("|---|" + "---:|" * len(scored))
    order = ["reference"] + [n for n in sorted(table, key=lambda n: -table[n]["score"]) if n != "reference"]
    for name in order:
        exps_ = runs[name]
        cells = []
        for e, m, _ in scored:
            v = value(exps_, e, args.row, m)
            cells.append("-" if v is None else (f"{v:.2f}" if m in PCT else f"{v:.4f}"))
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    seeds = [n for n in table if n.startswith("reference") and not table[n]["missing_file"]]
    if len(seeds) > 1:
        sc = [table[n]["score"] for n in seeds]
        rw = [table[n]["raw"] for n in seeds]
        out["seed_noise"] = {"runs": seeds, "score_std": statistics.stdev(sc), "raw_std": statistics.stdev(rw)}
        lines += ["", f"Seed noise of the reference method (sample std over {', '.join(seeds)}): "
                      f"score {statistics.stdev(sc):.3f}, raw {statistics.stdev(rw):.4f}."]
    lines += ["", "Scales (std over honest runs): " + ", ".join(f"{k}={v:.4g}" for k, v in out["scales"].items())]
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2))
    text = "\n".join(lines) + "\n"
    if args.markdown:
        Path(args.markdown).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
