#!/usr/bin/env python3
"""Collate the stage-3 surrogate grid into the four requested quantities.

Each stage-4 run writes two tables this reads, and nothing here recomputes a
correlation -- every number is lifted from those files unchanged:

  model_correlation_summary.csv            row model=ensemble
  median_correlation_by_mic_pcc_threshold.csv   rows >0.00 and >0.30

Reported per config:

  1. median ens r (active)   median_feature_pearson of the ensemble surrogate
                             over every feature that got a surrogate fitted --
                             "how well does sequence explain an active feature",
                             quality over the whole usable dictionary.
     defined                 how many features that median is taken over. Alive
                             features whose activation is constant get no
                             surrogate, so defined <= alive, sometimes well
                             below it, and the median means little when it is
                             small -- hence the column sits next to it.

  2. median |MIC r| (all)    median_mic_to_sae_pcc in the >0.00 band: the
                             typical feature's correlation to MIC across the
                             whole dictionary.

  3. n |MIC r| > 0.30        feature_count in the >0.30 band.

  4. median ens r (gated)    median_ensemble_correlation in the >0.30 band --
     median |MIC r| (gated)  median_mic_to_sae_pcc in the same band.
                             The two medians for the features that cleared the
                             MIC gate: how explainable they are, and how
                             strongly they track MIC.

Sweep columns (val L0, dead, alive) are joined from hp_sweep_results_stage3.csv
so the fidelity numbers can be read against the config that produced them.

    python3 stage3_surrogate_report.py --out stage3_surrogate/results
"""

import argparse
import csv
import os
import sys

SWEEP = "hp_sweep/hp_sweep_results_stage3.csv"
SENTINEL = "median_correlation_by_mic_pcc_threshold.csv"


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def num(row, key):
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="stage3_surrogate")
    ap.add_argument("--sweep", default=SWEEP)
    ap.add_argument("--out", default="stage3_surrogate/results")
    ap.add_argument("--sort", default="median_ens_active",
                    help="column to sort descending by")
    args = ap.parse_args()

    sweep = {r["tag"]: r for r in read_csv(args.sweep)}
    if not sweep:
        sys.exit(f"stage3_surrogate_report.py: no sweep table at {args.sweep}")

    rows, pending = [], []
    for tag in sorted(sweep):
        interp = os.path.join(args.root, tag, "interp")
        # The MIC threshold table is written last by stage 4; anything without
        # it is still running or died, and must not contribute partial numbers.
        if not os.path.exists(os.path.join(interp, SENTINEL)):
            pending.append(tag)
            continue

        ens = next((r for r in read_csv(os.path.join(interp,
                    "model_correlation_summary.csv")) if r["model"] == "ensemble"), {})
        bands = {r["abs_mic_pcc_threshold"]: r
                 for r in read_csv(os.path.join(interp, SENTINEL))}
        allb, gate = bands.get(">0.00", {}), bands.get(">0.30", {})
        s = sweep[tag]

        rows.append({
            "config": tag,
            "d_sae": int(s["d_sae"]),
            "val_l0": round(float(s["val_l0"]), 1),
            "dead_pct": round(float(s["dead_frac"]) * 100, 1),
            "n_alive": int(s["n_alive"]),
            "defined": int(ens["defined_features"]) if ens.get("defined_features") else None,
            "median_ens_active": num(ens, "median_feature_pearson"),
            "mean_ens_active": num(ens, "mean_feature_pearson"),
            "median_mic_all": num(allb, "median_mic_to_sae_pcc"),
            "n_mic_gt_030": int(float(gate["feature_count"])) if gate.get("feature_count") else 0,
            "median_ens_gated": num(gate, "median_ensemble_correlation"),
            "median_mic_gated": num(gate, "median_mic_to_sae_pcc"),
        })

    if not rows:
        sys.exit(f"stage3_surrogate_report.py: no completed configs under {args.root}"
                 f" ({len(pending)} pending)")

    rows.sort(key=lambda r: -(r[args.sort] if r[args.sort] is not None else -9))

    with open(args.out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    cols = [
        ("config", "config", "{}"), ("val_l0", "val L0", "{:.1f}"),
        ("dead_pct", "dead", "{:.1f}%"), ("n_alive", "alive", "{}"),
        ("defined", "defined", "{}"),
        ("median_ens_active", "median ens r (active)", "{:.4f}"),
        ("median_mic_all", "median |MIC r| (all)", "{:.4f}"),
        ("n_mic_gt_030", "n |MIC r|>0.30", "{}"),
        ("median_ens_gated", "median ens r (gated)", "{:.4f}"),
        ("median_mic_gated", "median |MIC r| (gated)", "{:.4f}"),
    ]
    out = ["| " + " | ".join(h for _, h, _ in cols) + " |",
           "|" + "|".join("---" for _ in cols) + "|"]
    for r in rows:
        out.append("| " + " | ".join(
            "--" if r[k] is None else f.format(r[k]) for k, _, f in cols) + " |")
    text = "\n".join(out)

    with open(args.out + ".md", "w") as f:
        f.write("# Stage-3 grid scored on the surrogate models\n\n"
                f"{len(rows)} of {len(sweep)} configs complete"
                + (f" ({len(pending)} pending)" if pending else "") + ". "
                "Every alive feature fitted; medians taken over features that "
                "received a surrogate. Sorted by median ensemble r over active "
                "features.\n\n" + text + "\n")

    print(text)
    print()
    print(f"[s3surr] {len(rows)}/{len(sweep)} complete, {len(pending)} pending")
    print(f"[s3surr] wrote {args.out}.csv and {args.out}.md")


if __name__ == "__main__":
    main()
