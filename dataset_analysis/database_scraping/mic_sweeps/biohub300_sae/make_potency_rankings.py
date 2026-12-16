#!/usr/bin/env python3
"""Build motif_potency_ranking.csv and physchem_potency_ranking.csv.

These two files are the tier-1 results. They were built ad hoc on 2026-08-17
and only the outputs survived until this script existed; stage 07
(`07_rankings.sh`) now rebuilds them, so a winner swap cannot leave the
top-level CSVs describing a different SAE than everything around them.

WHAT IS AGGREGATED
------------------
Stages 5 and 6 emit one signed vote per (unit, feature), already the product of
an enrichment term and the feature's correlation to MIC:

  motif     motif_biology_outputs/motif_feature_evidence.csv
            potency_effect = enrichment_z * direction_r
  physchem  physchem_biology_outputs/feature_descriptor_weights_signed.csv
            mediated_dlog10_mic_per_sd, the same construction per descriptor

Those are the only two inputs. This script pools the votes into one effect per
motif / per descriptor and ranks them.

  --aggregate unweighted   (default) plain mean over the votes. Kinjal's call,
                           2026-08-20: surrogate fidelity is already reflected
                           in the enrichment term, so weighting by it again
                           double-counts the same quantity.

  --aggregate weighted     reproduces what the pipelines write, pooling by
                           evidence_weight = |MIC PCC| x surrogate fidelity.
                           Kept as a self-check, not for use -- it is a
                           different published number, not a rounding
                           difference. Compare on values joined by `motif`,
                           not with diff: many motifs are exact ties and their
                           within-tie order is only stable because of the
                           tiebreak in split_rank.

SIGN CONVENTION
---------------
activity = -log10(MIC), so a POSITIVE sae_potency_effect means the unit LOWERS
MIC. On the physchem side the pooled quantity is a MIC effect, so it is negated
into sae_potency_effect and both rankings then share one convention.

OUTPUT -- three columns each, by request 2026-08-28
---------------------------------------------------
    rank, motif,      sae_potency_effect
    rank, descriptor, sae_potency_effect

There is no `direction` column: rows are written MIC-lowering half first, then
MIC-raising, and `rank` restarts at 1 for each half, so two rows share every
rank number. The sign of sae_potency_effect is what separates them.

`k` is not written either -- it is len(motif) for every row in every input.

    python3 make_potency_rankings.py
    python3 make_potency_rankings.py --aggregate weighted --out-dir /tmp/check
    python3 make_potency_rankings.py --root archive_pre_stage3_20260819T210855
"""

import argparse
import os
import re
import sys

import numpy as np
import pandas as pd

MOTIF_COLS = ["rank", "motif", "sae_potency_effect"]
PHYS_COLS = ["rank", "descriptor", "sae_potency_effect"]


def load(path):
    if not os.path.exists(path):
        sys.exit(f"make_potency_rankings: missing input {path}")
    return pd.read_csv(path)


def pool(effects, weights, unweighted):
    """Consensus effect: the mean of the votes, weighted unless unweighted."""
    effects = np.asarray(effects, dtype=float)
    finite = np.isfinite(effects)
    if not finite.any():
        return np.nan
    effects = effects[finite]
    w = np.ones_like(effects) if unweighted else np.asarray(weights, dtype=float)[finite]
    total = w.sum()
    if total <= 0:
        return np.nan
    return float(np.sum(w * effects) / total)


def split_rank(frame, name_col):
    """MIC-lowering half then MIC-raising, each ranked by descending |effect|."""
    out = []
    for want_positive in (True, False):
        keep = ((frame["sae_potency_effect"] > 0) == want_positive) & \
               (frame["sae_potency_effect"] != 0)
        half = frame[keep].copy()
        # Deterministic tiebreak. 912 of the 3,681 motifs share a bit-identical
        # pooled effect with at least one other; without an explicit secondary
        # key their order follows hash order and shifts between runs, which
        # makes two rankings of the same numbers look different.
        half["_abs"] = half["sae_potency_effect"].abs()
        half = half.sort_values(["_abs", name_col], ascending=[False, True])
        half = half.drop(columns="_abs")
        half.insert(0, "rank", range(1, len(half) + 1))
        out.append(half)
    return pd.concat(out, ignore_index=True)


def write(path, cols, frame):
    frame.reindex(columns=cols).to_csv(path, index=False)
    n_low = int((frame["sae_potency_effect"] > 0).sum())
    print(f"[rank] {path}: {len(frame)} rows "
          f"({n_low} lowers_MIC / {len(frame) - n_low} raises_MIC)")


def motifs(root, out_dir, unweighted):
    ev = load(os.path.join(root, "motif_biology_outputs",
                           "motif_feature_evidence.csv"))
    rows = []
    for motif, g in ev.groupby("motif", sort=False):
        effect = pool(g["potency_effect"], g["evidence_weight"], unweighted)
        if np.isfinite(effect):
            rows.append({"motif": motif, "sae_potency_effect": effect})
    write(os.path.join(out_dir, "motif_potency_ranking.csv"), MOTIF_COLS,
          split_rank(pd.DataFrame(rows), "motif"))


def physchem(root, out_dir, unweighted):
    ev = load(os.path.join(root, "physchem_biology_outputs",
                           "feature_descriptor_weights_signed.csv"))

    # Drop single-residue group_X_fraction descriptors: they restate
    # aa_X_fraction under a "group" label of one member, so keeping both would
    # double-count that residue. The 2026-08-17 file dropped group_C/G/P on
    # exactly this basis (37 descriptors -> 34).
    names = set(ev["descriptor"])
    singles = {d for d in names
               if re.fullmatch(r"group_([A-Z])_fraction", d)
               and f"aa_{d[6]}_fraction" in names}
    if singles:
        ev = ev[~ev["descriptor"].isin(singles)]
        print(f"[rank] dropped {len(singles)} single-residue group descriptors: "
              f"{', '.join(sorted(singles))}")

    rows = []
    for descriptor, g in ev.groupby("descriptor", sort=False):
        mic = pool(g["mediated_dlog10_mic_per_sd"], g["evidence_weight"],
                   unweighted)
        if np.isfinite(mic):
            # potency is the negative of the MIC effect
            rows.append({"descriptor": descriptor, "sae_potency_effect": -mic})
    write(os.path.join(out_dir, "physchem_potency_ranking.csv"), PHYS_COLS,
          split_rank(pd.DataFrame(rows), "descriptor"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--aggregate", default="unweighted",
                    choices=("unweighted", "weighted"))
    args = ap.parse_args()
    out_dir = args.out_dir or args.root
    os.makedirs(out_dir, exist_ok=True)
    unweighted = args.aggregate == "unweighted"
    print(f"[rank] aggregating votes: {args.aggregate} mean")
    motifs(args.root, out_dir, unweighted)
    physchem(args.root, out_dir, unweighted)


if __name__ == "__main__":
    main()
