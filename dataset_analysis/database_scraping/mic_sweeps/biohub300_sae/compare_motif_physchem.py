#!/usr/bin/env python3
"""Compare the physicochemistry of MIC-lowering vs MIC-raising motifs.

Both inputs already exist; nothing here recomputes biology:

  motif_potency_ranking.csv          the signed effect (positive = lowers MIC)
  motif_biology_outputs/
      motif_biology_atlas.csv        per-motif physicochemical descriptors

Every motif in the ranking is used, labelled by its SAE-PREDICTED direction --
the sign of `sae_potency_effect`, since the ranking dropped its explicit
`direction` column on 2026-08-28.
The output is effect size only -- Cohen's d per descriptor between the two
groups, over the 13 composition/charge descriptors the atlas still carries;
structural columns were dropped from stage 5 on 2026-08-29. There is no
significance testing: no p-values, no multiple-comparison correction, no
significance flag. Read the magnitude of d and the group sizes.

    python3 compare_motif_physchem.py

LENGTH CONFOUND -- CHECKED, NOT CORRECTED FOR
---------------------------------------------
Motifs span k = 3, 4, 5 and net_charge is a sum rather than a rate, so it grows
with k. (boman_index and the hydrophobicity scales are per-residue means; the
run-length columns that also grew with k left on 2026-08-29.) The two
groups are not balanced on k either -- lowers_MIC skews long
({3: 513, 4: 663, 5: 741}) against raises_MIC ({3: 571, 4: 610, 5: 593}) -- so
in principle a pooled comparison could partly be reporting "lowers_MIC motifs
are longer".

It is not. This script used to emit a second column, `cohens_d_within_k`, the
same statistic on descriptors z-scored inside their k stratum, which removes any
between-k difference by construction. It tracked the pooled value across all 26
descriptors then present (net_charge 0.271 vs 0.307, cationic_fraction 0.265 vs
0.299, eisenberg_hydrophobicity -0.248 vs -0.255), so the k-imbalance was not moving
the pooled number and the correction was not doing any work. Dropped
2026-08-28; only the pooled `cohens_d` is written now.

Note this says the imbalance is harmless, NOT that the effect is constant in k.
It is not -- broken out per stratum the leading descriptors rise steeply with
motif length (eisenberg_hydrophobicity -0.053 / -0.248 / -0.417 at k = 3/4/5;
boman_index 0.041 / 0.214 / 0.396). The pooled d is an average over that.
"""

import argparse
import os

import numpy as np
import pandas as pd

# 13 descriptors -- composition, charge and transfer free energy only.
#
# Removed 2026-08-28: longest_cationic_run and the five positional/helical-face
# columns from stage 5's structural_context layer (mean_relative_position,
# n_terminal_fraction, c_terminal_fraction, face_cosine,
# on_hydrophobic_face_fraction) -- that layer no longer runs.
#
# Removed 2026-08-29 at Kinjal's request, along with the code that computed
# them in motif_biology_pipeline.py: hydrophobic_moment, amphipathicity_ratio,
# helix_propensity, sheet_propensity, turn_propensity, longest_hydrophobic_run,
# hydrophobic_periodicity. Six of the seven were already in the noise
# (|d| <= 0.062, below has_glycine); the exception was hydrophobic_moment at
# d = +0.243, 5th of 20. Dropping that one does not open a hole: on a 3-5mer the
# helical-wheel sum is dominated by which residues are present rather than by
# their spacing, and over the 3,681-motif atlas it correlated r = +0.54 with
# cationic_fraction, +0.43 with boman_index and -0.44 with
# eisenberg_hydrophobicity -- correlated, not redundant, so expect the
# lowers-vs-raises separation to lose a little, not to move.
DESCRIPTORS = [
    "net_charge", "charge_per_residue", "cationic_fraction", "anionic_fraction",
    "eisenberg_hydrophobicity", "kyte_doolittle_hydropathy", "boman_index",
    "aliphatic_index", "aliphatic_fraction", "aromatic_fraction",
    "has_proline", "has_glycine", "has_cysteine",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="motif_physchem_comparison.csv")
    args = ap.parse_args()

    rank = pd.read_csv(os.path.join(args.root, "motif_potency_ranking.csv"))
    atlas = pd.read_csv(os.path.join(args.root, "motif_biology_outputs",
                                     "motif_biology_atlas.csv"))
    keep = [c for c in DESCRIPTORS if c in atlas.columns]
    # Every remaining descriptor is a bounded mean, count or flag, so none can
    # come back inf. The guard that masked amphipathicity_ratio's division by
    # ~0 went with that column on 2026-08-29; the .dropna() below is still
    # here for a motif missing from the atlas entirely.
    atlas = atlas.copy()
    # k comes from the atlas: the ranking no longer carries it (it is
    # len(motif) for every row), and the balance print below still wants it.
    frame = rank[["motif", "sae_potency_effect"]].merge(
        atlas[["motif", "k"] + keep], on="motif", how="left")

    low = frame["sae_potency_effect"] > 0
    print(f"[cmp] {len(frame)} motifs: {low.sum()} lowers_MIC / {(~low).sum()} raises_MIC")
    print(f"[cmp] k balance  lowers {frame[low].k.value_counts().sort_index().to_dict()}"
          f"  raises {frame[~low].k.value_counts().sort_index().to_dict()}")

    def cohens_d(a, b):
        if len(a) < 3 or len(b) < 3:
            return np.nan
        pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1)
                          + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
        return (a.mean() - b.mean()) / pooled if pooled > 0 else np.nan

    rows = []
    for d in keep:
        ra, rb = frame.loc[low, d].dropna(), frame.loc[~low, d].dropna()
        if len(ra) < 3 or len(rb) < 3:
            continue
        rows.append({
            "descriptor": d,
            "mean_lowers_MIC": ra.mean(), "mean_raises_MIC": rb.mean(),
            "raw_difference": ra.mean() - rb.mean(),
            "cohens_d": cohens_d(ra, rb),
            "n_lowers": len(ra), "n_raises": len(rb),
        })

    out = pd.DataFrame(rows)
    out["favours"] = np.where(out["cohens_d"] > 0, "lowers_MIC", "raises_MIC")
    out = out.reindex(out["cohens_d"].abs().sort_values(ascending=False).index)

    path = os.path.join(args.root, args.out)
    out.to_csv(path, index=False)
    print(f"[cmp] wrote {path}\n")

    hdr = (f"{'descriptor':<30}{'lowers':>10}{'raises':>10}"
           f"{'cohens_d':>10}  favours")
    print(hdr); print("-" * len(hdr))
    for _, r in out.iterrows():
        print(f"{r['descriptor']:<30}{r['mean_lowers_MIC']:>10.3f}"
              f"{r['mean_raises_MIC']:>10.3f}{r['cohens_d']:>10.3f}"
              f"  {r['favours']}")
    print(f"\n[cmp] {len(out)} descriptors compared over {len(frame)} motifs")


if __name__ == "__main__":
    main()
