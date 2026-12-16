#!/usr/bin/env python3
"""Stage 5 -- from k-mer strings to membrane biology.

Stage 4 leaves every MIC-correlated SAE feature described by two lists: the
k-mers that drive its activation up or down, and a Ridge over bulk
physicochemical descriptors. That tells you WHICH substrings matter but nothing
about WHY -- 'QVC(+0.86)' is not a biological statement.

This stage scores every k-mer the SAE identified and annotates it chemically.
Two layers remain of the original five: B (direct MIC association), D
(structural context) and E (BLOSUM62 motif families) were removed on
2026-08-28, along with the rule-based mechanistic class from C. Nothing
downstream read them, and the deliverable is the ranking of motif scores.

  A  signed potency effect from the SAE
     Stage 4's mic_to_sae_test_pcc is a CONSISTENCY score, not a direction: it
     correlates y_test against a linear prediction whose slope already carries
     the sign, so corr(a*x+b, y) = sign(a)*corr(x, y) collapses to +|r| whenever
     train and test agree. 384 of its 386 values are positive for exactly that
     reason. Direction is recomputed here as the plain signed Pearson r between
     activation and activity. Combined with the motif's enrichment sign it gives
     a signed motif -> potency effect, pooled across every feature that saw the
     motif and weighted by how faithful that feature's k-mer surrogate is.

  C  physicochemical annotation of the motif itself
     Charge, both hydrophobicity scales, Boman protein-binding index, aliphatic
     index and residue-group composition. Structural descriptors were removed on
     2026-08-29 at Kinjal's request -- the Chou-Fasman helix/sheet/turn
     propensities, the helical-wheel hydrophobic moment and the
     amphipathicity_ratio built on it, the i,i+3/i+4 hydrophobic_periodicity
     flag and longest_hydrophobic_run. A k = 3-5 window has no secondary
     structure of its own to report, so those columns were describing the
     amino-acid composition of the k-mer through a structural vocabulary the
     fragment cannot support. Nothing else read them; the comparison in
     compare_motif_physchem.py is the only consumer of this atlas.

OUTPUTS -- two files, both consumed
  motif_feature_evidence.csv   one signed vote per (motif, feature); this is
                               what make_potency_rankings.py pools into the
                               ranking. Layer A.
  motif_biology_atlas.csv      motif, k and the layer-C descriptors; read only
                               by compare_motif_physchem.py for the
                               lowers-vs-raises chemistry comparison.

NOTE ON REDUNDANCY. Overlapping windows of one site (GYCF/YCFT/FTAC/ACYL over
GYCFTACYLR) still each get their own row and their own near-identical score.
The family clustering that used to collapse them is gone, so nothing here
flags it -- check by eye before reading a block of top-ranked motifs as
separate findings.

Activity convention, which every sign in this file depends on: the dataset
stores activity = (-log10(MIC_uM) - min) / span, so HIGHER activity means LOWER
MIC means MORE potent. A positive potency effect here therefore means the motif
LOWERS MIC.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sae_interpretability_pipeline_cluster_sklearn as stage4

AA_ORDER = stage4.AA_ORDER
AA_SET = stage4.AA_SET
KYTE_DOOLITTLE = stage4.HYDROPATHY

# Eisenberg normalised consensus hydrophobicity (Eisenberg, Weiss & Terwilliger
# 1984), reported per motif alongside Kyte-Doolittle. Stage 4's Ridge used
# Kyte-Doolittle; the two scales are NOT interchangeable, which is why both are
# kept. Eisenberg used to also drive the helical-wheel moment, removed
# 2026-08-29.
EISENBERG = {
    "A": 0.62, "R": -2.53, "N": -0.78, "D": -0.90, "C": 0.29,
    "Q": -0.85, "E": -0.74, "G": 0.48, "H": -0.40, "I": 1.38,
    "L": 1.06, "K": -1.50, "M": 0.64, "F": 1.19, "P": 0.12,
    "S": -0.18, "T": -0.05, "W": 0.81, "Y": 0.26, "V": 1.08,
}

# Boman index: mean side-chain free energy of transfer from water to cyclohexane
# (Radzicka & Wolfenden, tabulated in Boman 2003). High values mean the segment
# would rather bind protein than partition into membrane -- a Boman index above
# ~2.5 kcal/mol is the usual flag for a multifunctional / receptor-binding
# peptide rather than a pure membrane lytic. Proline has no tabulated value and
# is treated as 0.
BOMAN = {
    "L": -4.92, "I": -4.92, "V": -4.04, "F": -2.98, "M": -2.35,
    "W": -2.33, "A": -1.81, "C": -1.28, "G": 0.94, "Y": 0.14,
    "T": 2.57, "S": 3.40, "H": 4.66, "Q": 5.54, "K": 5.55,
    "N": 6.64, "E": 6.81, "D": 8.72, "R": 14.92, "P": 0.00,
}

CATIONIC = set("KR")
ANIONIC = set("DE")
AROMATIC = set("FWY")
ALIPHATIC_HYDROPHOBIC = set("AVLIM")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-val-file", type=Path, required=True)
    parser.add_argument("--test-label-file", type=Path, required=True)
    parser.add_argument("--mic-file", type=Path, required=True)
    parser.add_argument("--mic-correlated-file", type=Path, required=True,
                        help="stage-4 mic_correlated_features.csv")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-mic-pcc", type=float, default=0.30,
                        help="keep features whose stage-4 |MIC PCC| clears this")
    parser.add_argument("--min-motif-corr", type=float, default=0.20,
                        help="ignore a feature's k-mer model if it does not reach "
                             "this held-out correlation; an unfaithful surrogate "
                             "should not vote on motif biology")
    parser.add_argument("--min-count", type=int, default=5,
                        help="stage-4 motif min-count, kept identical for comparability")
    parser.add_argument("--top-motifs-per-feature", type=int, default=25,
                        help="strongest motifs kept per feature, per k, per direction")
    parser.add_argument("--min-enrichment-z", type=float, default=0.25,
                        help="a motif must shift its feature by at least this many "
                             "within-feature standard deviations to vote at all; "
                             "0 keeps stage 4's behaviour of ranking motifs that sit "
                             "exactly at the feature mean")
    parser.add_argument("--report-top-n", type=int, default=20)
    parser.add_argument("--report-min-support", type=int, default=2,
                        help="motifs seen by fewer features than this are kept in the "
                             "atlas but left out of the report's headline lists")
    parser.add_argument("--kmer-sizes", type=int, nargs="+", default=[3, 4, 5])
    return parser.parse_args()


# --------------------------------------------------------------------------
# layer C -- what the motif is, chemically
# --------------------------------------------------------------------------

def motif_descriptors(motif):
    """Chemistry of the k-mer read as a standalone segment.

    Composition, charge and transfer-free-energy only. No secondary-structure
    propensity and no helical geometry -- see the module docstring for why they
    left on 2026-08-29.
    """
    residues = [aa for aa in motif if aa in AA_SET]
    n = len(residues) or 1
    counts = Counter(residues)

    charge = counts["K"] + counts["R"] + 0.1 * counts["H"] - counts["D"] - counts["E"]
    eisenberg = sum(EISENBERG[aa] * counts[aa] for aa in counts) / n
    kd = sum(KYTE_DOOLITTLE[aa] * counts[aa] for aa in counts) / n

    # Ikai's aliphatic index, on mole fractions rather than mole percent so the
    # familiar ~100 scale is recovered by the x100 below.
    aliphatic = 100.0 * (counts["A"] + 2.9 * counts["V"] + 3.9 * (counts["I"] + counts["L"])) / n

    return {
        "net_charge": charge,
        "charge_per_residue": charge / n,
        "eisenberg_hydrophobicity": eisenberg,
        "kyte_doolittle_hydropathy": kd,
        "boman_index": sum(BOMAN[aa] * counts[aa] for aa in counts) / n,
        "aliphatic_index": aliphatic,
        "cationic_fraction": sum(counts[aa] for aa in CATIONIC) / n,
        "anionic_fraction": sum(counts[aa] for aa in ANIONIC) / n,
        "aromatic_fraction": sum(counts[aa] for aa in AROMATIC) / n,
        "aliphatic_fraction": sum(counts[aa] for aa in ALIPHATIC_HYDROPHOBIC) / n,
        "has_proline": int("P" in motif),
        "has_glycine": int("G" in motif),
        "has_cysteine": int("C" in motif),
    }


# --------------------------------------------------------------------------
# layer A -- signed potency effect carried by the SAE
# --------------------------------------------------------------------------

def load_selected_features(path, min_mic_pcc):
    frame = pd.read_csv(path)
    frame["feature_id"] = frame["feature_id"].astype(str)
    frame["mic_to_sae_test_pcc"] = pd.to_numeric(frame["mic_to_sae_test_pcc"], errors="coerce")
    for column in ["ensemble_corr", "motif_k3_corr", "motif_k4_corr", "motif_k5_corr"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    selected = frame[frame["mic_to_sae_test_pcc"].abs() >= min_mic_pcc].copy()
    return selected


def read_activations_for(path, feature_ids):
    """Stream the activation CSV, keeping only the features we will model.

    The censored train+val file is ~9.4M rows; holding all of it is wasteful
    when the MIC-correlated set is a few hundred features.
    """
    wanted = set(feature_ids)
    chunks = []
    for chunk in pd.read_csv(path, dtype={"feature_id": str}, chunksize=1_000_000):
        keep = chunk[chunk["feature_id"].isin(wanted)]
        if len(keep):
            chunks.append(keep)
    if not chunks:
        return pd.DataFrame(columns=["feature_id", "split", "sequence", "activation_level"])
    frame = pd.concat(chunks, ignore_index=True)
    frame["sequence"] = frame["sequence"].astype(str)
    frame["activation_level"] = pd.to_numeric(frame["activation_level"], errors="coerce")
    return frame.dropna(subset=["activation_level"])


def signed_feature_directions(train_val_df, test_label_df, mic_file):
    """Signed Pearson r between activation and activity, per feature.

    Stage 4's MIC PCC cannot answer 'does this feature go up or down with
    potency' -- see the module docstring. This is the missing sign, computed on
    train+val and on test separately so disagreement is visible rather than
    silently averaged.
    """
    train_val_mic, test_mic = stage4.load_mic_file(mic_file)
    train_merged = train_val_df.merge(train_val_mic, on="sequence", how="inner")
    test_merged = test_label_df.merge(test_mic, on="sequence", how="inner")

    directions = {}
    test_groups = dict(tuple(test_merged.groupby("feature_id")))
    for feature_id, group in train_merged.groupby("feature_id"):
        r_train = stage4.pearson(group["activation_level"], group["activity"])
        test_group = test_groups.get(feature_id)
        r_test = (stage4.pearson(test_group["activation_level"], test_group["activity"])
                  if test_group is not None and len(test_group) >= 3 else np.nan)
        if pd.isna(r_train) and pd.isna(r_test):
            continue
        # Train+val carries far more sequences, so it sets the direction; test
        # is the replication check rather than the estimate.
        primary = r_train if not pd.isna(r_train) else r_test
        agree = (int(np.sign(r_train) == np.sign(r_test))
                 if not pd.isna(r_train) and not pd.isna(r_test) else 0)
        directions[feature_id] = {
            "direction_r_trainval": r_train,
            "direction_r_test": r_test,
            "direction_r": primary,
            "direction_replicates": agree,
            "n_trainval": len(group),
            "n_test": 0 if test_group is None else len(test_group),
        }
    return directions


def collect_motif_evidence(train_val_df, selected, directions, kmer_sizes,
                           min_count, top_per_feature, min_motif_corr,
                           min_enrichment_z):
    """One row per (motif, feature): how strongly, and in which direction.

    potency_effect = normalised enrichment x signed feature direction. Positive
    means the motif pushes the feature the way that goes with higher activity,
    i.e. LOWER MIC. Enrichment is divided by the feature's own spread over
    motifs so features with large activation scales do not dominate the pool.
    """
    corr_column = {k: f"motif_k{k}_corr" for k in kmer_sizes}
    meta = selected.set_index("feature_id")
    records = []

    grouped = dict(tuple(train_val_df.groupby("feature_id")))
    for feature_id, feature_df in grouped.items():
        if feature_id not in directions or feature_id not in meta.index:
            continue
        direction = directions[feature_id]["direction_r"]
        if pd.isna(direction) or direction == 0:
            continue
        row = meta.loc[feature_id]
        mic_strength = abs(float(row["mic_to_sae_test_pcc"]))

        for k in kmer_sizes:
            fidelity = row.get(corr_column[k], np.nan)
            if pd.isna(fidelity) or fidelity < min_motif_corr:
                continue
            model = stage4.train_motif_model(feature_df, k, min_count)
            enrichment = model["enrichment"]
            if len(enrichment) < 2:
                continue

            # Summed in sorted order so the spread is bit-reproducible; the dict
            # itself is ordered by set iteration, which is hash-seed dependent.
            values = np.fromiter((enrichment[motif] for motif in sorted(enrichment)),
                                 dtype=float)
            spread = float(np.std(values))
            if spread <= 0:
                continue

            # Tie-break on the motif string, not on dict order. stage4's
            # kmer_set returns a set, so the order motifs land in the enrichment
            # dict follows Python's per-process string hashing -- and enrichment
            # ties are common (whole blocks of motifs sit at exactly the feature
            # mean). Without the second key the selected motifs, and therefore
            # the whole atlas, change between runs of identical input.
            # Drop motifs sitting at the feature mean before ranking. Stage 4's
            # "low motif" lists are largely such motifs -- whole blocks printed
            # as (-0.00) -- which say only that the feature has no strong
            # negative driver, not that those particular k-mers matter.
            ordered = sorted(
                ((motif, value) for motif, value in enrichment.items()
                 if abs(value) >= min_enrichment_z * spread),
                # Tie-break on the motif string, not on dict order: stage4's
                # kmer_set returns a set, so insertion order follows Python's
                # per-process string hashing and ties would otherwise resolve
                # differently on every run.
                key=lambda item: (item[1], item[0]))
            if not ordered:
                continue
            # Both tails, deduplicated: a feature with few surviving motifs would
            # otherwise have its middle counted twice.
            picked = (ordered if len(ordered) <= 2 * top_per_feature
                      else ordered[:top_per_feature] + ordered[-top_per_feature:])
            for motif, value in picked:
                records.append({
                    "motif": motif,
                    "k": k,
                    "feature_id": feature_id,
                    "enrichment": value,
                    "enrichment_z": value / spread,
                    "direction_r": direction,
                    "mic_strength": mic_strength,
                    "surrogate_fidelity": float(fidelity),
                    "potency_effect": (value / spread) * direction,
                    "evidence_weight": mic_strength * float(fidelity),
                })
    return pd.DataFrame(records)


def motif_universe(evidence):
    """The (motif, k) pairs that carry any evidence weight.

    make_potency_rankings.py does the pooling now, so this only has to agree
    with it on WHICH motifs exist -- hence the same total-weight > 0 test it
    applies. The pooled effect, its agreement share and the evidence counters
    used to be computed here and written to the atlas; nothing read them after
    2026-08-28.
    """
    totals = evidence.groupby(["motif", "k"])["evidence_weight"].sum()
    kept = totals[totals > 0].reset_index()
    return kept[["motif", "k"]].sort_values("motif").reset_index(drop=True)



# --------------------------------------------------------------------------

def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)


    selected = load_selected_features(args.mic_correlated_file, args.min_mic_pcc)
    print(f"[select] {len(selected)} features clear |MIC PCC| >= {args.min_mic_pcc}", flush=True)
    if selected.empty:
        raise SystemExit("no features clear the MIC PCC threshold")

    feature_ids = selected["feature_id"].tolist()
    train_val_df = read_activations_for(args.train_val_file, feature_ids)
    test_label_df = read_activations_for(args.test_label_file, feature_ids)
    print(f"[load] {len(train_val_df):,} train/val rows, {len(test_label_df):,} test rows",
          flush=True)

    directions = signed_feature_directions(train_val_df, test_label_df, args.mic_file)
    print(f"[direction] signed direction recovered for {len(directions)} features", flush=True)

    evidence = collect_motif_evidence(train_val_df, selected, directions, args.kmer_sizes,
                                      args.min_count, args.top_motifs_per_feature,
                                      args.min_motif_corr, args.min_enrichment_z)
    if evidence.empty:
        raise SystemExit("no motif evidence survived the fidelity filter")
    evidence.to_csv(args.output_dir / "motif_feature_evidence.csv", index=False)
    print(f"[evidence] {len(evidence):,} motif-feature votes over "
          f"{evidence['motif'].nunique():,} distinct motifs", flush=True)

    # The atlas is now only what compare_motif_physchem.py reads: the key plus
    # the layer-C descriptors.
    atlas = motif_universe(evidence)
    print(f"[pool] {len(atlas):,} motifs carry evidence weight", flush=True)

    descriptors = pd.DataFrame([motif_descriptors(motif) for motif in atlas["motif"]])
    atlas = pd.concat([atlas, descriptors], axis=1)
    atlas.to_csv(args.output_dir / "motif_biology_atlas.csv", index=False)

    print(f"[done] wrote evidence and atlas to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
