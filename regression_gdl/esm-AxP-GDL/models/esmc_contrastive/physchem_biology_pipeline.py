#!/usr/bin/env python3
"""Stage 6 -- from descriptor Ridge coefficients to membrane biophysics.

Stage 5 answered 'which substrings does this feature read, and do they move
MIC'. It is the sequence-grammar half of the story. This stage is the other
half: every MIC-correlated SAE feature also carries a Ridge over 37 bulk
physicochemical descriptors (charge, hydrophobicity, both hydrophobic moments,
length, residue-group fractions), and those coefficients have been sitting in
physicochemical_feature_weights.csv without ever being turned into a statement
about potency.

The problem with reading them raw is that a coefficient says 'this descriptor
raises this feature's activation'. That is a statement about the SAE, not about
E. coli. To get to biology you need the second link -- whether the feature
itself rises or falls with potency -- and then to compose the two.

Six layers:

  A  signed feature direction
     Same correction stage 5 makes. mic_to_sae_test_pcc is a consistency score
     whose sign is eaten by the surrogate slope; direction is the plain signed
     Pearson r between activation and activity, computed on train+val with test
     held back for replication. Positive r = activation rises with activity =
     the feature marks LOWER MIC.

  B  per-feature descriptor sensitivity in comparable units
     Stage 4's Ridge was fit on raw activation, so its coefficients carry each
     feature's own activation scale and cannot be pooled. Refit here on
     z-scored activation: w* is 'SDs of activation per SD of descriptor'.
     Reported with out-of-sample fidelity (test R^2 / Pearson) and a
     participation ratio that says whether the feature is a specialist reading
     one property or a generalist smearing over many.

  C  the chain rule -- descriptor -> activation -> MIC
     d(log10 MIC) / d(SD of descriptor), routed through feature f, is
         -span * sd(activity) * r_f * w*_{f,d}
     (the minus sign because activity = -log10 MIC rescaled). Pooling that
     across every feature that reads descriptor d, weighted by how much each
     feature is worth (|r_f| x descriptor-model fidelity), gives a consensus
     physicochemical SAR read entirely through the SAE.

  D  does the SAE-mediated SAR match the dataset?
     Layer C never looks at MIC as a function of a descriptor -- it only ever
     multiplies two SAE-internal quantities. So the direct univariate and
     multivariate descriptor -> log10 MIC fits are computed independently and
     the two rankings compared. Agreement means the SAE decomposed real
     biophysics; disagreement localises exactly which property it distorts.

  E  archetypes and what is left over
     Features are clustered on their w* profiles into physicochemical
     archetypes (cationic sensors, hydrophobic-moment sensors, length sensors,
     ...) so the 124 features collapse to a handful of axes. The residual
     question -- how much potency signal a feature carries that bulk
     composition cannot explain -- is answered by the partial correlation
     between activation and activity given the full descriptor prediction.
     A high partial r is the quantitative case for stage 5 existing at all.

  F  nonlinearity and chemical niche
     A Ridge coefficient assumes charge helps monotonically. AMP biophysics
     says it does not: charge helps to a point, hydrophobicity helps to a
     point, and past the optimum you get aggregation and haemolysis instead of
     killing. Binning peptides by descriptor decile and reading mean activation
     tests that directly -- a feature whose profile is a plateau or an inverted
     U is detecting a WINDOW, and the window edges are the design constraint.
     Each feature's chemical niche (the descriptor centroid of the peptides in
     its top activation decile, as Cohen's d against the corpus) says which
     region of charge-hydrophobicity space the feature has claimed, and the
     activation-decile MIC dose-response says what that region is worth in
     fold-change.

Activity convention, inherited from stages 4 and 5: activity =
(-log10(MIC_uM) - min) / span, so HIGHER activity = LOWER MIC = more potent.
A positive potency effect means the property LOWERS MIC.
"""

import argparse
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sae_interpretability_pipeline_cluster_sklearn as stage4
import motif_biology_pipeline as stage5


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-val-file", type=Path, required=True)
    parser.add_argument("--test-label-file", type=Path, required=True)
    parser.add_argument("--mic-file", type=Path, required=True)
    parser.add_argument("--mic-correlated-file", type=Path, required=True)
    parser.add_argument("--scaler-file", type=Path, default=None,
                        help="scaler_*.pkl from the MIC build; converts activity "
                             "deltas into log10(MIC uM)")
    parser.add_argument("--min-mic-pcc", type=float, default=0.30)
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


# ---------------------------------------------------------------- layer A/B --

def load_selected_features(path, min_mic_pcc):
    frame = pd.read_csv(path)
    frame["feature_id"] = frame["feature_id"].astype(str)
    frame["mic_to_sae_test_pcc"] = pd.to_numeric(frame["mic_to_sae_test_pcc"],
                                                 errors="coerce")
    for column in ["ensemble_corr", "motif_k3_corr", "motif_k4_corr",
                   "motif_k5_corr", "physicochemical_corr"]:
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame[frame["mic_to_sae_test_pcc"].abs() >= min_mic_pcc].copy()


def descriptor_matrix(sequences):
    """Descriptors for a list of unique sequences, in stage 4's exact form.

    Computed once over the unique sequence set and then indexed per feature --
    every feature sees the same corpus, so recomputing 124 times would be 124x
    the work for identical numbers.
    """
    frame = stage4.sequence_feature_matrix(sequences)
    frame.index = list(sequences)
    return frame


def fit_feature_descriptor_model(x_train, z_train, x_test, z_test, alpha):
    """Ridge on z-scored activation: w* is SD(activation) per SD(descriptor).

    Fit on train+val, scored on the held-out partition. Standardising the
    response is what makes weights comparable between a feature that activates
    in [0, 1] and one that activates in [0, 40] -- stage 4's raw-activation
    Ridge could not be pooled for exactly that reason.
    """
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    model.fit(x_train, z_train)
    weights = model[-1].coef_.ravel().astype(float)

    prediction_train = model.predict(x_train)
    prediction_test = model.predict(x_test) if len(x_test) else np.array([])

    r_test = stage4.pearson(pd.Series(prediction_test), pd.Series(z_test)) \
        if len(prediction_test) >= 3 else np.nan
    if len(prediction_test) >= 3:
        residual = np.sum((np.asarray(z_test) - prediction_test) ** 2)
        total = np.sum((np.asarray(z_test) - np.mean(z_test)) ** 2)
        r2_test = float(1.0 - residual / total) if total > 0 else np.nan
    else:
        r2_test = np.nan

    r_train = stage4.pearson(pd.Series(prediction_train), pd.Series(z_train))
    return weights, prediction_train, float(r_train), float(r_test), r2_test




def build_feature_profiles(train_val_df, test_label_df, train_mic, test_mic,
                           descriptors, alpha, log10_span):
    """One signed vote per (feature, descriptor), in log10 MIC units.

    This is the only thing stage 6 produces. For each MIC-gated feature it fits
    a Ridge from the bulk descriptors to standardised activation, then composes
    each coefficient with the feature's signed potency direction to get
    d(log10 MIC) / d(SD of descriptor). `evidence_weight` is what
    make_potency_rankings.py would pool by under --aggregate weighted.

    Trimmed to exactly that on 2026-08-28. The per-feature `profiles` frame,
    the activation-decile dose-response, the chemical-niche Cohen's d block and
    the whole length-residualised duplicate of the fit were removed -- nothing
    read any of them once the ranking became rank/descriptor/effect.
    """
    train_merged = train_val_df.merge(train_mic, on="sequence", how="inner")
    test_merged = test_label_df.merge(test_mic, on="sequence", how="inner")
    test_groups = dict(tuple(test_merged.groupby("feature_id")))
    descriptor_names = list(descriptors.columns)

    activity_sd = float(train_merged["activity"].std())
    weight_rows = []

    for feature_id, group in train_merged.groupby("feature_id"):
        activation = group["activation_level"].to_numpy(dtype=float)
        if len(group) < 30 or np.std(activation) <= 0:
            continue

        mean, sd = float(np.mean(activation)), float(np.std(activation))
        z_train = (activation - mean) / sd
        x_train = descriptors.loc[group["sequence"]].to_numpy(dtype=float)

        test_group = test_groups.get(feature_id)
        if test_group is not None and len(test_group) >= 3:
            x_test = descriptors.loc[test_group["sequence"]].to_numpy(dtype=float)
            z_test = (test_group["activation_level"].to_numpy(dtype=float) - mean) / sd
        else:
            x_test, z_test = np.empty((0, x_train.shape[1])), np.empty(0)

        weights, _, _, phys_r_test, _ = \
            fit_feature_descriptor_model(x_train, z_train, x_test, z_test, alpha)

        direction_r = stage4.pearson(group["activation_level"], group["activity"])
        if pd.isna(direction_r):
            continue

        # The minus sign is the activity convention; span rescales [0,1]
        # activity back to log10(MIC uM) if the scaler was supplied.
        span = log10_span if log10_span else 1.0
        mediated = -span * activity_sd * direction_r * weights
        evidence_weight = (abs(direction_r) * max(phys_r_test, 0.0)
                           if not pd.isna(phys_r_test) else 0.0)

        for index, name in enumerate(descriptor_names):
            weight_rows.append({
                "descriptor": name,
                "mediated_dlog10_mic_per_sd": float(mediated[index]),
                "evidence_weight": evidence_weight,
            })

    return pd.DataFrame(weight_rows), activity_sd

# -------------------------------------------------------------------- main ---

def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    log10_span = None
    if args.scaler_file and args.scaler_file.exists():
        with open(args.scaler_file, "rb") as handle:
            scaler = pickle.load(handle)
        log10_span = float(scaler["max"]) - float(scaler["min"])
        print(f"[scale] activity spans {log10_span:.3f} log10(MIC uM) units", flush=True)

    selected = load_selected_features(args.mic_correlated_file, args.min_mic_pcc)
    print(f"[select] {len(selected)} features clear |MIC PCC| >= {args.min_mic_pcc}",
          flush=True)
    if selected.empty:
        raise SystemExit("no features clear the MIC PCC threshold")

    feature_ids = selected["feature_id"].tolist()
    train_val_df = stage5.read_activations_for(args.train_val_file, feature_ids)
    test_label_df = stage5.read_activations_for(args.test_label_file, feature_ids)
    print(f"[load] {len(train_val_df):,} train/val rows, "
          f"{len(test_label_df):,} test rows", flush=True)

    train_mic, test_mic = stage4.load_mic_file(args.mic_file)
    sequences = pd.Index(
        pd.concat([train_val_df["sequence"], test_label_df["sequence"]]).unique())
    descriptors = descriptor_matrix(list(sequences))
    print(f"[descriptors] {descriptors.shape[1]} descriptors over "
          f"{descriptors.shape[0]:,} unique peptides", flush=True)

    weight_df, activity_sd = build_feature_profiles(
        train_val_df, test_label_df, train_mic, test_mic, descriptors,
        args.ridge_alpha, log10_span)
    print(f"[profile] {len(weight_df):,} (feature, descriptor) votes "
          f"(activity SD {activity_sd:.4f})", flush=True)
    if weight_df.empty:
        raise SystemExit("no feature produced a usable descriptor profile")

    weight_df.to_csv(args.output_dir / "feature_descriptor_weights_signed.csv",
                     index=False)
    print(f"[weights] {len(weight_df):,} (feature, descriptor) votes -> "
          f"{args.output_dir}", flush=True)




if __name__ == "__main__":
    main()
