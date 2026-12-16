#!/usr/bin/env python3
"""Physicochemical Ridge weights per SAE feature, added to the explanation file.

The stage-4 surrogate fits StandardScaler -> Ridge(alpha=10) on 37 sequence
descriptors (log length, mean hydropathy, helix/sheet hydrophobic moment, net
charge per residue, 12 residue-group fractions, 20 amino-acid fractions) to
predict each feature's activation. Its coefficients say *which properties* the
feature responds to; only the resulting correlation was being reported.

Because the Ridge sits behind a StandardScaler, the coefficients are
standardised -- change in activation per one standard deviation of the
descriptor -- so they are comparable across descriptors and across features.
Sign is direction: positive means more of that property drives the feature up.

Outputs, per arm, into the arm's existing sae_interpretability_outputs/:
  sae_feature_explanations_with_physicochemical_weights.csv
      the stage-4 explanation table plus a `physicochemical_top_weights` column
  physicochemical_feature_weights.csv
      long form, one row per (feature, descriptor), all 37 weights
  physicochemical_weight_summary.csv
      which descriptors dominate, overall and among MIC-linked features

The pipeline itself has been patched to emit the same two former files natively,
so this script only exists to backfill results that were produced before that
change. It refits only the Ridge -- not the motif models -- so it is fast.

Usage:  python3 04_physicochemical_weights.py [--top-n 6] [--mic-threshold 0.50]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import common

ESMC_DIR = ("/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/regression_gdl/"
            "esm-AxP-GDL/models/esmc_contrastive")
sys.path.insert(0, ESMC_DIR)
import sae_interpretability_pipeline_cluster_sklearn as pipeline  # noqa: E402

pipeline.sequence_feature_matrix = common.cached_descriptor_matrix(pipeline)

RIDGE_ALPHA = 10.0


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--top-n", type=int, default=6,
                   help="descriptors listed in the explanation column")
    p.add_argument("--mic-threshold", type=float, default=0.50,
                   help="|MIC r| defining the MIC-linked subset in the summary")
    p.add_argument("--ridge-alpha", type=float, default=RIDGE_ALPHA)
    return p.parse_args()


def weights_per_feature(train_val, ridge_alpha):
    """Fit the descriptor Ridge per feature on train+val, exactly as stage 4 does."""
    records = []
    groups = dict(tuple(train_val.groupby("feature_id")))
    for n, feature_id in enumerate(sorted(groups), start=1):
        g = groups[feature_id]
        if len(g) < 2 or g.activation_level.std() == 0:
            continue
        model, names = pipeline.fit_physicochemical_model(g, ridge_alpha)
        for name, weight in pipeline.physicochemical_weights(model, names):
            records.append({"feature_id": feature_id, "descriptor": name,
                            "standardised_weight": weight})
        if n % 200 == 0:
            print(f"  {n}/{len(groups)} features", flush=True)
    return pd.DataFrame(records)


def summarise(long_weights, explanations, mic_threshold):
    """Which descriptors carry the most weight, overall and for MIC-linked features."""
    w = long_weights.copy()
    w["abs_weight"] = w.standardised_weight.abs()

    mic_linked = set(explanations.loc[
        explanations.mic_to_sae_test_pcc.abs() > mic_threshold, "feature_id"])
    w["mic_linked"] = w.feature_id.isin(mic_linked)

    def block(subset, label):
        if subset.empty:
            return pd.DataFrame()
        top_per_feature = subset.loc[subset.groupby("feature_id").abs_weight.idxmax()]
        agg = subset.groupby("descriptor").agg(
            mean_abs_weight=("abs_weight", "mean"),
            mean_signed_weight=("standardised_weight", "mean"),
        )
        agg["times_top_descriptor"] = top_per_feature.descriptor.value_counts()
        agg["times_top_descriptor"] = agg.times_top_descriptor.fillna(0).astype(int)
        agg["subset"] = label
        agg["n_features"] = subset.feature_id.nunique()
        return agg.sort_values("mean_abs_weight", ascending=False).reset_index()

    return pd.concat([
        block(w, "all_features"),
        block(w[w.mic_linked], f"mic_linked_abs_r_gt_{mic_threshold:.2f}"),
    ], ignore_index=True)


def main():
    args = parse_args()
    mic = common.load_mic()

    for arm in common.ARMS:
        print("=" * 84)
        print(arm)
        print("=" * 84)
        train_val, _ = common.load_activations(arm, mic)
        long_weights = weights_per_feature(train_val, args.ridge_alpha)

        top_text = (long_weights.groupby("feature_id")
                    .apply(lambda g: pipeline.physicochemical_weight_text(
                        list(zip(g.descriptor, g.standardised_weight)), args.top_n),
                        include_groups=False)
                    .rename("physicochemical_top_weights"))

        explanations = common.load_explanations(arm)
        # load_explanations adds numeric twins of the "12.34%" columns for its own
        # use; drop them so the published file keeps stage 4's original schema.
        explanations = explanations.drop(columns=["trainval_active_pct", "test_active_pct"],
                                         errors="ignore")
        merged = explanations.merge(top_text, left_on="feature_id",
                                    right_index=True, how="left")

        out = Path(common.arm_dir(arm)) / "sae_interpretability_outputs"
        merged.to_csv(out / "sae_feature_explanations_with_physicochemical_weights.csv",
                      index=False)
        long_weights.to_csv(out / "physicochemical_feature_weights.csv", index=False)
        summary = summarise(long_weights, explanations, args.mic_threshold)
        summary.to_csv(out / "physicochemical_weight_summary.csv", index=False)

        print(f"\n  features with weights: {long_weights.feature_id.nunique()}, "
              f"descriptors: {long_weights.descriptor.nunique()}")
        for label in summary.subset.unique():
            block = summary[summary.subset == label].head(8)
            print(f"\n  top descriptors by mean |weight| -- {label} "
                  f"(n={block.n_features.iloc[0]} features)")
            print(block[["descriptor", "mean_abs_weight", "mean_signed_weight",
                         "times_top_descriptor"]].round(4).to_string(index=False))
        print(f"\n  wrote {out}/\n")


if __name__ == "__main__":
    main()
