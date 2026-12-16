#!/usr/bin/env python3
"""Surrogate interpretability of SAE features, stratified by MIC dependence.

The stage-4 ensemble score is fit on train+val and scored on test, so there is
no train+val interpretability number to read off directly. This script refits
the same four surrogates (motif k=3/4/5 + standardised Ridge on physicochemical
descriptors, averaged) under three fit/score arrangements:

    ens_test    fit train+val -> score test        reproduces stage 4 exactly
    ens_val     fit train     -> score val         independent held-out replicate
    ens_tv_in   fit train+val -> score train+val   IN-SAMPLE, diagnostic only

and cross-tabulates each against MIC thresholds measured on train+val and on
test. The cell that matters most is selection-on-train+val x scored-on-test:
it is the only combination where feature selection and interpretability
measurement do not share the same activation vector.

Model definitions are imported from the stage-4 pipeline rather than
reimplemented, so the numbers are guaranteed comparable; a reproduction check
against the published ensemble_corr is printed.

Usage:  python3 02_interpretability_by_mic.py [--skip-insample] [--output-dir DIR]

--skip-insample drops ens_tv_in, which scores 9367 sequences per feature and
accounts for roughly 90% of the runtime (~23 min/arm -> ~3 min/arm).
"""

import argparse
import functools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import common

ESMC_DIR = ("/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/regression_gdl/"
            "esm-AxP-GDL/models/esmc_contrastive")
sys.path.insert(0, ESMC_DIR)
import sae_interpretability_pipeline_cluster_sklearn as pipeline  # noqa: E402

THRESHOLDS = [0.30, 0.40, 0.50, 0.60, 0.70]
RIDGE_ALPHA = 10.0
MIN_COUNT = 5

# The pipeline recomputes k-mer sets and physicochemical rows once per feature,
# but sequences repeat across all 1000 features. Caching both is a pure speedup
# with identical results.
pipeline.kmer_set = functools.lru_cache(maxsize=None)(
    lambda sequence, k: frozenset({sequence}) if len(sequence) < k
    else frozenset(sequence[i:i + k] for i in range(len(sequence) - k + 1)))
pipeline.sequence_feature_matrix = common.cached_descriptor_matrix(pipeline)


def ensemble_correlation(fit_df, score_df):
    """Fit the four surrogates on fit_df, score score_df, return Pearson r."""
    truth = score_df["activation_level"].to_numpy(dtype=float)
    if len(fit_df) < 2 or len(score_df) < 2 or np.std(truth) == 0:
        return np.nan

    sequences = score_df["sequence"].tolist()
    predictions = [
        pipeline.score_motif_model(sequences, pipeline.train_motif_model(fit_df, k, MIN_COUNT))
        for k in (3, 4, 5)
    ]
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
    ridge.fit(pipeline.sequence_feature_matrix(fit_df["sequence"]),
              fit_df["activation_level"].to_numpy(dtype=float))
    predictions.append(ridge.predict(pipeline.sequence_feature_matrix(sequences)))

    return pipeline.pearson(np.mean(np.vstack(predictions), axis=0), truth)


def crosstab(merged, selection_column, score_columns):
    """Mean/median of each score column for features above each MIC threshold."""
    rows = []
    defined = merged[merged[selection_column].notna()]
    for t in THRESHOLDS + [None]:
        subset = defined if t is None else defined[defined[selection_column].abs() > t]
        row = {"abs_mic_r": "ALL" if t is None else f">{t:.2f}", "n_features": len(subset)}
        for column, label in score_columns:
            row[f"{label}_mean"] = round(subset[column].mean(), 4) if len(subset) else np.nan
            row[f"{label}_median"] = round(subset[column].median(), 4) if len(subset) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, default=Path("results"))
    p.add_argument("--skip-insample", action="store_true",
                   help="drop the in-sample diagnostic column (much faster)")
    return p.parse_args()


def main():
    args = parse_args()
    mic = common.load_mic()

    score_columns = [("ens_val", "val"), ("ens_test", "test")]
    if not args.skip_insample:
        score_columns.append(("ens_tv_in", "tv_insample"))

    for arm in common.ARMS:
        train_val, test = common.load_activations(arm, mic)
        train_val_groups = dict(tuple(train_val.groupby("feature_id")))
        test_groups = dict(tuple(test.groupby("feature_id")))

        rows = []
        for n, feature_id in enumerate(sorted(train_val_groups), start=1):
            g = train_val_groups[feature_id]
            row = {
                "feature_id": feature_id,
                "ens_test": ensemble_correlation(g, test_groups[feature_id]),
                "ens_val": ensemble_correlation(g[g.split == "train"], g[g.split == "val"]),
            }
            if not args.skip_insample:
                row["ens_tv_in"] = ensemble_correlation(g, g)
            rows.append(row)
            if n % 100 == 0:
                print(f"  {arm}: {n}/{len(train_val_groups)}", flush=True)

        ensemble = pd.DataFrame(rows).set_index("feature_id")

        # MIC dependence per split, recomputed here so this script stands alone
        splits = common.split_frames(train_val, test)
        mic_stats = pd.concat(
            {name: common.per_feature_stats(frame)[["pearson", "active_pct"]]
                   .add_suffix(f"_{name}") for name, frame in splits.items()},
            axis=1)
        mic_stats.columns = mic_stats.columns.droplevel(0)
        merged = ensemble.join(mic_stats)

        out = args.output_dir / arm
        out.mkdir(parents=True, exist_ok=True)
        merged.to_csv(out / "interpretability_by_split.csv")

        print("=" * 96)
        print(arm)
        print("=" * 96)

        published = pd.read_csv(f"{common.arm_dir(arm)}/sae_interpretability_outputs/"
                                "minimal_feature_correlations.csv")
        published["feature_id"] = published.feature_id.astype(str)
        check = merged.join(published.set_index("feature_id")[["ensemble_corr"]]).dropna(
            subset=["ensemble_corr", "ens_test"])
        diff = (check.ens_test - pd.to_numeric(check.ensemble_corr)).abs().max()
        print(f"\nreproduction vs published ensemble_corr: max |diff| = {diff:.2e} (n={len(check)})")

        print("\nensemble score by scoring split, all features")
        print(pd.DataFrame({
            "mean": [merged[c].mean() for c, _ in score_columns],
            "median": [merged[c].median() for c, _ in score_columns],
            "defined": [int(merged[c].notna().sum()) for c, _ in score_columns],
        }, index=[label for _, label in score_columns]).round(4).to_string())

        for selection_column, name in [("pearson_test", "test"),
                                       ("pearson_train+val", "train+val")]:
            table = crosstab(merged, selection_column, score_columns)
            table.to_csv(out / f"interpretability_by_mic_selected_on_{name.replace('+', '_')}.csv",
                         index=False)
            print(f"\nMIC selection on {name.upper()}  x  ensemble scored on each split")
            print(table.to_string(index=False))
        print(f"\nwrote {out}/\n")


if __name__ == "__main__":
    main()
