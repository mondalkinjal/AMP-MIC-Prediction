#!/usr/bin/env python3
"""Is the interpretability of MIC-linked features explained by their firing rate?

MIC-linked features fire far more often than the feature population (median
~44% of test sequences above |r|>0.50, vs ~2% overall), and denser features are
mechanically easier for the surrogates to fit -- more nonzero points to regress
on. This script separates the two by comparing MIC-linked features against
non-MIC-linked features *at the same firing rate*, two ways:

  stratified  compare medians within test-active-% bins (uses all features,
              preferred -- common support is thin, so binning beats matching)
  matched     1:1 nearest-neighbour on test-active %, without replacement,
              reported only for pairs within a caliper

Requires 02_interpretability_by_mic.py to have run first.

Usage:  python3 03_activity_matched_control.py [--arm ARM] [--results-dir DIR]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import common

HIGH_THRESHOLDS = [0.30, 0.50]
CONTROL_MAX_R = 0.20        # "clearly not MIC-linked" pool
CALIPER_PP = 5.0            # max activity gap, percentage points, for a trusted pair
ACTIVITY_BINS = [0, 5, 10, 20, 30, 40, 50, 60, 101]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", default="censored_sae")
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    return p.parse_args()


def nearest_neighbour_match(high, control):
    """Greedy 1:1 match on test-active %, largest activity first, no replacement."""
    pool = control.copy()
    pairs = []
    for feature_id, row in high.sort_values("active_pct_test", ascending=False).iterrows():
        if pool.empty:
            break
        j = (pool.active_pct_test - row.active_pct_test).abs().idxmin()
        pairs.append({
            "high_id": feature_id, "high_ens": row.ens_test, "high_act": row.active_pct_test,
            "control_id": j, "control_ens": pool.at[j, "ens_test"],
            "control_act": pool.at[j, "active_pct_test"],
        })
        pool = pool.drop(j)
    pairs = pd.DataFrame(pairs)
    if len(pairs):
        pairs["activity_gap_pp"] = (pairs.high_act - pairs.control_act).abs()
    return pairs


def stratified_table(merged, threshold):
    """Median ensemble score of high vs control features within activity bins."""
    df = merged.copy()
    df["activity_bin"] = pd.cut(df.active_pct_test, ACTIVITY_BINS, right=False)
    df["group"] = np.where(df.pearson_test.abs() > threshold, "high",
                           np.where(df.pearson_test.abs() < CONTROL_MAX_R, "control", "middle"))
    table = (df[df.group.isin(["high", "control"])]
             .groupby(["activity_bin", "group"], observed=True)
             .agg(n=("ens_test", "size"), median=("ens_test", "median"))
             .reset_index()
             .pivot(index="activity_bin", columns="group", values=["n", "median"]))
    table.columns = [f"{group}_{stat}" for stat, group in table.columns]
    for c in ("high_median", "control_median", "high_n", "control_n"):
        if c not in table.columns:
            table[c] = np.nan
    table["delta"] = table.high_median - table.control_median
    return table[["control_n", "high_n", "control_median", "high_median", "delta"]]


def main():
    args = parse_args()
    path = args.results_dir / args.arm / "interpretability_by_split.csv"
    merged = pd.read_csv(path, index_col=0)
    merged.index = merged.index.astype(str)
    merged = merged.dropna(subset=["ens_test", "pearson_test", "active_pct_test"])
    print(f"{args.arm}: {len(merged)} features with ensemble score, MIC r and activity\n")

    for threshold in HIGH_THRESHOLDS:
        high = merged[merged.pearson_test.abs() > threshold]
        control = merged[merged.pearson_test.abs() < CONTROL_MAX_R]
        overall_median = merged.ens_test.median()

        print("=" * 82)
        print(f"HIGH |r_test| > {threshold}  (n={len(high)})   "
              f"CONTROL |r_test| < {CONTROL_MAX_R}  (n={len(control)})")
        print("=" * 82)
        in_range = control[(control.active_pct_test >= high.active_pct_test.min()) &
                           (control.active_pct_test <= high.active_pct_test.max())]
        print(f"  activity: high median {high.active_pct_test.median():.2f}%, "
              f"control median {control.active_pct_test.median():.2f}%")
        print(f"  control features inside the high set's activity range: {len(in_range)}")
        print(f"\n  UNADJUSTED  high median {high.ens_test.median():.4f} vs "
              f"all-feature median {overall_median:.4f}   delta = "
              f"{high.ens_test.median() - overall_median:+.4f}")

        pairs = nearest_neighbour_match(high, control)
        good = pairs[pairs.activity_gap_pp < CALIPER_PP] if len(pairs) else pairs
        print(f"\n  MATCHED     {len(pairs)} pairs, {len(good)} within {CALIPER_PP}pp "
              f"(median gap {pairs.activity_gap_pp.median():.2f}pp)")
        if len(good) >= 2:
            delta = good.high_ens.median() - good.control_ens.median()
            p = wilcoxon(good.high_ens, good.control_ens).pvalue
            print(f"              high {good.high_ens.median():.4f} vs control "
                  f"{good.control_ens.median():.4f}   delta = {delta:+.4f}   "
                  f"paired Wilcoxon p = {p:.2e}")
        if len(pairs) > len(good):
            print(f"              {len(pairs) - len(good)} pairs exceeded the caliper -- "
                  f"thin common support, prefer the stratified estimate below")

        table = stratified_table(merged, threshold)
        print("\n  STRATIFIED by test-active %")
        print(table.round(4).to_string())
        both = table.dropna(subset=["delta"])
        if len(both):
            weighted = np.average(both.delta, weights=both.high_n.fillna(0))
            print(f"\n  within-bin delta: median {both.delta.median():+.4f}, "
                  f"n-weighted mean {weighted:+.4f}  ({len(both)} bins with both groups)")

        out = args.results_dir / args.arm
        table.to_csv(out / f"activity_stratified_r{threshold:.2f}.csv")
        if len(pairs):
            pairs.to_csv(out / f"activity_matched_pairs_r{threshold:.2f}.csv", index=False)
        print()


if __name__ == "__main__":
    main()
