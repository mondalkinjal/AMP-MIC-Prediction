#!/usr/bin/env python3
"""MIC <-> SAE feature dependence, computed separately on each partition.

Produces, per arm:
  mic_dependence_per_feature.csv   firing rate + Pearson + Spearman on each split
  mic_dependence_thresholds.csv    feature counts above |r| thresholds, per split

Two things this is designed to show:

1. Selection stability. `analyse_SAE.save_most_frequently_active_feature_files`
   ranks features by firing count pooled over partitions 1+2+3, so the held-out
   test split participates in choosing which features are analysed. This is an
   unsupervised leak (no MIC labels involved). The rank correlation against a
   train+val-only ranking quantifies how much it matters.

2. In-sample inflation. Partition 1 received RnC gradient updates, partitions 2
   and 3 did not. Comparing the three columns separates memorisation from real
   held-out signal; partitions 2 and 3 are near-identical in size, so any gap
   between them and partition 1 is not a sample-size effect.

Usage:  python3 01_mic_dependence.py [--output-dir DIR]
"""

import argparse
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

import common

THRESHOLDS = [0.30, 0.40, 0.50, 0.60, 0.70]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, default=Path("results"))
    return p.parse_args()


def selection_stability(stats):
    """Rank features by pooled firing count vs train+val only.

    Only the already-selected 1000 features are visible here; features outside
    the current top-1000 cannot be assessed without re-running stage 2.
    """
    pooled = stats.n_active_train + stats.n_active_val + stats.n_active_test
    trainval = stats.n_active_train + stats.n_active_val
    r_pooled = pooled.rank(ascending=False, method="first")
    r_tv = trainval.rank(ascending=False, method="first")
    shift = (r_pooled - r_tv).abs()
    return {
        "rank_spearman": round(spearmanr(r_pooled, r_tv).statistic, 6),
        "features_moving_over_50_ranks": int(shift.gt(50).sum()),
        "max_rank_shift": int(shift.max()),
    }


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    mic = common.load_mic()

    for arm in common.ARMS:
        train_val, test = common.load_activations(arm, mic)
        splits = common.split_frames(train_val, test)

        parts = {}
        for name, frame in splits.items():
            s = common.per_feature_stats(frame)
            s.columns = [f"{c}_{name}" for c in s.columns]
            parts[name] = s
        stats = pd.concat(parts.values(), axis=1)
        stats.index.name = "feature_id"

        out = args.output_dir / arm
        out.mkdir(parents=True, exist_ok=True)
        stats.to_csv(out / "mic_dependence_per_feature.csv")

        rows = []
        for t in THRESHOLDS:
            row = {"abs_pearson_threshold": f">{t:.2f}"}
            for name in splits:
                row[f"n_{name}"] = int((stats[f"pearson_{name}"].abs() > t).sum())
            rows.append(row)
        counts = pd.DataFrame(rows)
        counts.to_csv(out / "mic_dependence_thresholds.csv", index=False)

        print("=" * 78)
        print(arm)
        print("=" * 78)
        print("\nfiring rate and defined correlations by split")
        print(pd.DataFrame({
            "n_sequences": [stats[f"n_{k}"].iloc[0] for k in splits],
            "median_active_pct": [round(stats[f"active_pct_{k}"].median(), 3) for k in splits],
            "features_never_firing": [int((stats[f"n_active_{k}"] == 0).sum()) for k in splits],
        }, index=list(splits)).to_string())

        print("\nselection: pooled(1+2+3) vs train+val(1+2) firing-count ranking")
        for k, v in selection_stability(stats).items():
            print(f"  {k:32s} {v}")

        print("\nfeature counts above |Pearson| threshold, per split")
        print(counts.to_string(index=False))
        print(f"\nwrote {out}/\n")


if __name__ == "__main__":
    main()
