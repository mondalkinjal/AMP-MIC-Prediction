"""Shared loading and per-feature statistics for the SAE / MIC analyses.

The stage-3 outputs (`feature_activation_*_cont.csv`) store one row per
(feature, sequence) pair for the top-1000 features, including rows where the
feature does not fire. Activations are min-max normalised per feature against
its own train+val range, which is an affine transform and therefore leaves
Pearson and all rank statistics unchanged.

Partition semantics, which matter for interpreting every number downstream:

    partition 1  "train"  8320 seqs   RnC gradient updates ran on these
    partition 2  "val"    1047 seqs   val loss / checkpoint selection only
    partition 3  "test"   1048 seqs   never seen by the RnC trainer

So partition 1 is in-sample for the encoder and its MIC correlations are
inflated. Report partition 3, and use partition 2 as an independent replicate.
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = ("/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/"
        "dataset_analysis/database_scraping")
MIC_CSV = f"{ROOT}/mic_pipeline/out/Ecoli_MIC_censored.csv"
ARMS = ("censored_sae", "baseline_sae")


def arm_dir(arm):
    return f"{ROOT}/mic_sweeps/{arm}"


def load_mic():
    """Sequence -> MIC activity, with partition labels."""
    mic = pd.read_csv(MIC_CSV)[["sequence", "activity", "partition"]]
    mic["sequence"] = mic.sequence.astype(str)
    return mic


def load_activations(arm, mic=None):
    """Return (train_val, test) activation frames joined to MIC activity.

    train_val carries a `split` column with values "train" / "val".
    """
    mic = load_mic() if mic is None else mic
    d = f"{arm_dir(arm)}/outputs"
    tv = pd.read_csv(f"{d}/feature_activation_train_val_cont.csv")
    te = pd.read_csv(f"{d}/feature_activation_test_labels_cont.csv")
    for f in (tv, te):
        f["feature_id"] = f.feature_id.astype(str)
        f["sequence"] = f.sequence.astype(str)
    tv = tv.merge(mic[mic.partition.isin([1, 2])][["sequence", "activity"]],
                  on="sequence", how="inner")
    te = te.merge(mic[mic.partition == 3][["sequence", "activity"]],
                  on="sequence", how="inner")
    return tv, te


def load_explanations(arm):
    """Stage-4 explanation table with numeric columns coerced."""
    p = (f"{arm_dir(arm)}/sae_interpretability_outputs/"
         "sae_feature_explanations_with_components_and_trainval_activity.csv")
    e = pd.read_csv(p)
    e["feature_id"] = e.feature_id.astype(str)
    for c in ("ensemble_corr", "motif_k3_corr", "motif_k4_corr", "motif_k5_corr",
              "physicochemical_corr", "mic_to_sae_test_pcc"):
        if c in e.columns:
            e[c] = pd.to_numeric(e[c], errors="coerce")
    for c in ("trainval_active_percentage", "test_active_percentage"):
        if c in e.columns:
            e[c.replace("_percentage", "_pct")] = pd.to_numeric(
                e[c].astype(str).str.rstrip("%"), errors="coerce")
    return e


def per_feature_stats(df):
    """Firing rate and MIC dependence for each feature in `df`.

    Returns NaN correlations for features that never fire (zero variance), which
    is why counts fall below 1000 on the smaller splits.
    """
    out = {}
    for fid, g in df.groupby("feature_id", observed=True):
        a = g.activation_level.to_numpy(float)
        m = g.activity.to_numpy(float)
        n_active = int((a > 0).sum())
        if n_active == 0 or a.std() == 0:
            out[fid] = (len(a), n_active, 100 * n_active / len(a), np.nan, np.nan)
        else:
            out[fid] = (len(a), n_active, 100 * n_active / len(a),
                        float(np.corrcoef(m, a)[0, 1]),
                        float(spearmanr(m, a).statistic))
    return pd.DataFrame.from_dict(
        out, orient="index",
        columns=["n", "n_active", "active_pct", "pearson", "spearman"])


def cached_descriptor_matrix(pipeline_module):
    """Drop-in replacement for `pipeline.sequence_feature_matrix` that caches.

    The stage-4 pipeline recomputes the 37 descriptors for every sequence of
    every feature, but the same ~10k sequences recur across all 1000 features.
    Caching by sequence gives identical output roughly an order of magnitude
    faster. Install with:

        pipeline.sequence_feature_matrix = common.cached_descriptor_matrix(pipeline)
    """
    cache = {}

    def matrix(sequences):
        sequences = list(sequences)
        for s in sequences:
            if s not in cache:
                cache[s] = pipeline_module.sequence_feature_row(s)
        return pd.DataFrame([cache[s] for s in sequences])

    return matrix


def split_frames(train_val, test):
    """Named views used by every script: the four scoring splits."""
    return {
        "train": train_val[train_val.split == "train"],
        "val": train_val[train_val.split == "val"],
        "train+val": train_val,
        "test": test,
    }
