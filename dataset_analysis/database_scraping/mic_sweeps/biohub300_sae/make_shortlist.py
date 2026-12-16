#!/usr/bin/env python3
"""Turn the held-out audit into an acquisition shortlist, with the chemistry.

Fixes a presentation bug in feature_failure_heldout.py: its two printed tables
applied .head(25) to the unsorted frame, so they listed the first 25 features by
id among the significant ones, not the strongest. The CSV on disk was sorted
correctly; only the console tables were wrong.

Also splits the significant set by direction, which the two-sided q-value hides.
A feature whose active peptides are predicted *better* than average is not a
failure region -- and a large share of the significant features are exactly
that. Only err_rb > 0 means "the probe is worse where this feature fires".

Each shortlisted feature is joined to its motif/physchem explanation so the row
says what chemistry to go looking for, and to ensemble_corr so it is visible
whether that explanation can be trusted for design.
"""

import os

import numpy as np
import pandas as pd

OUT = "predictor_failure_outputs"
pd.set_option("display.width", 250)

df = pd.read_csv(f"{OUT}/feature_failure_heldout.csv")
interp = os.path.join(os.environ["INTERP_DIR"],
                      "sae_feature_explanations_with_components_and_trainval_activity.csv")
ex = pd.read_csv(interp)[["feature_id", "k4_high_motifs", "k5_high_motifs",
                          "physicochemical_max_weight_descriptor"]]
df = df.merge(ex, on="feature_id", how="left")

print(f"testable features (n_active_ho >= 20): {int(df.testable.sum())}")
print(f"significant on error   (q<0.05): {(df.err_q < 0.05).sum()}")
print(f"  of which error ELEVATED where active (err_rb>0): "
      f"{((df.err_q < 0.05) & (df.err_rb_ho > 0)).sum()}")
print(f"  of which error REDUCED where active (err_rb<0): "
      f"{((df.err_q < 0.05) & (df.err_rb_ho < 0)).sum()}")
print(f"significant on bias    (q<0.05): {(df.bias_q < 0.05).sum()}")
print(f"\ncoefficient sign established (|coef|/se > 2): "
      f"{(df.coef_snr > 2).sum()} of 7680")
print("coef_snr percentiles over testable features: "
      + ", ".join(f"p{p}={np.nanpercentile(df.loc[df.testable, 'coef_snr'], p):.3f}"
                  for p in (50, 90, 99)))

short = ["feature_id", "n_active_ho", "err_ratio_ho", "err_rb_ho", "err_q",
         "bias_ho_log10_mic", "bias_q", "cens_frac", "abs_mic_r_ho",
         "ensemble_corr", "coef_snr"]

print("\n" + "=" * 110)
print("A. ERROR ELEVATED where the feature fires  (q<0.05, err_rb>0)")
print("=" * 110)
a = df[(df.err_q < 0.05) & (df.err_rb_ho > 0)].sort_values(
    "err_ratio_ho", ascending=False)
print(a[short].to_string(index=False))

print("\n" + "=" * 110)
print("B. SYSTEMATIC BIAS  (q<0.05), by |bias|, log10 MIC; + = more potent "
      "than predicted")
print("=" * 110)
b = df[df.bias_q < 0.05].copy()
b["abs_bias"] = b.bias_ho_log10_mic.abs()
b = b.sort_values("abs_bias", ascending=False)
print(b[short].head(30).to_string(index=False))

# ---- the acquisition shortlist: wrong, in a direction, and not censoring-driven
cens_base = 0.3117
cand = df[((df.err_q < 0.05) & (df.err_rb_ho > 0)) | (df.bias_q < 0.05)].copy()
cand["abs_bias"] = cand.bias_ho_log10_mic.abs()
clean = cand[cand.cens_frac <= cens_base * 1.15]
print("\n" + "=" * 110)
print(f"C. SHORTLIST: significant, and censoring fraction at or below the "
      f"{cens_base:.3f} base rate (+15%)")
print(f"   {len(cand)} significant -> {len(clean)} survive the censoring filter")
print("=" * 110)
cl = clean.sort_values("abs_bias", ascending=False)
cols = short + ["k4_high_motifs", "physicochemical_max_weight_descriptor"]
with pd.option_context("display.max_colwidth", 44):
    print(cl[cols].head(25).to_string(index=False))

cl.to_csv(f"{OUT}/shortlist_features.csv", index=False)
print(f"\n[out] {OUT}/shortlist_features.csv  ({len(cl)} features)")

# ---- how much of the held-out error do these regions actually cover?
codes = np.load(f"{OUT}/codes.npy")
z = np.load(os.environ["ACT_CACHE"], allow_pickle=True)
partition = z["partition"].astype(int)
ho = partition != 1
act = (codes[ho] > 1e-6)
sel = cl.feature_id.to_numpy()
covered = act[:, sel].any(1)
print(f"\nheld-out peptides touching at least one shortlisted feature: "
      f"{covered.sum()} / {len(covered)} ({covered.mean():.1%})")
print("  -- a shortlist that covers nearly every peptide is not localising "
      "anything; one that covers very few cannot move the global error.")
