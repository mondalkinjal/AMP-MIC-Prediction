#!/usr/bin/env python3
"""How good could the probe possibly get? The label noise floor.

Everything so far has asked where the model's 0.486 log10 MIC held-out error
lives. This asks a prior question that decides whether the whole acquisition
plan is worth funding: how much of that 0.486 is the labels rather than the
model. If measured MICs for the same peptide disagree by a comparable amount,
then the probe is already near the ceiling its training labels permit, and extra
measurements of the same kind cannot move held-out RMSE much -- no matter which
features or peptides they target.

measurements.csv keeps the 35,323 individual MIC records behind the 10,415
aggregated labels, so the disagreement is directly measurable. For each sequence
with repeated exact measurements, the within-sequence spread of log10 MIC is the
assay-plus-source noise. Ecoli_MIC_censored.csv's label is a weighted geometric
mean over n_observations records (build_dataset.py), so the noise carried by a
label is roughly that spread divided by sqrt(n) -- and n is 1 for most rows.

Two decompositions, because they imply different fixes:
  within one source_db   replicate / assay variability -> repeat measurements fix
  across source_db       inter-lab variability -> only protocol control fixes

Both are reported against the 2-fold dilution grid MIC assays are read on, since
0.301 log10 is one dilution step and no method resolves below it.
"""

import os

import numpy as np
import pandas as pd

SPAN = 2.3010299956639813 + 5.107209969647869
M = "/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_pipeline/out/measurements.csv"

m = pd.read_csv(M)
print(f"raw measurements: {len(m)}  sequences: {m.sequence.nunique()}")
print(f"censor values: {m.censor.value_counts().to_dict()}")

ex = m[m.censor == "exact"].copy()
ex["log10"] = np.log10(ex.mic_uM)
print(f"exact measurements: {len(ex)}  over {ex.sequence.nunique()} sequences")

g = ex.groupby("sequence")["log10"]
rep = g.agg(n="size", sd="std", rng=lambda v: v.max() - v.min())
multi = rep[rep.n >= 2]
print(f"\nsequences with >=2 exact measurements: {len(multi)}")
print(f"  median within-sequence SD   {multi.sd.median():.3f} log10 MIC")
print(f"  mean   within-sequence SD   {multi.sd.mean():.3f}")
print(f"  median within-sequence range {multi.rng.median():.3f}")

# pooled SD, which is the right estimator: weight by degrees of freedom
dof = (multi.n - 1).sum()
pooled = np.sqrt(((multi.n - 1) * multi.sd ** 2).sum() / dof)
print(f"  POOLED within-sequence SD   {pooled:.3f} log10 MIC  "
      f"({dof} dof)  = {10 ** pooled:.2f}x in concentration")
print(f"  one 2-fold dilution step is 0.301 log10")

# within vs across source
def pooled_sd(frame, by):
    gg = frame.groupby(by)["log10"].agg(n="size", sd="std")
    gg = gg[gg.n >= 2]
    d = (gg.n - 1).sum()
    return np.sqrt(((gg.n - 1) * gg.sd ** 2).sum() / d), int(d), len(gg)

within, d1, k1 = pooled_sd(ex, ["sequence", "source_db"])
print(f"\n  within one source_db:  pooled SD {within:.3f} log10 MIC "
      f"({d1} dof, {k1} groups)")
# across-source component: variance of source means within a sequence
sm = ex.groupby(["sequence", "source_db"])["log10"].mean().reset_index()
acr, d2, k2 = pooled_sd(sm.rename(columns={"log10": "log10"}), ["sequence"])
print(f"  across source_db means: pooled SD {acr:.3f} log10 MIC "
      f"({d2} dof, {k2} sequences)")

# ---- what that implies for the labels actually used
ds = pd.read_csv(os.environ["SAE_DATASET"])
z = np.load(os.environ["ACT_CACHE"], allow_pickle=True)
part = z["partition"].astype(int)
ho = part != 1
nobs = ds.n_observations.to_numpy(float)
print(f"\nheld-out n_observations: median {np.median(nobs[ho]):.0f}  "
      f"mean {nobs[ho].mean():.2f}  frac with n=1 {(nobs[ho] == 1).mean():.1%}")

# label noise = pooled / sqrt(n) for exact labels; censored rows carry a bound,
# whose error is not captured by this at all, so they are excluded here.
cens = (ds.had_inequality.to_numpy().astype(bool)
        | ds.had_range.to_numpy().astype(bool))
use = ho & ~cens
label_sd = pooled / np.sqrt(np.maximum(nobs[use], 1))
rms_label = float(np.sqrt((label_sd ** 2).mean()))
print(f"\nimplied label noise on held-out UNCENSORED rows (n={use.sum()}):")
print(f"  RMS label SD {rms_label:.3f} log10 MIC")
print(f"  observed probe RMSE on those rows: 0.480 log10 MIC "
      f"(from the censoring split)")
resid_model = np.sqrt(max(0.480 ** 2 - rms_label ** 2, 0.0))
print(f"  => implied TRUE model error  sqrt(0.480^2 - {rms_label:.3f}^2) = "
      f"{resid_model:.3f} log10 MIC")
print(f"  => label noise is {rms_label ** 2 / 0.480 ** 2:.1%} of held-out MSE")
print(f"\n  best achievable RMSE if the model were perfect: {rms_label:.3f}")
print(f"  best achievable R2 in that case: "
      f"{1 - rms_label ** 2 / (0.108 * SPAN) ** 2:.3f}  "
      f"(held-out activity SD is 0.108 scaled = {0.108 * SPAN:.3f} log10 MIC)")
