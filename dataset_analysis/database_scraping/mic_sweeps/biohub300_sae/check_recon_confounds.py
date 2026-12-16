#!/usr/bin/env python3
"""Does SAE reconstruction error really predict probe error, or is it length?

diagnose_split.py found |residual| rising monotonically across reconstruction-
error deciles on held-out rows, 0.21 -> 0.62 log10 MIC, Spearman 0.303. Before
that gets used to steer anything, three confounds have to be ruled out, because
each would produce the same correlation for an uninteresting reason:

  length     long peptides are rarer in biohub300, so the encoder and the
             dictionary both see fewer of them. If length drives both the
             reconstruction error and the MIC error, reconstruction error is
             just a length proxy and adds nothing.
  censoring  a censored MIC is a bound, so its residual is large by
             construction. If poorly reconstructed peptides are also more often
             censored, the residual gap is a label artefact.
  extremity  activity near 0 or 1 is harder to predict for a regularised linear
             model that shrinks toward the mean, and extreme peptides may be
             unusual in embedding space too.

Each is tested by partialling it out (Spearman on residualised ranks) and by
stratifying, which is the more honest presentation since these relationships
need not be linear.
"""

import os

import numpy as np
import pandas as pd

OUT = "predictor_failure_outputs"
LOG10_SPAN = 2.3010299956639813 - (-5.107209969647869)

recon = np.load(f"{OUT}/recon_err.npy")
oof = np.load(f"{OUT}/oof_randomcv.npy")
z = np.load(os.environ["ACT_CACHE"], allow_pickle=True)
partition = z["partition"].astype(int)
activity = z["activity"].astype(np.float64)
meta = pd.read_csv(os.environ["SAE_DATASET"])

held = partition != 1
df = pd.DataFrame({
    "recon": recon[held],
    "abs_resid": np.abs(activity - oof)[held],
    "length": meta["sequence"].str.len().to_numpy()[held],
    "censored": (meta["had_inequality"].to_numpy().astype(bool)
                 | meta["had_range"].to_numpy().astype(bool))[held],
    "n_obs": meta["n_observations"].to_numpy(dtype=float)[held],
    "activity": activity[held],
})
df["extremity"] = (df["activity"] - df["activity"].median()).abs()
print(f"held-out rows: {len(df)}")


def sp(a, b):
    return df[[a, b]].corr(method="spearman").iloc[0, 1]


print("\n=== pairwise Spearman")
for a, b in (("recon", "abs_resid"), ("recon", "length"),
             ("length", "abs_resid"), ("recon", "extremity"),
             ("extremity", "abs_resid"), ("recon", "n_obs")):
    print(f"  {a:10s} vs {b:10s}  {sp(a, b):+.3f}")
print(f"  recon      vs censored    "
      f"{df[['recon', 'censored']].astype(float).corr(method='spearman').iloc[0, 1]:+.3f}")


def partial_spearman(x, y, controls):
    """Spearman of x,y after regressing both on the ranks of the controls."""
    R = df[[x, y] + controls].rank()
    C = np.column_stack([np.ones(len(R))] + [R[c].to_numpy() for c in controls])
    res = {}
    for v in (x, y):
        beta, *_ = np.linalg.lstsq(C, R[v].to_numpy(), rcond=None)
        res[v] = R[v].to_numpy() - C @ beta
    return float(np.corrcoef(res[x], res[y])[0, 1])


print("\n=== partial Spearman(recon, |resid|), controlling for:")
for ctrl in ([], ["length"], ["censored"], ["extremity"],
             ["length", "censored"], ["length", "censored", "extremity"]):
    label = ", ".join(ctrl) if ctrl else "nothing"
    print(f"  {label:32s}  {partial_spearman('recon', 'abs_resid', ctrl):+.3f}")

print("\n=== stratified: mean |resid| (log10 MIC) by recon tercile, "
      "within length tercile and censoring")
df["recon_t"] = pd.qcut(df["recon"], 3, labels=["low", "mid", "high"])
df["len_t"] = pd.qcut(df["length"], 3, labels=["short", "mid", "long"],
                      duplicates="drop")
tab = (df.assign(resid_log=df["abs_resid"] * LOG10_SPAN)
       .pivot_table(index=["censored", "len_t"], columns="recon_t",
                    values="resid_log", aggfunc="mean", observed=True))
cnt = (df.pivot_table(index=["censored", "len_t"], columns="recon_t",
                      values="abs_resid", aggfunc="size", observed=True))
print(tab.round(3).to_string())
print("\ncell counts:")
print(cnt.to_string())

print("\n=== how much of the held-out error lives in the worst-reconstructed "
      "peptides?")
for q in (0.05, 0.10, 0.20):
    thr = df["recon"].quantile(1 - q)
    bad = df["recon"] >= thr
    share = (df.loc[bad, "abs_resid"] ** 2).sum() / (df["abs_resid"] ** 2).sum()
    print(f"  worst {q:.0%} by recon error: {bad.sum():4d} peptides, "
          f"{share:.1%} of total squared error, "
          f"mean |resid| {df.loc[bad, 'abs_resid'].mean() * LOG10_SPAN:.3f} "
          f"vs {df.loc[~bad, 'abs_resid'].mean() * LOG10_SPAN:.3f} log10 MIC")
