#!/usr/bin/env python3
"""Corrections to validate_shortlist.py.

(a) It tested the wrong statistic for the error-selected group: for both groups
    it correlated *bias* across halves, so the error-elevated features were
    never checked on the quantity they were selected for. Error elevation is
    tested here with |residual| across the independent halves.

(b) Its redundancy check found the shortlist is NOT redundant (1 pair above
    rho 0.7, none above 0.9), which contradicts the guess that shortlisted
    features were duplicates of each other. That guess came from five features
    reporting identical k4 motif weights. Both things can be true -- the motif
    surrogate can report the same top k-mers for genuinely distinct features if
    a few high-activation sequences dominate every fit -- so the motif overlap
    is checked directly against activation overlap here.

(c) The four features that looked like near-duplicates by their statistics
    (5254/631/5840/5472) were filtered out of the shortlist by the censoring
    cut, so they were never in the redundancy test. Checked explicitly.
"""

import os

import numpy as np
import pandas as pd
from scipy.linalg import cho_solve
from scipy.stats import rankdata, spearmanr

OUT = "predictor_failure_outputs"
LOG10_SPAN = 2.3010299956639813 - (-5.107209969647869)
pd.set_option("display.width", 220)

codes = np.load(f"{OUT}/codes.npy")
z = np.load(os.environ["ACT_CACHE"], allow_pickle=True)
partition = z["partition"].astype(int)
activity = z["activity"].astype(np.float64)
df = pd.read_csv(f"{OUT}/feature_failure_heldout.csv")

X = codes.astype(np.float64)
i_tr = np.flatnonzero(partition == 1)
Xc = X - X[i_tr].mean(0, keepdims=True)
Xtr = Xc[i_tr]
K = Xtr @ Xtr.T
K[np.diag_indices_from(K)] += 100.0
L = np.linalg.cholesky(K)
coef = Xtr.T @ cho_solve((L, True), activity[i_tr] - activity[i_tr].mean())
resid = activity - (Xc @ coef + activity[i_tr].mean())
act = codes > 1e-6
i2, i3 = np.flatnonzero(partition == 2), np.flatnonzero(partition == 3)


def per_feature(idx, values):
    a = act[idx]
    n = a.sum(0)
    with np.errstate(invalid="ignore"):
        return n, np.where(n > 0, a.T.astype(np.float64) @ values[idx]
                           / np.maximum(n, 1), np.nan)


absr = np.abs(resid)
n2, err2 = per_feature(i2, absr)
n3, err3 = per_feature(i3, absr)
_, bias2 = per_feature(i2, resid)
_, bias3 = per_feature(i3, resid)
base2, base3 = absr[i2].mean(), absr[i3].mean()

print("=" * 100)
print("(a) ERROR-ELEVATED group, tested on ERROR across independent halves")
print("=" * 100)
sel = df.loc[(df.err_q < 0.05) & (df.err_rb_ho > 0), "feature_id"].to_numpy()
ok = sel[(n2[sel] >= 10) & (n3[sel] >= 10)]
rho = spearmanr(err2[ok], err3[ok]).statistic
# does each half independently show error ABOVE its own baseline?
up2 = err2[ok] > base2
up3 = err3[ok] > base3
print(f"  n={len(ok)}   Spearman(|resid| half2, half3) = {rho:+.3f}")
print(f"  elevated above own-half baseline: half2 {up2.mean():.1%}, "
      f"half3 {up3.mean():.1%}, BOTH {np.mean(up2 & up3):.1%} "
      f"(chance if independent ~{up2.mean() * up3.mean():.1%})")
print(f"  mean err_ratio: half2 {(err2[ok] / base2).mean():.3f}  "
      f"half3 {(err3[ok] / base3).mean():.3f}  "
      f"reported on 2+3 {df.set_index('feature_id').loc[ok, 'err_ratio_ho'].mean():.3f}")
print("  -- if the reported ratio is much above both halves, the effect size is "
       "inflated by selection")

print("\n" + "=" * 100)
print("(b) BIAS group, magnitude shrinkage across halves (the replication that "
      "matters for acquisition)")
print("=" * 100)
selb = df.loc[df.bias_q < 0.05, "feature_id"].to_numpy()
okb = selb[(n2[selb] >= 10) & (n3[selb] >= 10)]
rep = df.set_index("feature_id").loc[okb, "bias_ho_log10_mic"].to_numpy()
print(f"  n={len(okb)}  Spearman={spearmanr(bias2[okb], bias3[okb]).statistic:+.3f}"
      f"  sign agreement={np.mean(np.sign(bias2[okb]) == np.sign(bias3[okb])):.1%}")
for lab, v in (("reported (2+3)", np.abs(rep)),
               ("half 2 alone", np.abs(bias2[okb]) * LOG10_SPAN),
               ("half 3 alone", np.abs(bias3[okb]) * LOG10_SPAN)):
    print(f"    mean |bias| {lab:16s} {v.mean():.4f} log10 MIC   "
          f"max {v.max():.4f}")
# the honest per-feature estimate is the average of the two halves, which is
# what 2+3 already is; the test is whether a feature selected on 2+3 predicts
# its own value out of sample. Split: select on half 2, evaluate on half 3.
from scipy.stats import norm
a2 = act[i2]
n_a2 = a2.sum(0)
sd2 = absr[i2].std(ddof=1)
with np.errstate(invalid="ignore", divide="ignore"):
    z2 = (bias2 - resid[i2].mean()) / (resid[i2].std(ddof=1) / np.sqrt(n_a2))
cand = np.flatnonzero((n_a2 >= 20) & (np.abs(z2) > 2.5))
print(f"\n  select on HALF 2 only (|z|>2.5, n_active>=20): {len(cand)} features")
if len(cand) > 5:
    okc = cand[n3[cand] >= 10]
    print(f"    of those with support in half 3 (n={len(okc)}): "
          f"sign agreement {np.mean(np.sign(bias2[okc]) == np.sign(bias3[okc])):.1%}, "
          f"Spearman {spearmanr(bias2[okc], bias3[okc]).statistic:+.3f}")
    print(f"    mean |bias| half2 {np.abs(bias2[okc]).mean() * LOG10_SPAN:.4f} "
          f"-> half3 {np.abs(bias3[okc]).mean() * LOG10_SPAN:.4f} log10 MIC "
          f"(shrinkage {1 - np.abs(bias3[okc]).mean() / np.abs(bias2[okc]).mean():.1%})")

print("\n" + "=" * 100)
print("(c) Are 5254 / 631 / 5840 / 5472 actually the same region?")
print("=" * 100)
grp = [5254, 631, 5840, 5472, 552, 823, 1263, 1311]
A = codes[:, grp]
R = np.apply_along_axis(rankdata, 0, A)
R = (R - R.mean(0)) / R.std(0)
C = (R.T @ R) / len(R)
print(pd.DataFrame(C, index=grp, columns=grp).round(3).to_string())
print("\njaccard of active sets:")
J = np.zeros((len(grp), len(grp)))
Aa = act[:, grp]
for i in range(len(grp)):
    for j in range(len(grp)):
        J[i, j] = (Aa[:, i] & Aa[:, j]).sum() / max((Aa[:, i] | Aa[:, j]).sum(), 1)
print(pd.DataFrame(J, index=grp, columns=grp).round(3).to_string())

print("\n" + "=" * 100)
print("(d) do features sharing k4 motifs share active peptides?")
print("=" * 100)
motif_grp = [2826, 2380, 5093, 7205, 1297]
Am = act[:, motif_grp]
Jm = np.zeros((5, 5))
for i in range(5):
    for j in range(5):
        Jm[i, j] = (Am[:, i] & Am[:, j]).sum() / max((Am[:, i] | Am[:, j]).sum(), 1)
print("jaccard of active sets for the five features reporting identical k4 "
      "motifs:")
print(pd.DataFrame(Jm, index=motif_grp, columns=motif_grp).round(3).to_string())
