#!/usr/bin/env python3
"""Two checks the shortlist has to survive before any peptide is ordered.

1. INDEPENDENT split-half stability. feature_failure_heldout.py reported
   Spearman 0.83 between statistics on partitions 2+3 and on partition 3 alone,
   and called that agreement. It is not: partition 3 is a subset of 2+3, so the
   two share half their rows and the correlation is inflated by construction.
   The honest test is partition 2 against partition 3, which share nothing. If
   an effect does not reproduce across that split it is noise, however small its
   q-value -- and with effect sizes this large at n_active ~ 21-40, winner's
   curse is the default expectation, not a remote risk.

2. FEATURE REDUNDANCY. The shortlist contains suspicious near-duplicates:
   features 5254 / 631 / 5840 / 5472 all sit at n_active ~ 1400, err_ratio
   ~ 1.05, |MIC r| ~ 0.669, ensemble_corr ~ 0.656. And five separate shortlisted
   features (2826, 2380, 5093, 7205, 1297) report the SAME six k4 motifs
   (IKTI/KTIA/AIDL/KIKT/TLIC/IDLA), several at identical weights of +0.70 --
   which is what a surrogate fit dominated by a single sequence looks like.
   If the dictionary encodes one chemical region across many features, they are
   not independent acquisition targets and the shortlist length is a fiction.
   Correlating the shortlisted features' activations and clustering says how
   many distinct regions are really there.
"""

import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

OUT = "predictor_failure_outputs"
LOG10_SPAN = 2.3010299956639813 - (-5.107209969647869)
pd.set_option("display.width", 220)

codes = np.load(f"{OUT}/codes.npy")
z = np.load(os.environ["ACT_CACHE"], allow_pickle=True)
partition = z["partition"].astype(int)
activity = z["activity"].astype(np.float64)
df = pd.read_csv(f"{OUT}/feature_failure_heldout.csv")

# ---- rebuild the probe residuals (fit on partition 1, alpha 100)
X = codes.astype(np.float64)
i_tr = np.flatnonzero(partition == 1)
mu = X[i_tr].mean(0, keepdims=True)
Xc = X - mu
Xtr = Xc[i_tr]
K = Xtr @ Xtr.T
K[np.diag_indices_from(K)] += 100.0
from scipy.linalg import cho_solve
L = np.linalg.cholesky(K)
coef = Xtr.T @ cho_solve((L, True), activity[i_tr] - activity[i_tr].mean())
resid = activity - (Xc @ coef + activity[i_tr].mean())
act = codes > 1e-6

i2, i3 = np.flatnonzero(partition == 2), np.flatnonzero(partition == 3)


def per_feature(idx, values):
    a = act[idx]
    n = a.sum(0)
    with np.errstate(invalid="ignore"):
        m = np.where(n > 0, a.T.astype(np.float64) @ values[idx]
                     / np.maximum(n, 1), np.nan)
    return n, m


n2, bias2 = per_feature(i2, resid)
n3, bias3 = per_feature(i3, resid)
_, err2 = per_feature(i2, np.abs(resid))
_, err3 = per_feature(i3, np.abs(resid))

print("=" * 100)
print("1. INDEPENDENT split-half: partition 2 (n=1047) vs partition 3 (n=1048)")
print("=" * 100)
for label, lo in (("all features with >=20 active in BOTH halves", 20),
                  ("features with >=50 active in both", 50),
                  ("features with >=100 active in both", 100)):
    ok = (n2 >= lo) & (n3 >= lo)
    rb = spearmanr(bias2[ok], bias3[ok]).statistic
    re = spearmanr(err2[ok], err3[ok]).statistic
    print(f"  {label:45s} n={ok.sum():5d}  "
          f"bias rho={rb:+.3f}  |resid| rho={re:+.3f}")

print("\n  -- and specifically for the features the audit called significant:")
for name, mask in (("bias q<0.05", df.bias_q < 0.05),
                   ("err q<0.05 & err_rb>0", (df.err_q < 0.05) & (df.err_rb_ho > 0))):
    sel = df.loc[mask, "feature_id"].to_numpy()
    ok = sel[(n2[sel] >= 10) & (n3[sel] >= 10)]
    if len(ok) < 5:
        print(f"  {name:24s} too few with support in both halves ({len(ok)})")
        continue
    rb = spearmanr(bias2[ok], bias3[ok]).statistic
    # sign agreement is the blunt version of the same question
    agree = np.mean(np.sign(bias2[ok]) == np.sign(bias3[ok]))
    print(f"  {name:24s} n={len(ok):3d}  bias rho={rb:+.3f}  "
          f"sign agreement={agree:.1%} (chance 50%)")
    print(f"    mean |bias| half2 {np.abs(bias2[ok]).mean() * LOG10_SPAN:.3f}  "
          f"half3 {np.abs(bias3[ok]).mean() * LOG10_SPAN:.3f} log10 MIC")

# shrinkage: how much of the reported effect survives out of sample?
sel = df.loc[df.bias_q < 0.05, "feature_id"].to_numpy()
ok = sel[(n2[sel] >= 10) & (n3[sel] >= 10)]
b_all = df.set_index("feature_id").loc[ok, "bias_ho_log10_mic"].to_numpy()
print(f"\n  reported bias (on 2+3) vs bias on partition 3 alone for those "
      f"features:\n    mean reported {np.abs(b_all).mean():.3f} -> "
      f"mean on half 3 {np.abs(bias3[ok]).mean() * LOG10_SPAN:.3f} log10 MIC")

print("\n" + "=" * 100)
print("2. FEATURE REDUNDANCY among shortlisted features")
print("=" * 100)
short = pd.read_csv(f"{OUT}/shortlist_features.csv")
sf = short.feature_id.to_numpy()
A = codes[:, sf]
# Spearman on activations across all 10,415 peptides
R = np.apply_along_axis(rankdata, 0, A)
R = (R - R.mean(0)) / R.std(0)
C = (R.T @ R) / len(R)
np.fill_diagonal(C, 0.0)
print(f"shortlisted features: {len(sf)}")
print(f"pairs with |Spearman| > 0.7: {int((np.abs(C) > 0.7).sum() // 2)}")
print(f"pairs with |Spearman| > 0.9: {int((np.abs(C) > 0.9).sum() // 2)}")

# greedy grouping at 0.7
unassigned = set(range(len(sf)))
groups = []
order = np.argsort(-np.abs(C).sum(1))
for i in order:
    if i not in unassigned:
        continue
    g = [i] + [j for j in np.flatnonzero(np.abs(C[i]) > 0.7) if j in unassigned]
    g = sorted(set(g) & unassigned)
    unassigned -= set(g)
    groups.append(g)
print(f"\ndistinct groups at |rho|>0.7: {len(groups)} "
      f"(from {len(sf)} nominal features)")
for g in sorted(groups, key=len, reverse=True)[:12]:
    ids = sf[g]
    print(f"  group of {len(g):2d}: features {list(ids[:8])}"
          f"{' ...' if len(ids) > 8 else ''}")
    if len(g) > 1:
        sub = short.set_index("feature_id").loc[ids]
        print(f"      n_active_ho {sub.n_active_ho.min()}-{sub.n_active_ho.max()}"
              f"  bias {sub.bias_ho_log10_mic.min():+.3f}.."
              f"{sub.bias_ho_log10_mic.max():+.3f} log10 MIC")

pd.DataFrame({"feature_id": sf,
              "group": [next(k for k, g in enumerate(groups) if i in g)
                        for i in range(len(sf))]}).to_csv(
    f"{OUT}/shortlist_groups.csv", index=False)
print(f"\n[out] {OUT}/shortlist_groups.csv")
