#!/usr/bin/env python3
"""The only honest test: select on one half, measure on the other.

Both earlier "replication" checks were circular. They selected features using
partitions 2+3 pooled, then reported that the statistic agreed between halves 2
and 3 -- but pooled selection preferentially picks features where the two halves
already agree, so the agreement is an artefact of the protocol. That is the same
mistake as the original 2+3-vs-3 comparison, one level deeper.

validate_shortlist2.py ran the prospective version for bias and it failed badly:
select on half 2 (|z|>2.5, n_active>=20) and the 44 features shrink 69.6% on
half 3, with sign agreement 43.2% and Spearman -0.274. This script runs the same
prospective protocol for error elevation, runs it in both directions (2->3 and
3->2) so the result does not hinge on one arbitrary half, and adds a permuted
control so "how much agreement should we expect from nothing?" is a measured
number rather than an assumption.
"""

import os

import numpy as np
import pandas as pd
from scipy.linalg import cho_solve
from scipy.stats import rankdata, spearmanr

OUT = "predictor_failure_outputs"
LOG10_SPAN = 2.3010299956639813 - (-5.107209969647869)

codes = np.load(f"{OUT}/codes.npy")
z = np.load(os.environ["ACT_CACHE"], allow_pickle=True)
partition = z["partition"].astype(int)
activity = z["activity"].astype(np.float64)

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
absr = np.abs(resid)
halves = {2: np.flatnonzero(partition == 2), 3: np.flatnonzero(partition == 3)}


def stats(idx, values):
    a = act[idx]
    n = a.sum(0)
    with np.errstate(invalid="ignore"):
        m = np.where(n > 0, a.T.astype(np.float64) @ values[idx]
                     / np.maximum(n, 1), np.nan)
    mu, sd = values[idx].mean(), values[idx].std(ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        zz = (m - mu) / (sd / np.sqrt(np.maximum(n, 1)))
    return n, m, zz, mu


def run(quantity, values, zthr=2.5, min_act=20):
    print(f"\n{'=' * 96}\n{quantity}: select on one half at |z|>{zthr}, "
          f"n_active>={min_act}; measure on the other\n{'=' * 96}")
    for a, b in ((2, 3), (3, 2)):
        na, ma, za, mu_a = stats(halves[a], values)
        nb, mb, zb, mu_b = stats(halves[b], values)
        sel = np.flatnonzero((na >= min_act) & (np.abs(za) > zthr) & (nb >= 10))
        if len(sel) < 5:
            print(f"  select on {a} -> test on {b}: only {len(sel)} features")
            continue
        ea = np.abs(ma[sel] - mu_a).mean()
        eb = np.abs(mb[sel] - mu_b).mean()
        sgn = np.mean(np.sign(ma[sel] - mu_a) == np.sign(mb[sel] - mu_b))
        rho = spearmanr(ma[sel], mb[sel]).statistic
        print(f"  select on {a} -> test on {b}:  n={len(sel):3d}  "
              f"Spearman={rho:+.3f}  sign agreement={sgn:.1%}")
        print(f"      mean |deviation|  half {a}: {ea * LOG10_SPAN:.4f}  ->  "
              f"half {b}: {eb * LOG10_SPAN:.4f} log10 MIC   "
              f"(shrinkage {1 - eb / ea:+.1%})")
    # permuted control: shuffle the residuals, keep the activation structure
    rng = np.random.default_rng(0)
    sgns, rhos, shr = [], [], []
    for _ in range(20):
        v = values.copy()
        for h in halves.values():
            v[h] = rng.permutation(v[h])
        na, ma, za, mu_a = stats(halves[2], v)
        nb, mb, zb, mu_b = stats(halves[3], v)
        sel = np.flatnonzero((na >= min_act) & (np.abs(za) > zthr) & (nb >= 10))
        if len(sel) < 5:
            continue
        sgns.append(np.mean(np.sign(ma[sel] - mu_a) == np.sign(mb[sel] - mu_b)))
        rhos.append(spearmanr(ma[sel], mb[sel]).statistic)
        ea = np.abs(ma[sel] - mu_a).mean(); eb = np.abs(mb[sel] - mu_b).mean()
        shr.append(1 - eb / ea)
    if sgns:
        print(f"  permuted control (20 draws, activation structure kept): "
              f"sign agreement {np.mean(sgns):.1%}, Spearman {np.mean(rhos):+.3f}, "
              f"shrinkage {np.mean(shr):+.1%}")
        print("  -- this is what pure noise looks like under the same protocol")


run("SIGNED BIAS", resid.copy())
run("ABSOLUTE ERROR", absr.copy())

# ---- and the reconstruction-error effect, under the same prospective logic.
# It is one hypothesis rather than 7,680, so selection cannot inflate it; the
# test is simply whether a threshold fitted on one half transfers to the other.
print(f"\n{'=' * 96}\nRECONSTRUCTION ERROR: does a cut fitted on one half "
      f"transfer to the other?\n{'=' * 96}")
recon = np.load(f"{OUT}/recon_err.npy")
for a, b in ((2, 3), (3, 2)):
    ia, ib = halves[a], halves[b]
    thr = np.quantile(recon[ia], 0.9)                 # top decile on half a
    for lab, idx in ((f"half {a} (fitted)", ia), (f"half {b} (transferred)", ib)):
        bad = recon[idx] >= thr
        if bad.sum() == 0:
            continue
        print(f"  cut from half {a} @ {thr:.2e} on {lab:22s}: "
              f"{bad.sum():4d} peptides, mean |resid| "
              f"{absr[idx][bad].mean() * LOG10_SPAN:.3f} vs "
              f"{absr[idx][~bad].mean() * LOG10_SPAN:.3f} log10 MIC, "
              f"ratio {absr[idx][bad].mean() / absr[idx][~bad].mean():.2f}x")
    print()
