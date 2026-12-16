#!/usr/bin/env python3
"""The surviving target set, and whether new peptides are the right purchase.

What survived prospective validation (validate_prospective.py):
  - ABSOLUTE ERROR elevation per feature. Spearman +0.62/+0.64 across the two
    independent halves against a permuted floor of ~0, sign agreement 87%/71%
    against 46%. Real, but effects shrink ~50% out of sample.
  - The reconstruction-error screen. A top-decile cut fitted on one half gives a
    1.83-1.94x error ratio on the other, versus 1.91-1.96x in-sample: it
    transfers essentially intact.
  - SIGNED BIAS did not survive and is excluded.

Membership here is a conjunction: a feature qualifies only if its active
peptides show above-baseline error in half 2 AND in half 3, each measured
against that half's own baseline, with support in both. That is not a circular
criterion -- neither half's selection uses the other -- though the effect
magnitudes still need the ~50% shrinkage discount.

The remaining question is what elevated error with no consistent direction
means. Variance, not offset, has two causes that call for opposite purchases:

  under-sampled region  -> new peptides there teach the model something
  unreliable labels     -> new peptides inherit the same noise; what helps is
                           re-assaying, or dropping the region from training

n_observations, n_sources and the censoring fraction separate them, and they are
compared against the held-out base rates rather than read in isolation.
"""

import os

import numpy as np
import pandas as pd
from scipy.linalg import cho_solve
from scipy.stats import rankdata, spearmanr

OUT = "predictor_failure_outputs"
LOG10_SPAN = 2.3010299956639813 - (-5.107209969647869)
pd.set_option("display.width", 250)

codes = np.load(f"{OUT}/codes.npy")
recon = np.load(f"{OUT}/recon_err.npy")
z = np.load(os.environ["ACT_CACHE"], allow_pickle=True)
partition = z["partition"].astype(int)
activity = z["activity"].astype(np.float64)
meta = pd.read_csv(os.environ["SAE_DATASET"])

X = codes.astype(np.float64)
i_tr = np.flatnonzero(partition == 1)
Xc = X - X[i_tr].mean(0, keepdims=True)
Xtr = Xc[i_tr]
K = Xtr @ Xtr.T
K[np.diag_indices_from(K)] += 100.0
L = np.linalg.cholesky(K)
coef = Xtr.T @ cho_solve((L, True), activity[i_tr] - activity[i_tr].mean())
resid = activity - (Xc @ coef + activity[i_tr].mean())
absr = np.abs(resid)
act = codes > 1e-6
i2, i3 = np.flatnonzero(partition == 2), np.flatnonzero(partition == 3)
i_ho = np.flatnonzero(partition != 1)


def mean_by_feature(idx, values):
    a = act[idx]
    n = a.sum(0)
    with np.errstate(invalid="ignore"):
        return n, np.where(n > 0, a.T.astype(np.float64) @ values[idx]
                           / np.maximum(n, 1), np.nan)


n2, e2 = mean_by_feature(i2, absr)
n3, e3 = mean_by_feature(i3, absr)
b2, b3 = absr[i2].mean(), absr[i3].mean()

qualify = (n2 >= 20) & (n3 >= 20) & (e2 > b2) & (e3 > b3)
# require the elevation to be more than marginal in both halves
qualify &= (e2 / b2 > 1.15) & (e3 / b3 > 1.15)
sel = np.flatnonzero(qualify)
print(f"features with >=20 active in both halves: "
      f"{int(((n2 >= 20) & (n3 >= 20)).sum())}")
print(f"of those, error >1.15x baseline in BOTH halves: {len(sel)}")

# how many would qualify by chance under the same conjunction?
rng = np.random.default_rng(0)
null = []
for _ in range(50):
    v = absr.copy()
    v[i2] = rng.permutation(v[i2])
    v[i3] = rng.permutation(v[i3])
    m2, q2 = mean_by_feature(i2, v)
    m3, q3 = mean_by_feature(i3, v)
    null.append(int((((n2 >= 20) & (n3 >= 20))
                     & (q2 / v[i2].mean() > 1.15)
                     & (q3 / v[i3].mean() > 1.15)).sum()))
print(f"expected by chance under permutation: {np.mean(null):.1f} "
      f"+/- {np.std(null):.1f}   -> enrichment "
      f"{len(sel) / max(np.mean(null), 1e-9):.1f}x")

# ---------------- label reliability of the qualifying regions
censored = (meta.had_inequality.to_numpy().astype(bool)
            | meta.had_range.to_numpy().astype(bool))
nobs = meta.n_observations.to_numpy(float)
nsrc = meta.n_sources.to_numpy(float)
length = meta.sequence.str.len().to_numpy(float)

rows = []
for f in sel:
    a = act[i_ho, f]
    rows.append({
        "feature_id": f,
        "n_active_ho": int(a.sum()),
        "err_ratio_h2": e2[f] / b2,
        "err_ratio_h3": e3[f] / b3,
        "err_ratio_mean": (e2[f] / b2 + e3[f] / b3) / 2,
        "cens_frac": censored[i_ho][a].mean(),
        "mean_n_obs": nobs[i_ho][a].mean(),
        "mean_n_sources": nsrc[i_ho][a].mean(),
        "frac_single_source": (nsrc[i_ho][a] == 1).mean(),
        "mean_len": length[i_ho][a].mean(),
        "mean_recon": recon[i_ho][a].mean(),
    })
t = pd.DataFrame(rows).sort_values("err_ratio_mean", ascending=False)

base = {"cens_frac": censored[i_ho].mean(), "mean_n_obs": nobs[i_ho].mean(),
        "mean_n_sources": nsrc[i_ho].mean(),
        "frac_single_source": (nsrc[i_ho] == 1).mean(),
        "mean_len": length[i_ho].mean(), "mean_recon": recon[i_ho].mean()}
print("\n=== held-out base rates for comparison")
for k, v in base.items():
    print(f"  {k:20s} {v:.4g}")

print("\n=== are the qualifying regions label-noise regions or coverage gaps?")
print("  (mean over the qualifying features, vs base rate)")
for k in base:
    m = t[k].mean()
    print(f"  {k:20s} {m:10.4g}   base {base[k]:10.4g}   "
          f"ratio {m / base[k]:.2f}x")
print("\n  correlation of err_ratio_mean with each, across qualifying features:")
for k in ("cens_frac", "mean_n_obs", "mean_n_sources", "frac_single_source",
          "mean_len", "mean_recon"):
    print(f"    {k:20s} Spearman {spearmanr(t.err_ratio_mean, t[k]).statistic:+.3f}")

print("\n=== the target set (top 30 by mean err_ratio; discount effects ~50%)")
print(t.head(30).to_string(index=False))
t.to_csv(f"{OUT}/final_targets.csv", index=False)
print(f"\n[out] {OUT}/final_targets.csv  ({len(t)} features)")

cov = act[np.ix_(i_ho, sel)].any(1)
print(f"\nheld-out peptides touching >=1 target feature: {cov.sum()} / "
      f"{len(cov)} ({cov.mean():.1%})")
print(f"  their mean |resid| {absr[i_ho][cov].mean() * LOG10_SPAN:.3f} vs "
      f"{absr[i_ho][~cov].mean() * LOG10_SPAN:.3f} log10 MIC elsewhere")
print(f"  share of held-out squared error in them: "
      f"{(absr[i_ho][cov] ** 2).sum() / (absr[i_ho] ** 2).sum():.1%}")
