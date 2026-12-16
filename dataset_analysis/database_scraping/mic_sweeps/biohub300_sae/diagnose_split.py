#!/usr/bin/env python3
"""Why does 10-fold CV over all rows score 0.91 when the held-out probe is 0.64?

The dataset split is a plain random shuffle (build_dataset.py:237), so partition
3 is statistically exchangeable with partition 1 and the two numbers should
agree. They do not, and the candidate explanation is that the leakage is in the
*representation*, not the labels: the SAE was trained on partition 1 and
early-stopped on partition 2 (sae_train_cached.train_and_score), so its codes
for train rows are in-sample for the dictionary itself. metrics.json reports
train recon MSE 6.86e-08 against test 4.19e-06 -- a 61x gap.

If that is the cause, then:
  - reconstruction error should be ordered train << val < test, and
  - out-of-fold probe R2 should be ordered the same way, because a row whose
    embedding the dictionary reconstructs almost exactly has a code vector that
    retains nearly all of the encoder's MIC information, while a poorly
    reconstructed row has a lossy one.

Both are checked here. If they line up, any per-feature error statistic pooled
over train rows is measuring SAE overfitting as much as probe failure, and the
residual audit has to be restricted to rows the dictionary never saw.
"""

import json
import os

import numpy as np
import pandas as pd

OUT = "predictor_failure_outputs"
ALPHA = 100.0
LOG10_SPAN = 2.3010299956639813 - (-5.107209969647869)

codes = np.load(f"{OUT}/codes.npy")
recon = np.load(f"{OUT}/recon_err.npy")
z = np.load(os.environ["ACT_CACHE"], allow_pickle=True)
partition = z["partition"].astype(int)
activity = z["activity"].astype(np.float64)
n, d_sae = codes.shape

print("=== SAE reconstruction error by partition (the dictionary's own fit)")
for p, name in ((1, "train"), (2, "val  "), (3, "test ")):
    m = partition == p
    print(f"  {name}  n={m.sum():5d}  recon MSE {recon[m].mean():.3e}  "
          f"median {np.median(recon[m]):.3e}")
print(f"  test/train ratio of means: "
      f"{recon[partition == 3].mean() / recon[partition == 1].mean():.1f}x")

# ---- ridge in Gram space, same estimator as the pipeline probe
X = codes.astype(np.float64)
G = X @ X.T


def fit_predict(tr, ev, alpha=ALPHA):
    ntr = len(tr)
    s = G[:, tr].sum(1) / ntr
    m = G[np.ix_(tr, tr)].sum() / (ntr * ntr)
    K = G[np.ix_(tr, tr)] - s[tr][:, None] - s[tr][None, :] + m
    K[np.diag_indices_from(K)] += alpha
    ymu = activity[tr].mean()
    dual = np.linalg.solve(K, activity[tr] - ymu)
    K_ev = G[np.ix_(ev, tr)] - s[ev][:, None] - s[tr][None, :] + m
    return K_ev @ dual + ymu


def r2(y, p):
    return float(1.0 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


i_tr = np.flatnonzero(partition == 1)
i_va = np.flatnonzero(partition == 2)
i_te = np.flatnonzero(partition == 3)
print("\n=== reference probe (fit partition 1), reproduces metrics.json")
print(f"  val  R2 {r2(activity[i_va], fit_predict(i_tr, i_va)):.4f}   (0.6122)")
print(f"  test R2 {r2(activity[i_te], fit_predict(i_tr, i_te)):.4f}   (0.6391)")

# ---- 10-fold CV over everything, then split the SAME oof vector by partition
rng = np.random.default_rng(42)
fold = rng.permutation(n) % 10
oof = np.full(n, np.nan)
for k in range(10):
    hold = np.flatnonzero(fold == k)
    keep = np.flatnonzero(fold != k)
    oof[hold] = fit_predict(keep, hold)

print("\n=== the same 10-fold out-of-fold predictions, scored by partition")
print(f"  all rows   R2 {r2(activity, oof):.4f}")
for p, name in ((1, "train"), (2, "val  "), (3, "test ")):
    m = partition == p
    rmse = np.sqrt(((activity[m] - oof[m]) ** 2).mean())
    print(f"  {name}      R2 {r2(activity[m], oof[m]):.4f}  "
          f"RMSE {rmse:.4f} ({rmse * LOG10_SPAN:.3f} log10 MIC)")

# ---- does reconstruction quality predict probe accuracy row by row?
resid = np.abs(activity - oof)
held = partition != 1
print("\n=== |oof residual| by reconstruction-error decile, held-out rows only")
dec = pd.qcut(recon[held], 10, labels=False, duplicates="drop")
tab = pd.DataFrame({"decile": dec, "recon": recon[held],
                    "abs_resid": resid[held]}).groupby("decile").agg(
    n=("recon", "size"), recon_mse=("recon", "mean"),
    abs_resid=("abs_resid", "mean"))
tab["abs_resid_log10_mic"] = tab["abs_resid"] * LOG10_SPAN
print(tab.to_string())
r_sp = pd.Series(recon[held]).corr(pd.Series(resid[held]), method="spearman")
print(f"  Spearman(recon err, |resid|) on held-out rows: {r_sp:.3f}")

with open(f"{OUT}/split_diagnosis.json", "w") as fh:
    json.dump({
        "recon_mse_by_partition": {
            name: float(recon[partition == p].mean())
            for p, name in ((1, "train"), (2, "val"), (3, "test"))},
        "cv_r2_by_partition": {
            name: r2(activity[partition == p], oof[partition == p])
            for p, name in ((1, "train"), (2, "val"), (3, "test"))},
        "cv_r2_all": r2(activity, oof),
        "spearman_recon_vs_absresid_heldout": float(r_sp),
    }, fh, indent=2)
np.save(f"{OUT}/oof_randomcv.npy", oof)
print(f"\n[out] {OUT}/split_diagnosis.json")
