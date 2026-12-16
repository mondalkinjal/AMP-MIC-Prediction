#!/usr/bin/env python3
"""Where does the MIC probe fail, in SAE-feature coordinates? (held-out only)

Supersedes feature_failure_audit.py, whose 10-fold CV over all 10,415 rows was
invalid: the SAE was trained on partition 1 and early-stopped on partition 2, so
its codes for train rows are in-sample for the dictionary (recon MSE 6.86e-08
train vs 4.19e-06 test, 61x). Pooling train rows into the CV scored the probe on
a representation of unequal quality and returned R2 0.91 against the true
held-out 0.64. See diagnose_split.py.

So: the probe is fit on partition 1 exactly as the pipeline fits it, and every
residual here comes from partitions 2+3 -- rows the dictionary never trained on.
That costs 5x in sample size (2,095 rows, not 10,415) and it is the price of the
numbers meaning what they say. Partition 2 is not perfectly clean either (it
early-stopped the SAE, chose the probe alpha, and selected the stage-3 winner),
so every statistic is recomputed on partition 3 alone as a consistency check and
the agreement is reported.

Two axes, because "the predictor fails here" and "more peptides would help here"
are different claims:

  A. measurably wrong  -- out-of-sample error is elevated on the peptides where
     the feature is active. Mann-Whitney on the residuals rather than a z-test
     on their mean, because squared MIC residuals are heavy-tailed and a normal
     approximation on small active sets overstates significance. Reported as a
     rank-biserial effect size alongside the mean ratio.
       err_*   two-sided elevation of |residual|
       bias_*  signed: is the probe systematically optimistic or pessimistic
               about potency in this region? This is the failure mode new
               measurements correct most directly.

  B. under-determined -- the ridge posterior has not pinned down the feature's
     coefficient. sigma^2 (X'X + aI)^-1 on its diagonal, exact via the dual
     identity (1/a)(I - X'(XX'+aI)^-1 X), on the partition-1 design the probe
     was actually fit to. High here means the labelled set does not yet say what
     the feature does, which is reducible by construction -- unlike axis A,
     which is inflated wherever the labels are censored bounds.

The shortlist is the intersection: wrong, under-determined, and not explained by
censoring. Features high on A but low on B are either label noise or a limit of
the linear head, and new peptides will not move them.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

LOG10_SPAN = 2.3010299956639813 - (-5.107209969647869)
ACTIVE_THRESHOLD = 1e-6


def bh_qvalues(p):
    q = np.full_like(p, np.nan, dtype=float)
    ok = np.isfinite(p)
    n = int(ok.sum())
    if n == 0:
        return q
    idx = np.flatnonzero(ok)[np.argsort(p[ok], kind="stable")]
    q[idx] = np.minimum.accumulate(
        (p[idx] * n / np.arange(1, n + 1))[::-1])[::-1].clip(max=1.0)
    return q


def normal_sf(z):
    from scipy.special import erfc
    return 0.5 * erfc(np.asarray(z, float) / np.sqrt(2.0))


def mannwhitney_z(active, values):
    """Vectorised Mann-Whitney z for every feature at once.

    `active` is (n_rows, n_features) boolean; `values` is (n_rows,). Ranking the
    values once turns the whole test into a single matrix-vector product, and
    the tie correction matters because censored MICs put real mass on exactly
    repeated activity values.
    """
    from scipy.stats import rankdata
    n = len(values)
    R = rankdata(values)
    n1 = active.sum(0).astype(np.float64)
    n2 = n - n1
    R1 = active.T.astype(np.float64) @ R
    U1 = R1 - n1 * (n1 + 1) / 2.0
    _, counts = np.unique(values, return_counts=True)
    tie = float((counts ** 3 - counts).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        sigma = np.sqrt(n1 * n2 / (n * (n - 1.0))
                        * ((n ** 3 - n) / 12.0 - tie / 12.0))
        z = (U1 - n1 * n2 / 2.0) / sigma
        # rank-biserial: +1 = every active row ranks above every inactive one
        rb = 2.0 * U1 / (n1 * n2) - 1.0
    return z, rb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="predictor_failure_outputs")
    ap.add_argument("--interp-dir", default=os.environ.get("INTERP_DIR"))
    ap.add_argument("--dataset", default=os.environ.get("SAE_DATASET"))
    ap.add_argument("--alpha", type=float, default=100.0)
    ap.add_argument("--min-active", type=int, default=20,
                    help="held-out active-set size below which a feature is a "
                         "blind spot rather than a testable failure")
    args = ap.parse_args()

    codes = np.load(f"{args.dir}/codes.npy")
    recon = np.load(f"{args.dir}/recon_err.npy")
    z = np.load(os.environ["ACT_CACHE"], allow_pickle=True)
    partition = z["partition"].astype(int)
    activity = z["activity"].astype(np.float64)
    meta = pd.read_csv(args.dataset)
    n_rows, d_sae = codes.shape

    i_tr = np.flatnonzero(partition == 1)
    i_ho = np.flatnonzero(partition != 1)          # 2 + 3
    i_te = np.flatnonzero(partition == 3)
    print(f"[data] fit on {len(i_tr)} (partition 1); residuals on "
          f"{len(i_ho)} held-out rows ({len(i_te)} of them partition 3)",
          flush=True)

    # ---------------- the probe, fit exactly as the pipeline fits it
    X = codes.astype(np.float64)
    mu = X[i_tr].mean(0, keepdims=True)
    Xc = X - mu
    ymu = activity[i_tr].mean()
    Xtr = Xc[i_tr]
    K = Xtr @ Xtr.T
    K[np.diag_indices_from(K)] += args.alpha
    L = np.linalg.cholesky(K)
    from scipy.linalg import cho_solve
    dual = cho_solve((L, True), activity[i_tr] - ymu)
    coef = Xtr.T @ dual
    pred = Xc @ coef + ymu
    print(f"[probe] val R2 "
          f"{1 - ((activity[partition == 2] - pred[partition == 2]) ** 2).sum() / ((activity[partition == 2] - activity[partition == 2].mean()) ** 2).sum():.4f}"
          f"  test R2 "
          f"{1 - ((activity[i_te] - pred[i_te]) ** 2).sum() / ((activity[i_te] - activity[i_te].mean()) ** 2).sum():.4f}"
          f"   (metrics.json 0.6122 / 0.6391)", flush=True)

    resid = activity - pred        # + = more potent than the probe predicted
    sigma2 = float((resid[i_ho] ** 2).mean())
    print(f"[probe] held-out RMSE {np.sqrt(sigma2):.4f} "
          f"({np.sqrt(sigma2) * LOG10_SPAN:.3f} log10 MIC)", flush=True)

    # ---------------- axis B: coefficient uncertainty on the fitted design
    M = cho_solve((L, True), Xtr)                  # (K+aI)^-1 X, n_tr x d
    edf = float((Xtr * M).sum())
    diag_inv = np.clip((1.0 - (Xtr * M).sum(0)) / args.alpha, 0.0, None)
    del M
    coef_se = np.sqrt(sigma2 * diag_inv)
    act_sd_tr = Xtr.std(0, ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        coef_snr = np.abs(coef) / np.where(coef_se > 0, coef_se, np.nan)
    print(f"[probe] effective dof {edf:.1f} of {len(i_tr)} rows", flush=True)

    # ---------------- axis A: is error elevated where the feature fires?
    act = codes > ACTIVE_THRESHOLD
    out = {"feature_id": np.arange(d_sae)}

    for tag, idx in (("ho", i_ho), ("te", i_te)):
        a = act[idx]
        r = resid[idx]
        n_a = a.sum(0)
        absr = np.abs(r)
        ez, erb = mannwhitney_z(a, absr)
        bz, brb = mannwhitney_z(a, r)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean_abs = np.where(n_a > 0,
                                a.T.astype(np.float64) @ absr
                                / np.maximum(n_a, 1), np.nan)
            mean_bias = np.where(n_a > 0,
                                 a.T.astype(np.float64) @ r
                                 / np.maximum(n_a, 1), np.nan)
        out[f"n_active_{tag}"] = n_a
        out[f"err_z_{tag}"] = ez
        out[f"err_rb_{tag}"] = erb
        out[f"err_ratio_{tag}"] = mean_abs / absr.mean()
        out[f"mae_{tag}_log10_mic"] = mean_abs * LOG10_SPAN
        out[f"bias_z_{tag}"] = bz
        out[f"bias_rb_{tag}"] = brb
        out[f"bias_{tag}_log10_mic"] = mean_bias * LOG10_SPAN

    df = pd.DataFrame(out)
    df["err_p"] = 2.0 * normal_sf(np.abs(df["err_z_ho"].to_numpy()))
    df["bias_p"] = 2.0 * normal_sf(np.abs(df["bias_z_ho"].to_numpy()))
    testable = df["n_active_ho"].to_numpy() >= args.min_active
    for s, d in (("err_p", "err_q"), ("bias_p", "bias_q")):
        df[d] = bh_qvalues(np.where(testable, df[s].to_numpy(), np.nan))
    df["testable"] = testable

    # ---------------- context columns
    df["coef"] = coef
    df["coef_se"] = coef_se
    df["coef_snr"] = coef_snr
    df["effect_log10_mic_per_sd"] = coef * act_sd_tr * LOG10_SPAN
    df["resolvable_mic"] = coef_se * act_sd_tr * LOG10_SPAN
    df["n_active_train"] = act[i_tr].sum(0)
    df["active_pct_all"] = 100.0 * act.sum(0) / n_rows

    # MIC correlation computed on HELD-OUT rows. The pipeline's stage-5/6 gate
    # uses train+val, which is partly in-sample for the dictionary, so this
    # column is the defensible version of the same quantity.
    for tag, idx in (("ho", i_ho), ("trval", np.flatnonzero(partition != 3))):
        Xs = X[idx]
        xc = Xs - Xs.mean(0, keepdims=True)
        yc = activity[idx] - activity[idx].mean()
        with np.errstate(divide="ignore", invalid="ignore"):
            den = np.sqrt((xc ** 2).sum(0) * (yc ** 2).sum())
            df[f"mic_r_{tag}"] = np.where(den > 0, (xc * yc[:, None]).sum(0) / den,
                                          np.nan)
    df["abs_mic_r_ho"] = df["mic_r_ho"].abs()

    censored = (meta["had_inequality"].to_numpy().astype(bool)
                | meta["had_range"].to_numpy().astype(bool))
    obs = meta["n_observations"].to_numpy(dtype=float)
    src = meta["n_sources"].to_numpy(dtype=float)
    for name, v in (("cens_frac", censored.astype(float)),
                    ("mean_n_obs", obs), ("mean_n_sources", src),
                    ("mean_recon_err", recon.astype(float))):
        a = act[i_ho]
        na = a.sum(0)
        with np.errstate(invalid="ignore"):
            df[name] = np.where(na > 0,
                                a.T.astype(np.float64) @ v[i_ho]
                                / np.maximum(na, 1), np.nan)

    if args.interp_dir:
        f = os.path.join(args.interp_dir, "minimal_feature_correlations.csv")
        if os.path.exists(f):
            df = df.merge(pd.read_csv(f)[["feature_id", "ensemble_corr"]],
                          on="feature_id", how="left")

    # ---------------- consistency of axis A between 2+3 and 3 alone
    both = df[df["n_active_te"] >= args.min_active]
    rho = both[["err_z_ho", "err_z_te"]].corr(method="spearman").iloc[0, 1]
    rho_b = both[["bias_z_ho", "bias_z_te"]].corr(method="spearman").iloc[0, 1]

    path = f"{args.dir}/feature_failure_heldout.csv"
    df.sort_values("err_z_ho", ascending=False).to_csv(path, index=False)
    summary = {
        "n_fit": len(i_tr), "n_heldout": len(i_ho), "n_test": len(i_te),
        "alpha": args.alpha, "effective_dof": edf,
        "heldout_rmse": float(np.sqrt(sigma2)),
        "heldout_rmse_log10_mic": float(np.sqrt(sigma2) * LOG10_SPAN),
        "censored_base_rate_heldout": float(censored[i_ho].mean()),
        "min_active": args.min_active,
        "n_testable": int(testable.sum()),
        "n_err_q05": int((df["err_q"] < 0.05).sum()),
        "n_bias_q05": int((df["bias_q"] < 0.05).sum()),
        "spearman_err_z_ho_vs_te": float(rho),
        "spearman_bias_z_ho_vs_te": float(rho_b),
        "coef_sign_established_snr2": int((df["coef_snr"] > 2).sum()),
    }
    with open(f"{args.dir}/heldout_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)

    print("\n" + json.dumps(summary, indent=2))
    print(f"\n[out] {path}")
    print(f"\nagreement between held-out (2+3) and partition 3 alone: "
          f"err_z rho={rho:.3f}  bias_z rho={rho_b:.3f}  "
          f"(n={len(both)} features)")

    cols = ["feature_id", "n_active_ho", "abs_mic_r_ho", "err_ratio_ho",
            "err_rb_ho", "err_q", "bias_ho_log10_mic", "bias_q",
            "cens_frac", "coef_snr", "resolvable_mic"]
    if "ensemble_corr" in df:
        cols.append("ensemble_corr")
    print("\n--- top 25 by elevated held-out error (q<0.05) ---")
    print(df[df["err_q"] < 0.05].head(25)[cols].to_string(index=False))
    print("\n--- top 25 by |systematic bias| (q<0.05) ---")
    b = df[df["bias_q"] < 0.05].copy()
    b["ab"] = b["bias_ho_log10_mic"].abs()
    print(b.sort_values("ab", ascending=False).head(25)[cols].to_string(index=False))


if __name__ == "__main__":
    main()
