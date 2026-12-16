#!/usr/bin/env python3
"""Where does the MIC probe fail, in SAE-feature coordinates?

The probe in metrics.json is a dual-form ridge from SAE codes to activity, fit
on partition 1 with alpha chosen on partition 2 (alpha=100, val R2 0.6122,
test R2 0.6391). That single R2 says how well the model does on average; it
says nothing about *where* in peptide space the error lives. This script
localises the error onto individual dictionary features, so a next round of MIC
measurements can be aimed at the regions the model is actually worst in.

Method
------
Residuals must be out-of-sample or the answer is a statement about the fit, not
about the model. A probe fit on 8,320 train rows and scored on the 1,048 test
rows leaves too few active peptides per feature to test anything, so the
residuals here come from K-fold cross-validation over all 10,415 labelled
sequences: every residual is from a fold where that peptide was held out, and
the per-feature active sets are ~10x larger than test alone. The same ridge
recipe (dual form, centred, no intercept) and the same alpha the pipeline
selected are used in every fold, so the CV error should land near the reported
held-out R2 -- that agreement is the script's main correctness check.

Then, for every feature, the peptides where it is active (code > 1e-6) form a
subpopulation, and the question is whether the probe's squared error is
elevated there relative to the rest of the data. Two statistics, because they
mean different things:

  err_z     elevation of mean squared error on the active set, as a z-score
            against the null of "this active set is a random n_active draw".
            Large err_z = the model is noisy in this region.
  bias      mean signed residual (actual - predicted) on the active set,
            z-scored the same way. Large |bias_z| = the model is systematically
            wrong in one direction here, which is the failure mode extra
            measurements fix most directly.

Both are one number per feature over ~7.6k features, so p-values get
Benjamini-Hochberg correction and the q-value is what should be read.

Confounders that are reported rather than silently absorbed:
  - censoring. The label set carries had_inequality / had_range; a censored MIC
    is a bound, not a value, so a feature whose active set is enriched for them
    will show inflated residuals for a reason that is about the *labels*, not
    the model's coverage. Column cens_frac, against a base rate.
  - support. A feature active in 6 peptides cannot be shown to be a failure
    region, and it also cannot be shown not to be. Those are listed separately
    as blind spots rather than ranked on a statistic that has no power.
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.environ.get(
    "ESMC_DIR",
    "/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/regression_gdl/"
    "esm-AxP-GDL/models/esmc_contrastive"))

import torch  # noqa: E402
from sae_lens import SAE  # noqa: E402

ACTIVE_THRESHOLD = 1e-6   # analyse_SAE.py's definition of "active"


def load_cache(path):
    z = np.load(path, allow_pickle=True)
    return (z["cls"].astype(np.float32), z["partition"].astype(int),
            z["activity"].astype(np.float64))


@torch.no_grad()
def encode_all(sae, acts, device, batch=512):
    out = []
    for i in range(0, len(acts), batch):
        chunk = torch.from_numpy(acts[i:i + batch]).to(device)
        out.append(sae.encode(chunk).float().cpu())
    return torch.cat(out)


def gram(codes, device, batch=1024):
    """Full uncentred Gram matrix X X^T in float64.

    Every fit below is a dual-form ridge on a subset of rows, and each one needs
    only inner products -- so the 7,680-dim design is touched exactly once here
    instead of once per fold.
    """
    n = codes.shape[0]
    X = codes.to(device).double()
    G = torch.empty((n, n), dtype=torch.float64, device=device)
    for i in range(0, n, batch):
        G[i:i + batch] = X[i:i + batch] @ X.T
    return G


def ridge_fit_predict(G, y, tr_idx, ev_idx, alpha, device):
    """Dual-form ridge from SAE codes to activity, same recipe as
    sae_train_cached.ridge_probe: dual because d_sae (7,680) > n_train, design
    centred on the training mean, no intercept term.

    Centring is done in Gram space rather than on the design. With mu the train
    mean, <x_i - mu, x_j - mu> = G_ij - s_i - s_j + m where s = X mu^T and
    m = mu.mu, and both come straight out of G -- so this is the same estimator
    as the explicit version, not an approximation of it.
    """
    ntr = len(tr_idx)
    s = G[:, tr_idx].sum(1) / ntr                     # x_i . mu, every row
    m = float(G[tr_idx][:, tr_idx].sum()) / (ntr * ntr)   # mu . mu
    K = G[tr_idx][:, tr_idx] - s[tr_idx][:, None] - s[tr_idx][None, :] + m
    K.diagonal().add_(alpha)
    ymu = float(y[tr_idx].mean())
    ytr = torch.as_tensor(y[tr_idx] - ymu, dtype=torch.float64, device=device)
    dual = torch.linalg.solve(K, ytr)
    K_ev = G[ev_idx][:, tr_idx] - s[ev_idx][:, None] - s[tr_idx][None, :] + m
    return (K_ev @ dual).cpu().numpy() + ymu


def r2(y, pred):
    return float(1.0 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def bh_qvalues(p):
    """Benjamini-Hochberg, NaN-safe: NaN p-values come back as NaN."""
    q = np.full_like(p, np.nan, dtype=float)
    ok = np.isfinite(p)
    n = int(ok.sum())
    if n == 0:
        return q
    idx = np.flatnonzero(ok)[np.argsort(p[ok], kind="stable")]
    ranked = p[idx] * n / np.arange(1, n + 1)
    q[idx] = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1.0)
    return q


def normal_sf(z):
    """One-sided upper-tail normal survival function, via erfc."""
    from scipy.special import erfc
    return 0.5 * erfc(np.asarray(z, dtype=float) / np.sqrt(2.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sae-path", default=os.environ.get("SAE_OUTPUT_PATH"))
    ap.add_argument("--dataset", default=os.environ.get("SAE_DATASET"))
    ap.add_argument("--cache", default=os.environ.get("ACT_CACHE"))
    ap.add_argument("--interp-dir", default=os.environ.get("INTERP_DIR"))
    ap.add_argument("--out-dir", default="predictor_failure_outputs")
    ap.add_argument("--alpha", type=float, default=100.0,
                    help="ridge alpha; 100.0 is what the pipeline's val search "
                         "selected for the installed SAE (metrics.json)")
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-active", type=int, default=25,
                    help="active-set size below which a feature is reported as "
                         "a blind spot instead of ranked on err_z/bias_z")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    acts, partition, activity = load_cache(args.cache)
    meta = pd.read_csv(args.dataset)
    assert len(meta) == len(acts), (len(meta), len(acts))
    assert np.allclose(meta["activity"].to_numpy(), activity), \
        "dataset CSV row order does not match the activation cache"

    print(f"[load] {len(acts)} sequences, partitions "
          f"{np.bincount(partition)[1:]} (train/val/test)", flush=True)

    sae = SAE.load_from_disk(path=args.sae_path, device=args.device)
    codes = encode_all(sae, acts, args.device)
    d_sae = codes.shape[1]
    active = (codes > ACTIVE_THRESHOLD).numpy()
    print(f"[sae] d_sae={d_sae}  mean L0={active.sum(1).mean():.1f}  "
          f"dead={int((active.sum(0) == 0).sum())}", flush=True)

    G = gram(codes, args.device)
    print("[gram] done", flush=True)

    # --- reference: the pipeline's own train/val/test probe, to prove the
    # recipe here reproduces metrics.json before any CV number is trusted.
    tr, va, te = partition == 1, partition == 2, partition == 3
    i_tr, i_va, i_te = (torch.from_numpy(np.flatnonzero(tr)),
                        torch.from_numpy(np.flatnonzero(va)),
                        torch.from_numpy(np.flatnonzero(te)))
    pred_va = ridge_fit_predict(G, activity, i_tr, i_va, args.alpha, args.device)
    pred_te = ridge_fit_predict(G, activity, i_tr, i_te, args.alpha, args.device)
    ref = {"alpha": args.alpha,
           "val_r2": r2(activity[va], pred_va),
           "test_r2": r2(activity[te], pred_te)}
    print(f"[probe] reference fit  val R2 {ref['val_r2']:.4f}  "
          f"test R2 {ref['test_r2']:.4f}   (metrics.json: 0.6122 / 0.6391)",
          flush=True)

    # --- out-of-fold residuals over the whole labelled set
    rng = np.random.default_rng(args.seed)
    fold = rng.permutation(len(acts)) % args.folds
    oof = np.full(len(acts), np.nan)
    for k in range(args.folds):
        hold = np.flatnonzero(fold == k)
        keep = np.flatnonzero(fold != k)
        oof[hold] = ridge_fit_predict(
            G, activity, torch.from_numpy(keep), torch.from_numpy(hold),
            args.alpha, args.device)
        print(f"[cv] fold {k + 1}/{args.folds} n_hold={len(hold)}", flush=True)
    del G
    assert np.isfinite(oof).all()
    # `activity` is min-max scaled -log10 MIC/uM over [-5.1072, 2.3010]
    # (scaler_Ecoli_MIC_censored.pkl), so one activity unit is LOG10_SPAN
    # log10 units -- errors are quoted both ways, since a dimensionless 0.06 is
    # unreadable and 0.47 log10 MIC is a factor of 3 in concentration.
    log10_span = 2.3010299956639813 - (-5.107209969647869)
    cv = {"r2_all": r2(activity, oof),
          "r2_test_rows": r2(activity[te], oof[te]),
          "rmse_all": float(np.sqrt(((activity - oof) ** 2).mean()))}
    cv["rmse_log10_mic"] = cv["rmse_all"] * log10_span
    print(f"[cv] {args.folds}-fold out-of-fold R2 {cv['r2_all']:.4f}  "
          f"RMSE {cv['rmse_all']:.4f} ({cv['rmse_log10_mic']:.3f} log10 MIC)  "
          f"(on test rows only R2 {cv['r2_test_rows']:.4f})", flush=True)

    resid = activity - oof          # positive = more potent than predicted
    sq = resid ** 2

    # --- per-feature localisation of the error
    n = len(resid)
    n_act = active.sum(0).astype(np.int64)
    sum_sq = active.T.astype(np.float64) @ sq
    sum_res = active.T.astype(np.float64) @ resid
    with np.errstate(invalid="ignore", divide="ignore"):
        mse_act = np.where(n_act > 0, sum_sq / np.maximum(n_act, 1), np.nan)
        bias_act = np.where(n_act > 0, sum_res / np.maximum(n_act, 1), np.nan)

    # Null: the active set is a size-n_act simple random sample of the rows.
    # The z-scores use the finite-population correction, which matters because
    # some features are active in a third of the data.
    def sample_mean_z(obs, values):
        mu, var = values.mean(), values.var(ddof=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            fpc = np.where(n_act > 1, (n - n_act) / (n - 1.0), np.nan)
            se = np.sqrt(var / np.maximum(n_act, 1) * fpc)
            return (obs - mu) / se
    err_z = sample_mean_z(mse_act, sq)
    bias_z = sample_mean_z(bias_act, resid)

    # activation-weighted bias too: a feature can be active at a trickle in
    # many peptides and strongly in a few, and the strong ones are the region.
    W = codes.numpy()
    wsum = np.zeros(d_sae); wres = np.zeros(d_sae)
    for i in range(0, n, 2048):                # chunked to keep the float64
        blk = W[i:i + 2048].astype(np.float64)  # cast off the peak memory
        wsum += blk.sum(0)
        wres += blk.T @ resid[i:i + 2048]
    with np.errstate(invalid="ignore", divide="ignore"):
        bias_w = np.where(wsum > 0, wres / wsum, np.nan)
        act_sum = np.where(n_act > 0, wsum / np.maximum(n_act, 1), np.nan)

    # MIC relevance, on train+val, exactly as the pipeline gates stages 5/6.
    trval = tr | va
    Xtv = W[trval].astype(np.float64)
    xc = Xtv - Xtv.mean(0, keepdims=True)
    yc = activity[trval] - activity[trval].mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = np.sqrt((xc ** 2).sum(0) * (yc ** 2).sum())
        mic_r = np.where(denom > 0, (xc * yc[:, None]).sum(0) / denom, np.nan)

    censored = (meta["had_inequality"].to_numpy().astype(bool)
                | meta["had_range"].to_numpy().astype(bool))
    with np.errstate(invalid="ignore"):
        cens_frac = np.where(n_act > 0,
                             active.T.astype(np.float64) @ censored
                             / np.maximum(n_act, 1), np.nan)

    out = pd.DataFrame({
        "feature_id": np.arange(d_sae),
        "n_active": n_act,
        "active_pct": 100.0 * n_act / n,
        "n_active_train": active[tr].sum(0),
        "n_active_test": active[te].sum(0),
        "mic_r": mic_r,
        "abs_mic_r": np.abs(mic_r),
        "mse_active": mse_act,
        "err_ratio": mse_act / sq.mean(),
        "err_z": err_z,
        "rmse_active_log10_mic": np.sqrt(mse_act) * log10_span,
        "bias_active": bias_act,
        "bias_log10_mic": bias_act * log10_span,
        "bias_z": bias_z,
        "bias_activation_weighted": bias_w,
        "cens_frac": cens_frac,
        "mean_activation_active": act_sum,
    })
    out["err_p"] = normal_sf(out["err_z"].to_numpy())
    out["bias_p"] = 2.0 * normal_sf(np.abs(out["bias_z"].to_numpy()))
    # Power exists only where the active set is big enough; testing the 5k
    # features that are active in <25 peptides only costs the others power.
    testable = out["n_active"].to_numpy() >= args.min_active
    for src, dst in (("err_p", "err_q"), ("bias_p", "bias_q")):
        p = np.where(testable, out[src].to_numpy(), np.nan)
        out[dst] = bh_qvalues(p)
    out["testable"] = testable

    # explainability of the feature, if stage 04's surrogate ran
    interp = os.path.join(args.interp_dir or "", "minimal_feature_correlations.csv")
    if args.interp_dir and os.path.exists(interp):
        ex = pd.read_csv(interp)[["feature_id", "ensemble_corr"]]
        out = out.merge(ex, on="feature_id", how="left")

    path = os.path.join(args.out_dir, "feature_predictor_failure.csv")
    out.sort_values("err_z", ascending=False).to_csv(path, index=False)
    with open(os.path.join(args.out_dir, "audit_summary.json"), "w") as fh:
        json.dump({"reference_probe": ref, "cross_validation": cv,
                   "folds": args.folds, "alpha": args.alpha,
                   "seed": args.seed, "min_active": args.min_active,
                   "n_sequences": int(n), "d_sae": int(d_sae),
                   "n_testable": int(testable.sum()),
                   "censored_base_rate": float(censored.mean()),
                   "global_mse": float(sq.mean())}, fh, indent=2)

    print(f"\n[out] {path}")
    print(f"[out] {int(testable.sum())} features with n_active >= "
          f"{args.min_active}; censoring base rate "
          f"{censored.mean():.3f}; global out-of-fold MSE {sq.mean():.4f}")
    sig = out[out["err_q"] < 0.05]
    print(f"[out] error-elevated at q<0.05: {len(sig)}")
    print(f"[out] biased at q<0.05: {(out['bias_q'] < 0.05).sum()}")
    cols = ["feature_id", "n_active", "abs_mic_r", "err_ratio", "err_z",
            "err_q", "bias_active", "bias_z", "cens_frac"]
    if "ensemble_corr" in out:
        cols.append("ensemble_corr")
    print("\ntop 20 by err_z:")
    print(sig.head(20)[cols].to_string(index=False))


if __name__ == "__main__":
    main()
