#!/usr/bin/env python3
"""Which SAE features is the MIC probe under-determined in?

Companion to feature_failure_audit.py, and it answers a different question.
That script asks where the probe is *wrong today*, by localising out-of-fold
residuals onto features. Residuals are the obvious target for a next round of
measurements, but they conflate two things that should not share a ranking:

  reducible error    the probe has too little data in that region to have
                     pinned down what the feature does. More peptides fix this.
  irreducible error  the labels there are bounds (censored MIC) or disagree
                     between sources. More peptides of the same kind do not fix
                     this; they buy noise at assay prices.

Chasing the second is the standard way a residual-driven acquisition loop wastes
its budget. So this script computes the quantity that is reducible by
construction: the posterior uncertainty of each feature's ridge coefficient.

For ridge at the pipeline's alpha, the coefficient posterior covariance is
sigma^2 (X'X + alpha I)^-1, so feature j's coefficient standard error is
sigma * sqrt([(X'X + alpha I)^-1]_jj). d_sae = 7,680 makes the primal inverse
awkward, so it comes out of the dual identity

    (X'X + aI)^-1 = (1/a) [ I - X' (XX' + aI)^-1 X ]

which needs one n x n solve against the d columns of X. Exact, not sampled.

Two rankings fall out, and they are the two halves of the answer:

  coef_se        how poorly resolved the feature's effect on MIC is. High se
                 means few peptides in the labelled set activate it, or they
                 activate it weakly, or it is collinear with other features
                 that are also active there -- all three are "the data does not
                 yet say what this feature does".
  resolvable_mic how much that ignorance could matter, = coef_se scaled by the
                 activation spread the feature actually shows, in log10 MIC.
                 A badly resolved coefficient on a feature that barely varies
                 cannot move a prediction; this is the one to rank on.

  coef_snr       |coef| / coef_se. Below ~2 the sign of the effect is not
                 established, which is the honest statement about most of the
                 dictionary and worth knowing before any feature is called
                 potency-driving.

Read alongside the residual audit: a feature that is high on *both* is a region
where the probe is measurably wrong and the wrongness is the kind more data
fixes. That intersection is the acquisition shortlist.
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

ACTIVE_THRESHOLD = 1e-6
LOG10_SPAN = 2.3010299956639813 - (-5.107209969647869)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sae-path", default=os.environ.get("SAE_OUTPUT_PATH"))
    ap.add_argument("--dataset", default=os.environ.get("SAE_DATASET"))
    ap.add_argument("--cache", default=os.environ.get("ACT_CACHE"))
    ap.add_argument("--out-dir", default="predictor_failure_outputs")
    ap.add_argument("--alpha", type=float, default=100.0)
    ap.add_argument("--fit-on", default="trainval",
                    choices=["train", "trainval", "all"],
                    help="which rows the probe is considered fit on; the "
                         "coefficient uncertainty is a property of that design")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    z = np.load(args.cache, allow_pickle=True)
    acts = z["cls"].astype(np.float32)
    partition = z["partition"].astype(int)
    activity = z["activity"].astype(np.float64)

    sae = SAE.load_from_disk(path=args.sae_path, device=args.device)
    with torch.no_grad():
        codes = torch.cat([
            sae.encode(torch.from_numpy(acts[i:i + 512]).to(args.device)
                       ).float().cpu()
            for i in range(0, len(acts), 512)])
    d_sae = codes.shape[1]

    mask = {"train": partition == 1,
            "trainval": (partition == 1) | (partition == 2),
            "all": np.ones(len(acts), bool)}[args.fit_on]
    print(f"[fit] {args.fit_on}: n={int(mask.sum())} d_sae={d_sae}", flush=True)

    X = codes.numpy()[mask].astype(np.float64)
    y = activity[mask]
    mu = X.mean(0, keepdims=True)
    Xc = X - mu                      # the probe centres the design
    ymu = y.mean()
    yc = y - ymu
    n = Xc.shape[0]
    a = args.alpha

    Xt = torch.from_numpy(Xc).to(args.device)
    K = Xt @ Xt.T
    K.diagonal().add_(a)
    L = torch.linalg.cholesky(K)

    # coefficients, dual form (same estimator as the pipeline probe)
    dual = torch.cholesky_solve(
        torch.from_numpy(yc).to(args.device).unsqueeze(1).double(), L)
    coef = (Xt.T @ dual).squeeze(1).cpu().numpy()
    pred = (Xt @ torch.from_numpy(coef).to(args.device)).cpu().numpy() + ymu
    resid_in = y - pred
    # in-sample residuals are optimistic; the error scale sigma comes from the
    # held-out CV in the companion script if it has run, else from a corrected
    # in-sample estimate with the ridge effective degrees of freedom.
    M = torch.cholesky_solve(Xt, L)               # (K+aI)^-1 X, n x d
    edf = float((Xt * M).sum().item())            # trace of the hat matrix
    sigma2 = float((resid_in ** 2).sum() / max(n - edf, 1.0))
    summary_path = os.path.join(args.out_dir, "audit_summary.json")
    if os.path.exists(summary_path):
        with open(summary_path) as fh:
            cvs = json.load(fh).get("cross_validation", {})
        if "rmse_all" in cvs:
            sigma2 = cvs["rmse_all"] ** 2
            print(f"[sigma] using held-out CV RMSE {cvs['rmse_all']:.5f}",
                  flush=True)
    print(f"[fit] effective dof {edf:.1f}  sigma {np.sqrt(sigma2):.5f} "
          f"({np.sqrt(sigma2) * LOG10_SPAN:.3f} log10 MIC)", flush=True)

    # diag (X'X + aI)^-1 = (1/a)(1 - diag(X' (XX'+aI)^-1 X))
    diag_inv = ((1.0 - (Xt * M).sum(0)) / a).cpu().numpy()
    del M, K, L, Xt
    diag_inv = np.clip(diag_inv, 0.0, None)       # guard float64 round-off
    coef_se = np.sqrt(sigma2 * diag_inv)

    # what that uncertainty is worth: scale by the activation spread the
    # feature actually shows across the labelled set
    act_sd = Xc.std(0, ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        coef_snr = np.abs(coef) / np.where(coef_se > 0, coef_se, np.nan)

    Wfull = codes.numpy()
    act = Wfull > ACTIVE_THRESHOLD
    n_act_fit = act[mask].sum(0)

    out = pd.DataFrame({
        "feature_id": np.arange(d_sae),
        "n_active_fit": n_act_fit,
        "active_pct_fit": 100.0 * n_act_fit / n,
        "activation_sd": act_sd,
        "coef": coef,
        "coef_se": coef_se,
        "coef_snr": coef_snr,
        # a one-sd swing in this feature moves the prediction by this much
        # log10 MIC, and is uncertain by this much
        "effect_log10_mic_per_sd": coef * act_sd * LOG10_SPAN,
        "resolvable_mic": coef_se * act_sd * LOG10_SPAN,
    })
    out["resolvable_rank"] = out["resolvable_mic"].rank(ascending=False)
    path = os.path.join(args.out_dir, "feature_probe_uncertainty.csv")
    out.sort_values("resolvable_mic", ascending=False).to_csv(path, index=False)

    print(f"\n[out] {path}")
    alive = out[out["n_active_fit"] > 0]
    print(f"[out] alive in fit set: {len(alive)} / {d_sae}")
    print(f"[out] coefficient sign established (snr>2): "
          f"{int((alive['coef_snr'] > 2).sum())}  "
          f"({100 * (alive['coef_snr'] > 2).mean():.1f}% of alive)")
    print("\ntop 20 by resolvable_mic (most to gain from new peptides):")
    cols = ["feature_id", "n_active_fit", "active_pct_fit", "coef",
            "coef_se", "coef_snr", "effect_log10_mic_per_sd", "resolvable_mic"]
    print(alive.sort_values("resolvable_mic", ascending=False)
          .head(20)[cols].to_string(index=False))


if __name__ == "__main__":
    main()
