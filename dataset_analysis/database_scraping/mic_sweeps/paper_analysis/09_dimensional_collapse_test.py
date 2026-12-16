#!/usr/bin/env python3
"""Does the 2-D collapse of the refined embeddings actually cost anything?

Four questions:
  Q1 effective dimensionality (participation ratio), stock vs refined
  Q2 does MIC prediction need more than 2 components?
  Q3 are the 7,680 SAE features just functions of the 2-D position?
  Q4 what does the arc actually encode -- potency, or length?
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import csv
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

BASE = Path("/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/"
            "dataset_analysis/database_scraping/mic_sweeps")
STOCK = BASE / "rnc_multi/figures/latent_comparison/stock_test_cls.npz"
CACHE = BASE / "biohub300_sae/activations/cls_activations_biohub300.npz"
CODES = BASE / "biohub300_sae/predictor_failure_outputs/codes.npy"
PER_SEQ = BASE.parent / "mic_pipeline/out/per_sequence.csv"


def participation_ratio(ev):
    """Effective number of dimensions: (sum l)^2 / sum l^2."""
    return ev.sum() ** 2 / np.sum(ev ** 2)


def main():
    with np.load(CACHE, allow_pickle=True) as z:
        cls_all = z["cls"].astype(np.float64)
        seq_all = z["sequence"].astype(str)
        part = z["partition"]
    with np.load(STOCK, allow_pickle=True) as z:
        stock_test = z["cls"].astype(np.float64)

    table = {r["sequence"]: float(r["mic_uM"]) for r in csv.DictReader(open(PER_SEQ))}
    mic_all = np.array([table[s] for s in seq_all])
    y_all = -np.log10(mic_all)                      # pMIC, higher = more potent
    length = np.array([len(s) for s in seq_all], dtype=float)

    tr = part != 3
    te = part == 3

    print("=" * 72)
    print("Q1  EFFECTIVE DIMENSIONALITY (participation ratio of the eigenvalues)")
    print("=" * 72)
    for name, X in (("stock ESMC-300M (test)", stock_test),
                    ("refined RnC+MLM (test)", cls_all[te])):
        p = PCA(n_components=min(200, X.shape[0] - 1), svd_solver="full").fit(X)
        ev = p.explained_variance_
        print(f"  {name:26s} effective dims = {participation_ratio(ev):7.2f}   "
              f"(of {X.shape[1]} nominal)")

    print()
    print("=" * 72)
    print("Q2  DOES MIC PREDICTION NEED MORE THAN 2 COMPONENTS?")
    print("    ridge probe on refined embeddings, fit on train+val, scored on test")
    print("=" * 72)
    pca = PCA(n_components=50, svd_solver="full").fit(cls_all[tr])
    Ztr, Zte = pca.transform(cls_all[tr]), pca.transform(cls_all[te])
    for k in (1, 2, 3, 5, 10, 20, 50):
        m = Ridge(alpha=1.0).fit(Ztr[:, :k], y_all[tr])
        print(f"    first {k:2d} PCs : test R2 = {r2_score(y_all[te], m.predict(Zte[:, :k])):.4f}")
    m = Ridge(alpha=1.0).fit(cls_all[tr], y_all[tr])
    print(f"    all 960 dims: test R2 = {r2_score(y_all[te], m.predict(cls_all[te])):.4f}")

    print()
    print("=" * 72)
    print("Q3  ARE THE SAE FEATURES JUST FUNCTIONS OF THE 2-D POSITION?")
    print("    predicting each SAE feature from the top-2 PCs alone")
    print("=" * 72)
    codes = np.load(CODES, mmap_mode="r")
    Z2_tr, Z2_te = Ztr[:, :2], Zte[:, :2]
    # quadratic basis in the 2 PCs -- the manifold is curved, so a linear fit
    # would understate how well position alone explains a feature
    def basis(Z):
        a, b = Z[:, 0], Z[:, 1]
        return np.column_stack([a, b, a * a, b * b, a * b,
                                a ** 3, b ** 3, a * a * b, a * b * b])
    Btr, Bte = basis(Z2_tr), basis(Z2_te)

    alive = []
    r2s = []
    rng = np.random.default_rng(0)
    cand = rng.choice(codes.shape[1], size=1200, replace=False)
    for j in cand:
        col = np.asarray(codes[:, j], dtype=np.float64)
        if (col > 0).mean() < 0.01:
            continue
        alive.append(j)
        mdl = Ridge(alpha=1.0).fit(Btr, col[tr])
        r2s.append(r2_score(col[te], mdl.predict(Bte)))
    r2s = np.array(r2s)
    print(f"    sampled {len(cand)} features, {len(alive)} active in >=1% of sequences")
    print(f"    R2 of a cubic fit in the 2 PCs, on held-out test activations:")
    print(f"      median {np.median(r2s):.3f}   mean {r2s.mean():.3f}")
    for thr in (0.5, 0.8, 0.9, 0.95):
        print(f"      fraction with R2 > {thr:.2f} : {(r2s > thr).mean() * 100:5.1f}%")

    print()
    print("=" * 72)
    print("Q4  WHAT DOES THE ARC ENCODE?")
    print("=" * 72)
    Zte2 = Zte[:, :2]
    angle = np.arctan2(Zte2[:, 1] - Zte2[:, 1].mean(), Zte2[:, 0] - Zte2[:, 0].mean())
    loglen = np.log(length[te] + 1)
    for nm, v in (("PC1", Zte[:, 0]), ("PC2", Zte[:, 1]), ("arc angle", angle)):
        rp, _ = pearsonr(v, y_all[te]); rl, _ = pearsonr(v, loglen)
        sp, _ = spearmanr(v, y_all[te]); sl, _ = spearmanr(v, loglen)
        print(f"    {nm:10s} vs pMIC     r={rp:+.3f} (rho={sp:+.3f})     "
              f"vs log length  r={rl:+.3f} (rho={sl:+.3f})")
    rpl, _ = pearsonr(y_all[te], loglen)
    print(f"\n    for reference, pMIC vs log length: r = {rpl:+.3f}")
    # partial: does PC1 still track potency once length is removed?
    def resid(a, b):
        return a - np.polyval(np.polyfit(b, a, 1), b)
    rpart, _ = pearsonr(resid(Zte[:, 0], loglen), resid(y_all[te], loglen))
    print(f"    PC1 vs pMIC, both residualised on log length: r = {rpart:+.3f}")


if __name__ == "__main__":
    main()
