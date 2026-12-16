#!/usr/bin/env python3
"""PC1 share of variance and its correlation with MIC, for the Figure 3 panels.

Same data and PCA as 11_pca_two_panel.py: the 1,048 test peptides, each panel
on its own PCA basis. Reports PC1's explained variance and the Pearson r of the
PC1 score with log10(MIC / uM). The sign of a PC is arbitrary, so |r| is quoted.

  OPENBLAS_NUM_THREADS=1 python3 17_pca_pc1_mic.py
"""
import csv
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from pathlib import Path

import numpy as np
from scipy.stats import pearsonr
from sklearn.decomposition import PCA

BASE = Path("/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/"
            "dataset_analysis/database_scraping/mic_sweeps")
OUT = BASE / "rnc_multi/figures/latent_comparison"

with np.load(OUT / "stock_test_cls.npz", allow_pickle=True) as z:
    before, seqs = z["cls"].astype(np.float64), z["sequence"].astype(str)
with np.load(BASE / "biohub300_sae/activations/cls_activations_biohub300.npz",
             allow_pickle=True) as z:
    m = z["partition"] == 3
    after = z["cls"][m].astype(np.float64)
    assert np.array_equal(z["sequence"][m].astype(str), seqs)

table = {r["sequence"]: float(r["mic_uM"])
         for r in csv.DictReader(open(BASE.parent / "mic_pipeline/out/per_sequence.csv"))}
log10mic = np.log10([table[s] for s in seqs])

print(f"n = {len(seqs)} test peptides")
for name, X in (("before refinement", before), ("after refinement", after)):
    p = PCA(n_components=2, svd_solver="full").fit(X)
    pc1 = p.transform(X)[:, 0]
    r, pval = pearsonr(pc1, log10mic)
    print(f"{name:>18}: PC1 explains {p.explained_variance_ratio_[0] * 100:.1f}% "
          f"of variance; Pearson r(PC1, log10 MIC) = {r:+.3f} (|r| = {abs(r):.2f}, "
          f"p = {pval:.1e})")
