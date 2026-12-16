#!/usr/bin/env python3
"""Two-panel PCA figure: ESMC-300M [CLS] embeddings before and after RnC+MLM.

Each panel uses its own PCA basis, so the axis percentages are the share of that
cloud's own variance. They are not comparable across panels.

  OPENBLAS_NUM_THREADS=1 python3 11_pca_two_panel.py
"""
import csv
import os

os.environ.setdefault("MPLBACKEND", "Agg")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from sklearn.decomposition import PCA

BASE = Path("/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/"
            "dataset_analysis/database_scraping/mic_sweeps")
OUT = BASE / "rnc_multi/figures/latent_comparison"

mpl.rcParams.update({"font.family": "serif", "font.size": 9, "figure.dpi": 150,
                     "axes.titlesize": 10, "axes.edgecolor": "#52514e",
                     "axes.linewidth": 0.7, "xtick.labelsize": 8,
                     "ytick.labelsize": 8})

with np.load(OUT / "stock_test_cls.npz", allow_pickle=True) as z:
    before, seqs = z["cls"].astype(np.float64), z["sequence"].astype(str)
with np.load(BASE / "biohub300_sae/activations/cls_activations_biohub300.npz",
             allow_pickle=True) as z:
    m = z["partition"] == 3
    after = z["cls"][m].astype(np.float64)
    assert np.array_equal(z["sequence"][m].astype(str), seqs)

# `activity` in the caches is the min-max SCALED target, not pMIC, so MIC is
# joined from the pipeline output rather than back-transformed.
table = {r["sequence"]: float(r["mic_uM"])
         for r in csv.DictReader(open(BASE.parent / "mic_pipeline/out/per_sequence.csv"))}
mic = np.array([table[s] for s in seqs])

norm = LogNorm(mic.min(), mic.max())
order = np.random.default_rng(42).permutation(len(mic))

fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3), layout="constrained")
for ax, X, title in zip(axes, (before, after),
                        ("Before refinement", "After joint RnC + MLM refinement")):
    p = PCA(n_components=2, svd_solver="full").fit(X)
    Y, pct = p.transform(X), p.explained_variance_ratio_ * 100
    dots = ax.scatter(Y[order, 0], Y[order, 1], c=mic[order], cmap="viridis_r",
                      norm=norm, s=12, alpha=0.85, linewidths=0, rasterized=True)
    ax.set(xlabel=f"PC1 ({pct[0]:.1f}%)", ylabel=f"PC2 ({pct[1]:.1f}%)", title=title)
    ax.margins(0.07)
    ax.spines[["top", "right"]].set_visible(False)
fig.colorbar(dots, ax=axes, label="MIC (µmol/L)", shrink=0.9, pad=0.02)

for ext in ("png", "pdf"):
    fig.savefig(OUT / f"pca_two_panel.{ext}", dpi=300, bbox_inches="tight")
    print("wrote", OUT / f"pca_two_panel.{ext}")
