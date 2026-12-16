#!/usr/bin/env python3
"""Replot saved joint-PCA coordinates with independent panel limits."""
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mic-latent-zoom-mpl")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

out = Path(__file__).resolve().parent / "figures/latent_comparison"
with (out / "test_coordinates.csv").open() as f:
    rows = list(csv.DictReader(f))
meta = json.loads((out / "metadata.json").read_text())
variance = meta["explained_variance_ratio"]
mic = np.array([float(row["MIC_uM"]) for row in rows])
order = np.random.default_rng(42).permutation(len(rows))
plt.rcParams.update({"font.size": 15, "axes.labelsize": 16,
                     "xtick.labelsize": 14, "ytick.labelsize": 14})
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), layout="constrained")
for ax, stage, title in zip(axes, ("before", "after"),
                          ("Before refinement", "After refinement")):
    x = np.array([float(row[f"{stage}_PC1"]) for row in rows])
    y = np.array([float(row[f"{stage}_PC2"]) for row in rows])
    dots = ax.scatter(x[order], y[order], c=mic[order], cmap="viridis_r",
                      norm=LogNorm(vmin=mic.min(), vmax=mic.max()),
                      s=15, alpha=0.85, linewidths=0, rasterized=True)
    ax.margins(0.07)
    ax.set_title(title, fontsize=18)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.spines[["top", "right"]].set_visible(False)
fig.colorbar(dots, ax=axes, label="MIC (µM)", shrink=0.88)
for ext in ("png", "pdf"):
    path = out / f"before_after_joint_pca_zoomed.{ext}"
    fig.savefig(path, dpi=300)
    print(path, flush=True)
plt.close(fig)
