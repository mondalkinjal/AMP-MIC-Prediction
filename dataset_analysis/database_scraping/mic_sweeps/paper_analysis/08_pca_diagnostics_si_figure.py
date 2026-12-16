#!/usr/bin/env python3
"""SI figure: PCA variance coverage and MIC alignment, stock vs refined ESMC-300M.

Answers the two advisor questions on Figure 3:
  Cardone -- are PC1/PC2 meaningful in both panels? any normalization?
  Klauda  -- what is the coverage of the PCAs to the data? add SI plots.

Panels
  (a) cumulative explained variance vs number of components, both embedding sets
  (b) |Pearson r| between each PC and log10(MIC), each set on its OWN basis
  (c) stock embeddings, own basis, coloured by MIC
  (d) refined embeddings, own basis, coloured by MIC
"""
import os

os.environ.setdefault("MPLBACKEND", "Agg")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from scipy.stats import pearsonr
from sklearn.decomposition import PCA

BASE = Path("/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/"
            "dataset_analysis/database_scraping/mic_sweeps")
STOCK = BASE / "rnc_multi/figures/latent_comparison/stock_test_cls.npz"
REFINED = BASE / "biohub300_sae/activations/cls_activations_biohub300.npz"
PER_SEQ = BASE.parent / "mic_pipeline/out/per_sequence.csv"
OUT = BASE / "rnc_multi/figures/latent_comparison"

# Categorical slots 1 and 2 of the validated reference palette (light mode).
C_STOCK, C_REFINED = "#2a78d6", "#eb6834"
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#d8d7d2"
N_COMP = 20

mpl.rcParams.update({
    "font.family": "serif", "font.size": 9,
    "axes.titlesize": 9.5, "axes.labelsize": 9,
    "axes.edgecolor": INK_2, "axes.linewidth": 0.7,
    "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK_2, "ytick.color": INK_2,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "legend.frameon": False,
    "figure.dpi": 150,
})


def load():
    with np.load(STOCK, allow_pickle=True) as z:
        before, seq_b = z["cls"].astype(np.float64), z["sequence"].astype(str)
    with np.load(REFINED, allow_pickle=True) as z:
        m = z["partition"] == 3
        after = z["cls"][m].astype(np.float64)
        seq_a = z["sequence"][m].astype(str)
    if not np.array_equal(seq_b, seq_a):
        raise SystemExit("sequence order differs between the two caches")

    # `activity` in the caches is the min-max SCALED target, not pMIC, so the
    # true MIC is joined from the pipeline output instead of back-transformed.
    import csv
    table = {r["sequence"]: float(r["mic_uM"])
             for r in csv.DictReader(open(PER_SEQ))}
    missing = [s for s in seq_a if s not in table]
    if missing:
        raise SystemExit(f"{len(missing)} test sequences absent from {PER_SEQ}")
    mic = np.array([table[s] for s in seq_a])
    return before, after, mic


def panel_a(ax, rb, ra):
    x = np.arange(1, N_COMP + 1)
    for cum, colour, label in ((np.cumsum(rb) * 100, C_STOCK, "Stock ESMC-300M"),
                               (np.cumsum(ra) * 100, C_REFINED, "After RnC+MLM")):
        ax.plot(x, cum, color=colour, lw=2, label=label, solid_capstyle="round")
    ax.axvline(2, color=GRID, lw=1, ls=(0, (4, 3)), zorder=0)
    ax.annotate(f"{np.cumsum(ra)[1] * 100:.2f}% at 2 PCs",
                xy=(2, np.cumsum(ra)[1] * 100), xytext=(5.2, 88),
                color=C_REFINED, fontsize=8,
                arrowprops=dict(arrowstyle="-", color=C_REFINED, lw=0.8))
    ax.annotate(f"{np.cumsum(rb)[1] * 100:.1f}% at 2 PCs",
                xy=(2, np.cumsum(rb)[1] * 100), xytext=(5.2, 44),
                color=C_STOCK, fontsize=8,
                arrowprops=dict(arrowstyle="-", color=C_STOCK, lw=0.8))
    ax.set(xlabel="Number of principal components",
           ylabel="Cumulative variance explained (%)",
           xlim=(1, N_COMP), ylim=(0, 104),
           xticks=[1, 2, 5, 10, 15, 20], yticks=[0, 25, 50, 75, 100])
    ax.set_title("(a)  Variance coverage, each set on its own basis", loc="left")
    ax.legend(loc="lower right")


def panel_b(ax, rs, n=6):
    x = np.arange(1, n + 1)
    w = 0.38
    for off, (vals, colour, label) in zip((-w / 2, w / 2), rs):
        ax.bar(x + off, np.abs(vals[:n]), width=w - 0.03, color=colour,
               label=label, linewidth=0)
    top = np.abs(rs[1][0][0])
    ax.annotate(f"PC1  |r| = {top:.2f}", xy=(1 + w / 2, top),
                xytext=(1.9, top - 0.03), color=C_REFINED, fontsize=8,
                arrowprops=dict(arrowstyle="-", color=C_REFINED, lw=0.8))
    ax.annotate("no stock component\nexceeds |r| = 0.18", xy=(3 - w / 2, 0.173),
                xytext=(3.5, 0.33), color=C_STOCK, fontsize=8,
                arrowprops=dict(arrowstyle="-", color=C_STOCK, lw=0.8))
    ax.set(xlabel="Principal component",
           ylabel=r"$|r|$ with $\log_{10}$(MIC)",
           xticks=x, xticklabels=[f"PC{i}" for i in x], ylim=(0, 0.82))
    ax.set_title("(b)  Alignment of each component with potency", loc="left")
    ax.legend(loc="upper right")


def panel_scatter(ax, xy, mic, title, ratio, norm, order):
    dots = ax.scatter(xy[order, 0], xy[order, 1], c=mic[order], cmap="viridis_r",
                      norm=norm, s=11, alpha=0.85, linewidths=0, rasterized=True)
    ax.set(xlabel=f"PC1 ({ratio[0] * 100:.1f}%)",
           ylabel=f"PC2 ({ratio[1] * 100:.1f}%)")
    ax.set_title(title, loc="left")
    ax.margins(0.07)
    return dots


def main():
    before, after, mic = load()
    log10mic = np.log10(mic)

    pb = PCA(n_components=N_COMP, svd_solver="full").fit(before)
    pa = PCA(n_components=N_COMP, svd_solver="full").fit(after)
    xb, xa = pb.transform(before), pa.transform(after)
    rb = np.array([pearsonr(xb[:, i], log10mic)[0] for i in range(N_COMP)])
    ra = np.array([pearsonr(xa[:, i], log10mic)[0] for i in range(N_COMP)])

    # Shared-basis coverage per cloud, for the caption.
    pj = PCA(n_components=2, svd_solver="full").fit(np.concatenate([before, after]))
    share = {}
    for name, X in (("stock", before), ("refined", after)):
        own = np.sum((X - X.mean(0)) ** 2) / len(X)
        Y = pj.transform(X)
        share[name] = (np.var(Y[:, 0]) + np.var(Y[:, 1])) / own * 100

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 7.4), layout="constrained")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
        ax.set_axisbelow(True)

    panel_a(axes[0, 0], pb.explained_variance_ratio_, pa.explained_variance_ratio_)
    panel_b(axes[0, 1], ((rb, C_STOCK, "Stock ESMC-300M"),
                         (ra, C_REFINED, "After RnC+MLM")))

    norm = LogNorm(mic.min(), mic.max())
    order = np.random.default_rng(42).permutation(len(mic))
    for ax in (axes[1, 0], axes[1, 1]):
        ax.grid(False)
    panel_scatter(axes[1, 0], xb, mic, "(c)  Stock embeddings, own basis",
                  pb.explained_variance_ratio_, norm, order)
    dots = panel_scatter(axes[1, 1], xa, mic, "(d)  Refined embeddings, own basis",
                         pa.explained_variance_ratio_, norm, order)
    fig.colorbar(dots, ax=axes[1, :], label="MIC (µM)", shrink=0.9, pad=0.02)

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        path = OUT / f"si_pca_diagnostics.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print("wrote", path)
    plt.close(fig)

    print("\n--- numbers for the caption ---")
    for name, p, r in (("stock", pb, rb), ("refined", pa, ra)):
        c = np.cumsum(p.explained_variance_ratio_) * 100
        print(f"{name:8s} PC1 {p.explained_variance_ratio_[0]*100:5.2f}%  "
              f"PC1+2 {c[1]:5.2f}%  PC1-10 {c[9]:5.2f}%  "
              f"| r(PC1,log10MIC) = {r[0]:+.3f}  max|r| PC1-6 = {np.abs(r[:6]).max():.3f}")
    print(f"shared-basis PC1+2 covers: stock {share['stock']:.1f}%  "
          f"refined {share['refined']:.1f}%")


if __name__ == "__main__":
    main()
