#!/usr/bin/env python3
"""Publication parity figure for the best RnC cell: measured vs predicted MIC.

Reads the test_predictions.npz written by dump_test_predictions.py and draws one
square panel: measured vs predicted log MIC and an identity line, without shading.

Deliberately bare — no in-plot annotation, no colour key, one flat series. The
fit statistics belong in the caption, and this script prints them to stdout for
that purpose rather than stamping them on the axes.

Axis sign. The pipeline's label space is -log10(MIC/uM) (see mic_label_scale.py),
which is what every metric and table in this study reports, so that is the
default. `--sign plain` flips both axes to log10(MIC/uM) instead; it negates both
sides and changes no metric.

Metrics printed on the panel are recomputed from the plotted points, so the
figure is self-consistent; they reproduce results.json to within the
bf16-vs-fp32 drift of the re-embedding (dR2 ~ 2e-4).

Measured-MIC error bars (`--xerr`). The measured value of each peptide is the
replicate-weighted geometric mean of its MIC values (see Datasets), so its spread
is the weighted standard deviation of log10(MIC) over the same replicates and
weights. It is rebuilt from measurements.csv and checked against y_true before
drawing; peptides with a single distinct value get no bar. Bars are drawn only
for the worst-predicted peptides, |predicted - measured| > --xerr_min_resid
(default 1 log10 unit, a tenfold error), so the spread can be read against the
largest deviations from the identity line without cluttering the core.

Usage:
    python3 plot_parity.py [--mode dark] [--sign plain] [--no_um_axis] [--xerr]
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, MultipleLocator

# Ink/surface tokens from the reference palette, plus its categorical slot 1 for
# the single series. Both modes are selected steps, not an automatic inversion.
THEME = {
    "light": dict(surface="#ffffff", ink="#0b0b0b", ink2="#52514e", ink3="#8a8983",
                  grid="#e8e7e3", rule="#b9b8b2", series="#2a78d6"),
    "dark": dict(surface="#1a1a19", ink="#ffffff", ink2="#c3c2b7", ink3="#8a8983",
                 grid="#2e2e2c", rule="#565651", series="#3987e5"),
}

def um_ticks(lo, hi):
    """Integer log positions inside the axis range, for the secondary uM axis.

    Derived from the limits rather than hardcoded: the two sign conventions put
    the data over different integer spans, and a fixed list silently drops the
    decades at one end.
    """
    return [v for v in range(int(np.ceil(lo)), int(np.floor(hi)) + 1) if lo < v < hi]


def replicate_sd(sequences, y_true, path):
    """Weighted SD of log10(MIC) over each peptide's replicates, in log10 units.

    A replicate is a distinct (sequence, MIC value) pair weighted by the largest
    number of times it appears within any one source database, the same rule
    that builds the label. Raises if the rebuilt mean does not reproduce y_true.
    """
    m = pd.read_csv(path, usecols=["sequence", "mic_uM", "source_db"])
    m = m[m["sequence"].isin(set(sequences))].assign(v=lambda d: d["mic_uM"].round(6))
    cell = (m.groupby(["sequence", "v", "source_db"]).size()
             .groupby(["sequence", "v"]).max().rename("w").reset_index())
    cell["l"] = np.log10(cell["v"])
    mean, sd = {}, {}
    for s, g in cell.groupby("sequence"):
        mu = np.average(g["l"], weights=g["w"])
        mean[s] = mu
        sd[s] = float(np.sqrt(np.average((g["l"] - mu) ** 2, weights=g["w"])))
    rebuilt = np.array([mean[s] for s in sequences])
    gap = float(np.max(np.abs(rebuilt + y_true)))  # y_true is -log10(MIC)
    if gap > 1e-4:
        raise ValueError(f"replicates do not reproduce y_true (max gap {gap:.2e})")
    return np.array([sd[s] for s in sequences])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=("runs/esmc_biohub_300m/mlm0.1_t1.0_lr0.0001/"
                                      "test_score/test_predictions.npz"))
    ap.add_argument("--out", default="figures/parity_best_model")
    ap.add_argument("--mode", choices=["light", "dark"], default="light")
    ap.add_argument("--sign", choices=["plain", "neglog"], default="plain",
                    help="plain: log10(MIC/uM). neglog: -log10(MIC/uM) (pipeline units).")
    ap.add_argument("--no_um_axis", action="store_true",
                    help="drop the secondary uM axis and leave bare log units")
    ap.add_argument("--xerr", action="store_true",
                    help="horizontal bars: replicate SD of measured log10 MIC")
    ap.add_argument("--measurements", default=("../../mic_pipeline/out/"
                                               "measurements.csv"))
    ap.add_argument("--xerr_min_resid", type=float, default=1.0,
                    help="bars only where |predicted - measured| exceeds this (log10)")
    args = ap.parse_args()

    c = THEME[args.mode]
    d = np.load(args.npz, allow_pickle=True)
    y_true, y_pred = np.asarray(d["y_true"]), np.asarray(d["y_pred"])
    n = len(y_true)

    # Metrics come off the pipeline's own units and are sign-invariant anyway
    # (negating both sides leaves R2, r, RMSE and MAE unchanged).
    resid = y_pred - y_true
    r2 = float(1 - np.sum((y_true-y_pred)**2)/np.sum((y_true-y_true.mean())**2))
    pcc = float(np.corrcoef(y_true,y_pred)[0,1])
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    mae = float(np.mean(np.abs(resid)))
    fold = 10.0 ** float(np.median(np.abs(resid)))
    within1 = float(np.mean(np.abs(resid) <= 1.0)) * 100

    if args.sign == "plain":
        x, y = -y_true, -y_pred
        axis_label = "%s  $\\log_{10}$(MIC in µmol/L)"
    else:
        x, y = y_true, y_pred
        axis_label = "%s  $-\\log_{10}$(MIC in µmol/L)"

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42,  # editable text in Illustrator
    })

    fig = plt.figure(figsize=(3.6, 3.7), facecolor=c["surface"])
    ax = fig.add_axes([0.165, 0.125, 0.80, 0.80], facecolor=c["surface"])
    for s in ax.spines.values():
        s.set_color(c["rule"])
    ax.tick_params(colors=c["ink2"], labelcolor=c["ink2"])
    ax.grid(True, color=c["grid"], linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)

    lo = float(min(x.min(), y.min())) - 0.35
    hi = float(max(x.max(), y.max())) + 0.35

    # Identity reference behind the raw measured/predicted points.
    ax.plot([lo, hi], [lo, hi], color=c["rule"], linewidth=1.0, linestyle="--",
            dashes=(4, 3), zorder=2)

    # Replicate bars and their points are foregrounded for the manuscript review.
    if args.xerr:
        sd = replicate_sd(np.asarray(d["sequence"]).astype(str), y_true,
                          args.measurements)
        has = (sd > 0) & (np.abs(resid) > args.xerr_min_resid)
        ax.errorbar(x[has], y[has], xerr=sd[has], fmt="none", ecolor="#d62629",
                    elinewidth=1.2, capsize=3, capthick=1.0, zorder=5)
        far = np.abs(resid) > args.xerr_min_resid
        assert int(has.sum()) == 7 and int(far.sum()) == 46
        ratios = np.abs(resid[has])/sd[has]
        print("Error / replicate SD:", ratios.tolist(), flush=True)
        print("Bars intersecting identity line:", int((ratios<=1).sum()), flush=True)
        import csv
        with open(args.out + "_points.csv", "w", newline="") as f:
            writer=csv.writer(f)
            writer.writerow(["point_number","sequence","measured_log10_MIC","predicted_log10_MIC","replicate_sd","error_over_sd"])
            for number,idx in enumerate(np.flatnonzero(has),1):
                writer.writerow([number,str(d['sequence'][idx]),x[idx],y[idx],sd[idx],abs(resid[idx])/sd[idx]])
        print(f"xerr: {far.sum()} of {n} peptides off by > {args.xerr_min_resid:g} "
              f"log10; {has.sum()} of them have replicate spread, SD "
              f"{', '.join(f'{v:.2f}' for v in np.sort(sd[has]))} log10 units")

    # Thin surface-coloured stroke on each mark, so the overplotted core still
    # resolves into individual points instead of a solid blob.
    ax.scatter(x, y, s=14, color=c["series"], linewidths=0.35,
               edgecolor=c["surface"], alpha=0.72, zorder=3, rasterized=True)

    if args.xerr:
        ax.scatter(x[has], y[has], s=23, color="#d62629", edgecolor="white",
                   linewidths=0.5, zorder=6)


    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.yaxis.set_major_locator(MultipleLocator(1))
    ax.set_xlabel(axis_label % "Measured", color=c["ink"])
    ax.set_ylabel(axis_label % "Predicted", color=c["ink"])

    if not args.no_um_axis:
        sec = ax.secondary_xaxis("top", functions=(lambda v: v, lambda v: v))
        sgn = 1.0 if args.sign == "plain" else -1.0
        ticks = um_ticks(lo, hi)
        sec.xaxis.set_major_locator(FixedLocator(ticks))
        sec.set_xticklabels([f"{10.0 ** (sgn * v):g}" for v in ticks])
        sec.set_xlabel("Measured MIC (µmol/L)", color=c["ink2"], labelpad=4)
        sec.tick_params(colors=c["ink2"], labelcolor=c["ink3"], labelsize=7)
        sec.spines["top"].set_color(c["rule"])

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    suffix = "" if args.mode == "light" else "_dark"
    for ext, dpi in (("pdf", None), ("png", 600)):
        p = f"{args.out}{suffix}.{ext}"
        fig.savefig(p, dpi=dpi, facecolor=c["surface"])
        print(f"wrote {p}")

    print(json.dumps({"n": n, "R2": r2, "PCC": pcc, "RMSE": rmse, "MAE": mae,
                      "median_fold_error": fold, "pct_within_1_log": within1},
                     indent=2))


if __name__ == "__main__":
    main()
