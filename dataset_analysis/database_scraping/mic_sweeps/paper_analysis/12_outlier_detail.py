#!/usr/bin/env python3
"""SI table of the Figure 2 outliers: are they single- or multi-measurement,
and what are their ranges? Writes LaTeX to outlier_table.tex.

Figure 2 plots measured vs predicted log10(MIC/uM), so a positive residual is a
point above the identity line, i.e. the model predicting a weaker peptide.

  OPENBLAS_NUM_THREADS=1 python3 12_outlier_detail.py
"""
import collections
import csv

import numpy as np

BASE = "/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping"
PRED = f"{BASE}/mic_sweeps/rnc_multi/runs/esmc_biohub_300m/mlm0.1_t1.0_lr0.0001/test_score/test_predictions.npz"
OUT = f"{BASE}/mic_sweeps/paper_analysis/results/outlier_table.tex"
N = 10

with np.load(PRED, allow_pickle=True) as z:
    seq, ineq, rng, nobs = (z["sequence"].astype(str), z["had_inequality"],
                            z["had_range"], z["n_observations"])
    mic_meas, mic_pred = 10.0 ** -z["y_true"], 10.0 ** -z["y_pred"]

raw = collections.defaultdict(list)
for r in csv.DictReader(open(f"{BASE}/mic_pipeline/out/measurements.csv")):
    raw[r["sequence"]].append(float(r["mic_uM"]))

order = np.argsort(np.log10(mic_pred) - np.log10(mic_meas))
rows = [("Model predicts a weaker peptide than measured", order[::-1][:N]),
        ("Model predicts a more potent peptide than measured", order[:N])]

with open(OUT, "w") as fh:
    fh.write("\\begin{tabular}{@{}lrrrrrl@{}}\n\\toprule\n"
             "Sequence & Len. & Meas. ($\\mu$M) & Pred. ($\\mu$M) & Obs. & "
             "Label & Spread \\\\\n\\midrule\n")
    for title, idx in rows:
        fh.write(f"\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\\n")
        for i in idx:
            v = raw[seq[i]]
            spread = (f"{max(v) / min(v):.0f}$\\times$"
                      if len(set(v)) > 1 and min(v) > 0 else "--")
            label = "bound" if ineq[i] else "range" if rng[i] else "exact"
            s = seq[i] if len(seq[i]) <= 26 else seq[i][:24] + "\\ldots"
            fh.write(f"\\texttt{{\\footnotesize {s}}} & {len(seq[i])} & "
                     f"{mic_meas[i]:.3g} & {mic_pred[i]:.3g} & {nobs[i]} & "
                     f"{label} & {spread} \\\\\n")
        fh.write("\\addlinespace\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")

print("wrote", OUT)
