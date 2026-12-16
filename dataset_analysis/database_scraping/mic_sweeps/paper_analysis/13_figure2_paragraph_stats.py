#!/usr/bin/env python3
"""Every number in the Figure 2 outlier paragraph (main.tex lines 385-389).

Each block prints the claim as written in the manuscript next to the value it
reproduces, so the paragraph can be audited line by line.

  OPENBLAS_NUM_THREADS=1 python3 13_figure2_paragraph_stats.py
"""
import collections
import csv
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

BASE = "/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping"
PRED = f"{BASE}/mic_sweeps/rnc_multi/runs/esmc_biohub_300m/mlm0.1_t1.0_lr0.0001/test_score/test_predictions.npz"
MEAS = f"{BASE}/mic_pipeline/out/measurements.csv"
TAIL = 20          # "Of the 20 most extreme"

with np.load(PRED, allow_pickle=True) as z:
    seq = z["sequence"].astype(str)
    ineq, rng, nobs = z["had_inequality"], z["had_range"], z["n_observations"]
    pmic_true, pmic_pred = z["y_true"], z["y_pred"]

mic = 10.0 ** -pmic_true                      # measured MIC, uM
resid = (-pmic_pred) - (-pmic_true)           # log10(MIC) residual; >0 = above the line
censored = ineq | rng
length = np.array([len(s) for s in seq])

raw = collections.defaultdict(list)
for r in csv.DictReader(open(MEAS)):
    raw[r["sequence"]].append(float(r["mic_uM"]))

order = np.argsort(resid)
# resid = log10(pred) - log10(meas).  A LARGE NEGATIVE residual means the predicted
# MIC is far below the measured one, i.e. the model calls the peptide more potent
# than it measured -- which is the manuscript's "weak end" (inactive peptides).
weak = order[:TAIL]          # model predicts "more potent than they measured"
potent = order[::-1][:TAIL]  # model predicts "weaker than they measured"


def show(claim, value):
    print(f"  {claim:<62} {value}")


print("=" * 86)
print("PARAGRAPH 2  (line 387) -- the weak end")
print("=" * 86)
show("median measured MIC is 1,316 uM", f"{np.median(mic[weak]):,.0f} uM")
show("against 16 uM across the test set", f"{np.median(mic):.0f} uM")
show("95% were measured only once", f"{100*(nobs[weak]==1).mean():.0f}%")
show("65% carry a 'greater than' label", f"{100*censored[weak].mean():.0f}%")
show("against 54% ... for the test set as a whole", f"{100*(nobs==1).mean():.0f}%")
show("and 33% for the test set as a whole", f"{100*censored.mean():.0f}%")

print()
print("=" * 86)
print("PARAGRAPH 3  (line 389) -- the potent end")
print("=" * 86)
show("median measured MIC of 0.66 uM", f"{np.median(mic[potent]):.2f} uM")
show("median 22 residues", f"{np.median(length[potent]):.0f}")
show("against 17", f"{np.median(length):.0f}")
show("measured more often than average", f"{nobs[potent].mean():.1f} vs {nobs.mean():.1f} overall")

# regional disagreement: how far apart are repeated measurements, by potency band
def disagreement(lo, hi):
    idx = [i for i in range(len(seq)) if lo <= mic[i] < hi]
    folds = [max(raw[seq[i]]) / min(raw[seq[i]]) for i in idx
             if len(set(raw[seq[i]])) > 1 and min(raw[seq[i]]) > 0]
    return len(idx), folds

n_pot, f_pot = disagreement(0, 1)
n_weak, f_weak = disagreement(32, np.inf)
show("among peptides below 1 uM, 37% have replicate values that disagree",
     f"{100*len(f_pot)/n_pot:.0f}%  ({len(f_pot)}/{n_pot})")
show("by a median of sixfold", f"{np.median(f_pot):.1f}x")
show("in one case by 319-fold", f"{max(f_pot):.0f}x")
show("against 15% ... for peptides weaker than 32 uM",
     f"{100*len(f_weak)/n_weak:.0f}%  ({len(f_weak)}/{n_weak})")
show("and 3.4-fold for peptides weaker than 32 uM", f"{np.median(f_weak):.1f}x")
