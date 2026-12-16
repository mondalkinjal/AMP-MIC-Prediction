import sys; sys.stdout.reconfigure(line_buffering=True)
"""Mediation check: SAE-derived descriptor effects vs effects fitted directly
from sequence to activity, over the same 37-descriptor basis."""
import sys, pickle, numpy as np, pandas as pd
sys.path.insert(0, "/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/regression_gdl/esm-AxP-GDL/models/esmc_contrastive")
import sae_interpretability_pipeline_cluster_sklearn as stage4
from sklearn.linear_model import Ridge

PROJ="/scratch/zt1/project/energybio/user/kinjal14"
SAE="/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/biohub300_sae"
MIC=f"{PROJ}/AMP_Discovery/dataset_analysis/database_scraping/mic_pipeline/out/Ecoli_MIC_censored.csv"
SCL=f"{PROJ}/AMP_Discovery/dataset_analysis/database_scraping/mic_pipeline/out/scaler_Ecoli_MIC_censored.pkl"

train_mic, test_mic = stage4.load_mic_file(MIC)
mic = pd.concat([train_mic, test_mic])
seqs = list(pd.Index(mic["sequence"].unique()))
y = mic.groupby("sequence")["activity"].mean().reindex(seqs).to_numpy()
X = stage4.sequence_feature_matrix(seqs); X.index = seqs
with open(SCL,"rb") as h: s = pickle.load(h)
span = float(s["max"]) - float(s["min"])
print(f"[data] {len(seqs):,} peptides, {X.shape[1]} descriptors, span {span:.3f}")

Z = (X - X.mean()) / X.std(ddof=0)
Z = Z.loc[:, Z.notna().all() & (X.std(ddof=0) > 0)]
yc = (y - y.mean())

multi = pd.Series(Ridge(alpha=1.0).fit(Z, yc).coef_ * span, index=Z.columns)
uni   = pd.Series({c: np.polyfit(Z[c], yc, 1)[0] * span for c in Z.columns})

rk = pd.read_csv(f"{SAE}/physchem_potency_ranking.csv")
sae = rk.set_index("descriptor")["sae_potency_effect"]
common = [c for c in sae.index if c in multi.index]
print(f"[compare] {len(common)} descriptors shared with the SAE ranking")
a = sae.reindex(common).to_numpy()
for name, v in (("multivariate", multi), ("univariate", uni)):
    b = v.reindex(common).to_numpy()
    r = np.corrcoef(a, b)[0, 1]
    agree = 100 * np.mean(np.sign(a) == np.sign(b))
    print(f"  {name:<13} r = {r:.3f}   sign agreement {agree:.1f}%")
