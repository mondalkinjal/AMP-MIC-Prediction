import os, csv
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ.setdefault(v,"1")
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

BASE=Path("/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps")
with np.load(BASE/"biohub300_sae/activations/cls_activations_biohub300.npz", allow_pickle=True) as z:
    cls=z["cls"].astype(np.float64); seq=z["sequence"].astype(str); part=z["partition"]
table={r["sequence"]:float(r["mic_uM"]) for r in csv.DictReader(open(BASE.parent/"mic_pipeline/out/per_sequence.csv"))}
y=-np.log10(np.array([table[s] for s in seq]))
codes=np.load(BASE/"biohub300_sae/predictor_failure_outputs/codes.npy", mmap_mode="r")
tr=part!=3; te=part==3
trv=tr  # train+val, as the paper's gate is defined

# --- identify the MIC-gated features exactly as the paper defines them ---
print("scanning 7,680 features for the |PCC|>=0.30 gate on train+val ...")
ysub=y[trv]; yc=ysub-ysub.mean(); yden=np.sqrt((yc**2).sum())
rs=np.full(codes.shape[1], np.nan)
CH=512
for s in range(0, codes.shape[1], CH):
    blk=np.asarray(codes[:, s:s+CH], dtype=np.float64)[trv]
    bc=blk-blk.mean(0); den=np.sqrt((bc**2).sum(0))
    ok=den>0
    rs[s:s+CH][ok]=(bc[:,ok]*yc[:,None]).sum(0)/(den[ok]*yden)
gated=np.where(np.abs(rs)>=0.30)[0]
print(f"  gated features (|r|>=0.30, train+val): {len(gated)}   "
      f"[metrics.json records 257; paper reports 208]")

# --- how well does position in the top-2 PC plane explain THEM? ---
pca=PCA(n_components=2, svd_solver="full").fit(cls[tr])
Z=pca.transform(cls)
def basis(Z):
    a,b=Z[:,0],Z[:,1]
    return np.column_stack([a,b,a*a,b*b,a*b,a**3,b**3,a*a*b,a*b*b])
Btr,Bte=basis(Z[tr]),basis(Z[te])
r2=[]
for j in gated:
    col=np.asarray(codes[:,j],dtype=np.float64)
    m=Ridge(alpha=1.0).fit(Btr,col[tr])
    r2.append(r2_score(col[te],m.predict(Bte)))
r2=np.array(r2)
print(f"\ncubic fit in the 2 PCs -> gated feature activation (held-out test R2):")
print(f"  median {np.median(r2):.3f}   mean {r2.mean():.3f}   max {r2.max():.3f}")
for t in (0.3,0.5,0.8,0.9):
    print(f"  fraction with R2 > {t:.1f} : {(r2>t).mean()*100:5.1f}%  ({(r2>t).sum()} of {len(r2)})")
print(f"\n  => {100-(r2>0.5).mean()*100:.0f}% of the gated features are NOT recoverable")
print( "     from position in the 2-D PCA plane alone.")
