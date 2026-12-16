import numpy as np, csv, collections
R='/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/rnc_multi/runs/esmc_biohub_300m/mlm0.1_t1.0_lr0.0001/test_score/test_predictions.npz'
M='/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_pipeline/out/measurements.csv'
P='/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_pipeline/out/per_sequence.csv'
with np.load(R, allow_pickle=True) as z:
    seq=z['sequence'].astype(str); yt=z['y_true']; yp=z['y_pred']
    ineq=z['had_inequality']; rng=z['had_range']; nobs=z['n_observations']
res=yp-yt   # pMIC space: + => predicted MORE potent than measured
raw=collections.defaultdict(list)
for r in csv.DictReader(open(M)): raw[r['sequence']].append(float(r['mic_uM']))
def fold(s):
    v=raw.get(s,[]);  return None if len(v)<2 else max(v)/min(v)

print("UNITS: pMIC = -log10(MIC/uM); residual = pred - meas; positive => predicted MORE potent\n")
k=int(0.02*len(res)); idx=np.argsort(res)
print("--- test set reference: singletons %.1f%%  mean n_obs %.2f  censored %.1f%% ---"
      % (100*(nobs==1).mean(), nobs.mean(), 100*(ineq|rng).mean()))
for lab,g in (("A. predicted FAR LESS potent than measured (resid bottom 2%)", idx[:k]),
              ("B. predicted FAR MORE potent than measured (resid top 2%)",  idx[-k:])):
    f=[x for x in (fold(seq[i]) for i in g) if x]
    print("\n%s  n=%d" % (lab,len(g)))
    print("   singletons %d/%d (%.0f%%)   mean n_obs %.2f   censored %.0f%%   mean|resid| %.2f log10"
          % ((nobs[g]==1).sum(), len(g), 100*(nobs[g]==1).mean(), nobs[g].mean(), 100*(ineq[g]|rng[g]).mean(), np.abs(res[g]).mean()))
    if f: print("   of %d with >=2 raw measurements: median fold-spread %.1fx, max %.0fx, >=4x in %d"
                % (len(f), np.median(f), max(f), sum(x>=4 for x in f)))

print("\n--- tails of the MEASURED axis (regression to the mean) ---")
q=np.quantile(yt,[0.02,0.98])
print("  least potent 2%% (low pMIC):  n=%d  mean resid %+.2f  singletons %.0f%%  censored %.0f%%"
      % ((yt<=q[0]).sum(), res[yt<=q[0]].mean(), 100*(nobs[yt<=q[0]]==1).mean(), 100*(ineq|rng)[yt<=q[0]].mean()))
print("  most  potent 2%% (high pMIC): n=%d  mean resid %+.2f  singletons %.0f%%  censored %.0f%%"
      % ((yt>=q[1]).sum(), res[yt>=q[1]].mean(), 100*(nobs[yt>=q[1]]==1).mean(), 100*(ineq|rng)[yt>=q[1]].mean()))
mid=(yt>q[0])&(yt<q[1]); print("  middle 96%%:                  n=%d  mean resid %+.2f" % (mid.sum(), res[mid].mean()))

print("\n--- error vs replicate support ---")
for lo,hi,lab in ((1,1,'n_obs=1'),(2,2,'n_obs=2'),(3,4,'n_obs=3-4'),(5,100,'n_obs>=5')):
    m=(nobs>=lo)&(nobs<=hi)
    print("  %-10s n=%4d  resid sd %.3f  mean|resid| %.3f" % (lab,m.sum(),res[m].std(),np.abs(res[m]).mean()))

print("\n--- label type ---")
for m,lab in (((~ineq)&(~rng),'exact'),(ineq,'inequality'),(rng,'range')):
    print("  %-11s n=%4d  resid sd %.3f  mean resid %+.3f" % (lab,m.sum(),res[m].std(),res[m].mean()))

# ---- intro claim: 10-50 residues and cationic ----
print("\n\n=== INTRO CLAIM CHECK: '10 to 50 cationic amino acid residues' ===")
rows=list(csv.DictReader(open(P)))
L=np.array([int(r['sequence_length']) for r in rows])
print("dataset of %d unique E. coli sequences" % len(L))
print("  length: median %d  mean %.1f  IQR %d-%d  5-95%% %d-%d  min %d max %d"
      % (np.median(L),L.mean(),*np.percentile(L,[25,75]).astype(int),*np.percentile(L,[5,95]).astype(int),L.min(),L.max()))
print("  fraction with 10<=len<=50: %.1f%%" % (100*((L>=10)&(L<=50)).mean()))
POS=set('KR'); NEG=set('DE')
nc=[]; cf=[]
for r in rows:
    s=r['sequence'].upper()
    if not s: continue
    nc.append(sum(c in POS for c in s) - sum(c in NEG for c in s))
    cf.append(sum(c in POS for c in s)/len(s))
nc=np.array(nc); cf=np.array(cf)
print("  net charge (K+R-D-E): median %+.1f  mean %+.1f  fraction with net>0: %.1f%%" % (np.median(nc),nc.mean(),100*(nc>0).mean()))
print("  cationic (K+R) fraction of residues: median %.1f%%  mean %.1f%%" % (100*np.median(cf),100*cf.mean()))
print("  -> so 'only some residues are cationic' is correct: typically ~%.0f%% of residues." % (100*np.median(cf)))
