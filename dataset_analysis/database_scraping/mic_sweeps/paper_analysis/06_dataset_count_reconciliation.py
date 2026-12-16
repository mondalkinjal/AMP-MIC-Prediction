import csv, collections, statistics as st
OUT='/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_pipeline/out/'

meas=list(csv.DictReader(open(OUT+'measurements.csv')))
per=list(csv.DictReader(open(OUT+'per_sequence.csv')))

print("raw measurement rows      :", len(meas))
print("unique sequences (censored):", len(per))
print("raw rows / unique seq     : %.3f" % (len(meas)/len(per)))

nv=[int(r['n_values']) for r in per]
no=[int(r['n_observations']) for r in per]
ns=[int(r['n_sources']) for r in per]
print()
print("mean n_values (distinct MIC values/seq)     : %.4f" % (sum(nv)/len(nv)), " total:", sum(nv))
print("mean n_observations (summed weights/seq)   : %.4f" % (sum(no)/len(no)), " total:", sum(no))
print("median n_values: %s   median n_obs: %s" % (st.median(nv), st.median(no)))
print("max n_values: %d   max n_obs: %d" % (max(nv), max(no)))
print("mean n_sources : %.4f" % (sum(ns)/len(ns)))

# raw rows per sequence, from measurements file
rows_per=collections.Counter(r['sequence'] for r in meas)
rp=list(rows_per.values())
print()
print("sequences appearing in measurements.csv: %d" % len(rows_per))
print("mean raw rows/seq: %.4f  median: %s  max: %d" % (sum(rp)/len(rp), st.median(rp), max(rp)))

# how much dedup: per (seq,value) how many rows vs weight
print()
print("=== where 3.39 -> 2.09 goes ===")
print("A. raw rows                              : %d" % len(meas))
cell=collections.defaultdict(collections.Counter)
for r in meas:
    cell[(r['sequence'], round(float(r['mic_uM']),6))][r['source_db']]+=1
print("B. distinct (sequence, MIC value) cells   : %d" % len(cell))
wsum=sum(max(c.values()) for c in cell.values())
print("C. summed weights  max-over-db per cell   : %d" % wsum)
print("   -> C / unique seq = %.4f   <-- the 2.09 figure" % (wsum/len(per)))
print("   -> B / unique seq = %.4f" % (len(cell)/len(per)))
print()
print("collapse A->B (repeat rows of same seq+value within/across db): %d rows" % (len(meas)-len(cell)))
print("cross-db dedup B->C adds back weights for in-db replicates    : %+d" % (wsum-len(cell)))

# distribution of n_observations
print()
print("n_observations distribution (censored):")
d=collections.Counter(no)
for k in sorted(d)[:10]:
    print("   %2d obs : %5d seqs (%.1f%%)" % (k, d[k], 100*d[k]/len(no)))
print("   singletons (n_obs==1): %d (%.1f%%)" % (d[1], 100*d[1]/len(no)))
