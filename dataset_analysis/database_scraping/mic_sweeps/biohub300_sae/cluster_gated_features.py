"""k-means clustering of the 208 MIC-gated SAE features by activation profile.

Each feature is represented by its z-scored activation vector over the 1,048
test sequences, so squared Euclidean distance = 2 * n * (1 - r) and k-means
groups features whose activations co-vary. k is chosen among CANDIDATE_K by
silhouette score (correlation distance); a wider k range is reported for
context. With --best-overall, k is the silhouette maximum over the whole range.
--direction lowering|raising clusters only the features whose activation
correlates negatively|positively with log10 MIC. Robustness: average-linkage hierarchical clustering on 1 - |r| at the
same k, compared with k-means by adjusted Rand index.
Outputs go to redundancy_outputs/.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_samples, silhouette_score

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'redundancy_outputs'
DATASET = Path('/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/'
               'database_scraping/mic_pipeline/out/Ecoli_MIC_censored.csv')
TOP15 = ROOT / 'table4_revision/table4_top15.csv'
GATE = 0.30
CANDIDATE_K = (15, 20, 30)
CONTEXT_K = range(2, 41)
SEED = 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--best-overall', action='store_true',
                        help='choose k over CONTEXT_K instead of CANDIDATE_K')
    parser.add_argument('--direction', choices=('all', 'lowering', 'raising'), default='all',
                        help='restrict to MIC-lowering (r < 0) or MIC-raising (r > 0) features')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    data = pd.read_csv(DATASET)
    test = data[data['partition'] == 3]
    # activity is a positive affine transform of -log10(MIC) (see make_table4.py)
    log_mic = -test.set_index('sequence')['activity']
    assert log_mic.index.is_unique and len(log_mic) == 1048

    acts = pd.read_csv(ROOT / 'outputs/feature_activation_test_labels_cont.csv',
                       usecols=['feature_id', 'sequence', 'activation_level'])
    mat = acts.pivot(index='sequence', columns='feature_id', values='activation_level').loc[log_mic.index]
    assert not mat.isna().any().any()
    mat = mat.loc[:, mat.std(ddof=0) > 0]
    x, y = mat.to_numpy(), log_mic.to_numpy()
    fids = mat.columns.to_numpy()

    z = (x - x.mean(0)) / x.std(0)
    r_mic = z.T @ ((y - y.mean()) / y.std()) / len(y)
    density = (x > 0).mean(0)
    gated = np.where(np.abs(r_mic) >= GATE)[0]
    assert len(gated) == 208
    if args.direction != 'all':
        gated = gated[(r_mic[gated] < 0) == (args.direction == 'lowering')]
    tag = '' if args.direction == 'all' else f'{args.direction}_'
    k_range = [k for k in CONTEXT_K if k < len(gated)]

    feats = z[:, gated].T                      # n_gated x 1048, rows are features
    corr = np.corrcoef(feats)
    dist = np.clip(1 - corr, 0, None)          # correlation distance for silhouette
    np.fill_diagonal(dist, 0)
    abs_link = linkage(squareform(np.clip(1 - np.abs(corr), 0, None), checks=False), 'average')

    def kmeans(k):
        return KMeans(n_clusters=k, n_init=50, random_state=SEED).fit(feats)

    scan = []
    for k in k_range:
        km = kmeans(k)
        hier = fcluster(abs_link, k, 'maxclust')
        scan.append({'k': k, 'silhouette': silhouette_score(dist, km.labels_, metric='precomputed'),
                     'inertia': km.inertia_, 'ari_vs_avg_linkage_abs_r': adjusted_rand_score(km.labels_, hier),
                     'n_singletons': int((np.bincount(km.labels_) == 1).sum())})
    scan = pd.DataFrame(scan)
    scan.round(4).to_csv(OUT / f'{tag}kmeans_k_scan.csv', index=False)

    cand = scan if args.best_overall else scan[scan['k'].isin(CANDIDATE_K)]
    best_k = int(cand.loc[cand['silhouette'].idxmax(), 'k'])
    km = kmeans(best_k)
    labels = km.labels_
    sil = silhouette_samples(dist, labels, metric='precomputed')
    top15_ids = set(pd.read_csv(TOP15)['SAE feature ID'])

    rows = []
    for c in range(best_k):
        members = np.where(labels == c)[0]
        strongest = members[np.argmax(np.abs(r_mic[gated[members]]))]
        nearest = members[np.argmin(((feats[members] - km.cluster_centers_[c]) ** 2).sum(1))]
        within = corr[np.ix_(members, members)]
        for m in members:
            g = gated[m]
            rows.append({'cluster': c, 'cluster_size': len(members), 'feature_id': int(fids[g]),
                         'r_log10_mic': round(float(r_mic[g]), 4),
                         'test_active_frac': round(float(density[g]), 4),
                         'silhouette': round(float(sil[m]), 4),
                         'is_strongest_mic': m == strongest, 'is_nearest_centroid': m == nearest,
                         'cluster_median_within_r': round(float(np.median(within[np.triu_indices_from(within, 1)]))
                                                          if len(members) > 1 else 1.0, 4),
                         'in_table4_top15': bool(fids[g] in top15_ids)})
    members = pd.DataFrame(rows)
    members.to_csv(OUT / f'{tag}kmeans_k{best_k}_clusters.csv', index=False)

    reps = (members[members['is_strongest_mic']]
            .assign(abs_r=lambda d: d['r_log10_mic'].abs())
            .sort_values('abs_r', ascending=False).drop(columns='abs_r'))
    reps.to_csv(OUT / f'{tag}kmeans_k{best_k}_representatives.csv', index=False)

    report = {'direction': args.direction, 'n_features': int(len(gated)),
              'representation': 'z-scored test activation profile per feature (1048 dims)',
              'silhouette_metric': 'correlation distance 1 - r',
              'candidate_k': {int(r.k): round(float(r.silhouette), 4) for r in cand.itertuples()},
              'chosen_k': best_k,
              'context_best_k': int(scan.loc[scan['silhouette'].idxmax(), 'k']),
              'context_best_silhouette': round(float(scan['silhouette'].max()), 4),
              'ari_vs_avg_linkage_abs_r_at_chosen_k':
                  round(float(scan.loc[scan['k'] == best_k, 'ari_vs_avg_linkage_abs_r'].iloc[0]), 4),
              'cluster_sizes': sorted(np.bincount(labels).tolist(), reverse=True),
              'table4_top15_cluster_ids': sorted(set(members.loc[members['in_table4_top15'], 'cluster'])),
              'n_representatives_lowering_mic': int((reps['r_log10_mic'] < 0).sum()),
              'n_representatives_raising_mic': int((reps['r_log10_mic'] > 0).sum())}
    (OUT / f'{tag}kmeans_k{best_k}_report.json').write_text(json.dumps(report, indent=2))
    print(scan.round(4).to_string(index=False))
    print(json.dumps(report, indent=2))
    print(reps.to_string(index=False))


if __name__ == '__main__':
    main()
