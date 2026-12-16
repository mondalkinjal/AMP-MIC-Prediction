"""Minimal end-to-end reproduction of the grouped Table 4 (table4_revision/table4_groups.csv).

1. r = Pearson(activation, log10 MIC) on the 1,048 test sequences; gate |r| >= 0.30.
2. Split gated features by sign of r. In each direction, run k-means on z-scored activation
   profiles for k = 2..40 and keep the k with the highest silhouette score (distance 1 - r).
   Clusters are named by median test activity (with k = 2: "Dense" and "Sparse").
3. Per cluster: top 4 by |r|, skipping features with activation r >= 0.90 to one already chosen.
4. Columns: top +/- motif per k (motif_feature_evidence.csv), four largest |ridge coefficients|
   (physicochemical_feature_weights.csv), ensemble surrogate r.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parent
DATASET = ROOT.parent.parent / 'mic_pipeline/out/Ecoli_MIC_censored.csv'

# Test activations as a sequences x features matrix; labels as log10 MIC.
data = pd.read_csv(DATASET)
log_mic = -data[data['partition'] == 3].set_index('sequence')['activity']  # activity ~ -log10 MIC
acts = pd.read_csv(ROOT / 'outputs/feature_activation_test_labels_cont.csv')
X = acts.pivot(index='sequence', columns='feature_id', values='activation_level').loc[log_mic.index]
X = X.loc[:, X.std(ddof=0) > 0]
Z = (X - X.mean()) / X.std(ddof=0)
r = Z.T @ ((log_mic - log_mic.mean()) / log_mic.std(ddof=0)) / len(Z)
gated = r[r.abs() >= 0.30].index

groups = {}
for direction, ids in [('lowers', gated[r[gated] < 0]), ('raises', gated[r[gated] > 0])]:
    profiles = Z[ids].T.to_numpy()
    dist = np.clip(1 - np.corrcoef(profiles), 0, None)
    np.fill_diagonal(dist, 0)
    fits = {k: KMeans(n_clusters=k, n_init=50, random_state=0).fit_predict(profiles)
            for k in range(2, min(41, len(ids)))}
    scores = {k: silhouette_score(dist, lab, metric='precomputed') for k, lab in fits.items()}
    best = max(scores, key=scores.get)
    print(f'MIC-{direction}: {len(ids)} features, best k = {best} (silhouette {scores[best]:.3f})')
    active = (X[ids] > 0).mean()
    order = sorted(range(best), key=lambda c: -active[fits[best] == c].median())
    names = ['Dense', 'Sparse'] if best == 2 else [f'Cluster {i + 1}' for i in range(best)]
    for name, c in zip(names, order):
        groups[(name, direction)] = ids[fits[best] == c]

motifs = pd.read_csv(ROOT / 'motif_biology_outputs/motif_feature_evidence.csv')
weights = pd.read_csv(ROOT / 'sae_interpretability_outputs/physicochemical_feature_weights.csv')
weights['label'] = weights['descriptor'].replace({
    'log_length': 'log length', 'hydrophobic_moment_helix': 'helical hydrophobic moment',
    'hydrophobic_moment_sheet': 'sheet hydrophobic moment', 'average_hydrophobicity': 'mean hydrophobicity',
    'net_charge_per_residue': 'charge per residue'}).str.replace(r'^(aa|group)_(\w+)_fraction$', r'\2 fraction',
                                                                 regex=True)  # group_C/G/P == aa_C/G/P
ensemble = pd.read_csv(ROOT / 'sae_interpretability_outputs/'
                       'sae_feature_explanations_with_components_and_trainval_activity.csv'
                       ).set_index('feature_id')['ensemble_corr']

rows = []
for (density, direction), ids in groups.items():
    chosen = []
    for f in sorted(ids, key=lambda f: (-abs(r[f]), f)):
        if len(chosen) < 4 and all(np.corrcoef(X[f], X[c])[0, 1] < 0.90 for c in chosen):
            chosen.append(f)
    for f in chosen:
        m = motifs[motifs['feature_id'] == f]
        motif_text = '; '.join(
            sym + ': ' + ', '.join(
                m[(m['k'] == k) & (sign * m['enrichment_z'] > 0)]
                .assign(s=lambda d: -sign * d['enrichment_z']).sort_values(['s', 'motif'])['motif'].iloc[0]
                for k in (3, 4, 5))
            for sign, sym in [(1, '+'), (-1, '-')])
        w = weights[weights['feature_id'] == f].assign(a=lambda d: -d['standardised_weight'].abs())
        w = w.sort_values(['a', 'descriptor']).drop_duplicates('label').head(4)
        rows.append({'group': f'{density}, {direction} MIC', 'group_size': len(ids), 'feature': f,
                     'active': f'{100 * (X[f] > 0).mean():.2f}', 'r': f'{r[f]:+.3f}', 'motifs': motif_text,
                     'descriptors': '; '.join(f'{l} ({v:+.3f})' for l, v in zip(w['label'], w['standardised_weight'])),
                     'ensemble': f'{ensemble[f]:.3f}'})

table = pd.DataFrame(rows)
table.to_csv(ROOT / 'table4_revision/table4_minimal.csv', index=False)
print(table.to_string(index=False))
