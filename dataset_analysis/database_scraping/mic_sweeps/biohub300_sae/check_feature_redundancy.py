"""How redundant are the MIC-associated SAE features?

Reads the saved test-partition activations (no SAE or surrogate refitting) and
reports, for the Table 4 top-15 features and for all MIC-gated features
(|r| >= 0.30 with log10 MIC on test):
  * pairwise Pearson correlations between feature activations,
  * Jaccard overlap of the sets of sequences each feature is active on,
  * greedy clustering at several correlation thresholds,
  * PCA of the gated activation matrix (PC1 variance, participation ratio)
    and the correlation of PC1 with log10 MIC.
A matched random set of non-gated, similarly dense features is the baseline.
Outputs go to redundancy_outputs/.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'redundancy_outputs'
DATASET = Path('/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/'
               'database_scraping/mic_pipeline/out/Ecoli_MIC_censored.csv')
TOP15 = ROOT / 'table4_revision/table4_top15.csv'
GATE = 0.30
THRESHOLDS = (0.95, 0.90, 0.80, 0.70)
SEED = 0


def offdiag(c):
    return c[np.triu_indices_from(c, k=1)]


def summary(x):
    x = np.asarray(x)
    return {'n_pairs': int(x.size), 'mean': float(x.mean()), 'median': float(np.median(x)),
            'min': float(x.min()), 'max': float(x.max()),
            'frac_ge_0.9': float((x >= 0.9).mean()), 'frac_ge_0.8': float((x >= 0.8).mean())}


def jaccard(active):
    a = active.astype(float)
    inter = a.T @ a
    n = a.sum(0)
    return inter / (n[:, None] + n[None, :] - inter)


def greedy_clusters(corr, order, thr):
    """Seed = strongest remaining MIC feature; absorb every feature with r >= thr to it."""
    left, clusters = list(order), []
    while left:
        seed = left[0]
        members = [j for j in left if corr[seed, j] >= thr]
        clusters.append(members)
        left = [j for j in left if j not in members]
    return clusters


def pca_stats(x, y):
    z = (x - x.mean(0)) / x.std(0)
    u, s, _ = np.linalg.svd(z, full_matrices=False)
    var = s ** 2 / (s ** 2).sum()
    pc1 = u[:, 0] * s[0]
    return {'pc1_var': float(var[0]), 'pc1_to_pc5_var': float(var[:5].sum()),
            'participation_ratio': float(1 / (var ** 2).sum()), 'n_features': int(x.shape[1]),
            'abs_r_pc1_log10mic': float(abs(np.corrcoef(pc1, y)[0, 1]))}


def main():
    OUT.mkdir(exist_ok=True)
    data = pd.read_csv(DATASET)
    test = data[data['partition'] == 3]
    # activity is a positive affine transform of -log10(MIC) (see make_table4.py)
    log_mic = -test.set_index('sequence')['activity']
    assert log_mic.index.is_unique and len(log_mic) == 1048

    acts = pd.read_csv(ROOT / 'outputs/feature_activation_test_labels_cont.csv',
                       usecols=['feature_id', 'sequence', 'activation_level'])
    mat = acts.pivot(index='sequence', columns='feature_id', values='activation_level')
    mat = mat.loc[log_mic.index]
    assert not mat.isna().any().any()
    x_all, y = mat.to_numpy(), log_mic.to_numpy()
    fids = mat.columns.to_numpy()

    sd = x_all.std(0)
    keep = sd > 0
    x_all, fids, sd = x_all[:, keep], fids[keep], sd[keep]
    xc = x_all - x_all.mean(0)
    r_mic = (xc * (y - y.mean())[:, None]).sum(0) / (sd * y.std() * len(y))
    density = (x_all > 0).mean(0)

    gated = np.where(np.abs(r_mic) >= GATE)[0]
    gated = gated[np.argsort(-np.abs(r_mic[gated]))]
    top15_ids = pd.read_csv(TOP15)['SAE feature ID'].to_numpy()
    pos = {f: i for i, f in enumerate(fids)}
    top15 = np.array([pos[f] for f in top15_ids])
    assert set(top15) <= set(gated)

    # Baseline: non-gated features matched to the gated set's density distribution.
    rng = np.random.default_rng(SEED)
    pool = np.setdiff1d(np.where(np.abs(r_mic) < 0.10)[0], gated)
    bins = np.quantile(density[gated], np.linspace(0, 1, 6))
    base = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        want = ((density[gated] >= lo) & (density[gated] <= hi)).sum()
        cand = pool[(density[pool] >= lo) & (density[pool] <= hi)]
        base.extend(rng.choice(cand, size=min(want, cand.size), replace=False))
    base = np.unique(base)

    report = {'n_test_sequences': int(len(y)), 'n_nonconstant_features': int(len(fids)),
              'n_gated': int(len(gated)), 'gate_abs_r': GATE}
    sets = {'top15': top15, 'gated': gated, 'density_matched_baseline': base}
    for name, idx in sets.items():
        c = np.corrcoef(x_all[:, idx], rowvar=False)
        j = jaccard(x_all[:, idx] > 0)
        report[name] = {'n': int(len(idx)),
                        'density_median': float(np.median(density[idx])),
                        'pairwise_r': summary(offdiag(c)),
                        'pairwise_jaccard': summary(offdiag(j)),
                        'pca': pca_stats(x_all[:, idx], y)}
        if name != 'density_matched_baseline':
            report[name]['clusters'] = {}
            for thr in THRESHOLDS:
                cl = greedy_clusters(c, range(len(idx)), thr)
                report[name]['clusters'][str(thr)] = {
                    'n_clusters': len(cl), 'largest': max(map(len, cl)),
                    'singletons': sum(len(k) == 1 for k in cl)}
        if name == 'top15':
            pd.DataFrame(c, index=fids[idx], columns=fids[idx]).round(3).to_csv(
                OUT / 'top15_activation_correlation.csv')
            pd.DataFrame(j, index=fids[idx], columns=fids[idx]).round(3).to_csv(
                OUT / 'top15_active_set_jaccard.csv')

    # Per-gated-feature cluster membership at r >= 0.8, seeds ordered by |r_MIC|.
    c = np.corrcoef(x_all[:, gated], rowvar=False)
    rows = []
    for k, members in enumerate(greedy_clusters(c, range(len(gated)), 0.8)):
        for m in members:
            g = gated[m]
            rows.append({'cluster': k, 'is_seed': m == members[0], 'feature_id': int(fids[g]),
                         'r_log10_mic': round(float(r_mic[g]), 4),
                         'test_active_frac': round(float(density[g]), 4),
                         'r_with_seed': round(float(c[members[0], m]), 4),
                         'in_table4_top15': bool(fids[g] in set(top15_ids))})
    pd.DataFrame(rows).to_csv(OUT / 'gated_clusters_r0.8.csv', index=False)

    (OUT / 'redundancy_report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
