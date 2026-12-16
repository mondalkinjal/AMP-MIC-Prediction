#!/usr/bin/env python3
"""Baseline a_bar_j of the motif surrogate model, and the '-' motifs that sit on it.

Enrichment(m) = mean activation over peptides containing m  -  a_bar_j, where
a_bar_j is the mean train+val activation of feature j (zeros included). The
lowest possible enrichment is therefore -a_bar_j, reached by a motif whose
peptides all leave the feature off. So a_bar_j = -(min enrichment), and that
minimum must be the same for k = 3, 4, 5; this script checks both, then counts
how many retained negative motifs per feature sit exactly on the floor.
"""
import numpy as np
import pandas as pd

SAE = '/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/biohub300_sae'
TABLE4 = [5585, 4573, 529, 552, 3005, 3400, 5197, 6385,
          5472, 7589, 7352, 7252, 6057, 5283, 1731, 1815]

ev = pd.read_csv(f'{SAE}/motif_biology_outputs/motif_feature_evidence.csv')

floor = ev.groupby(['feature_id', 'k']).enrichment.min().unstack('k')
spread = (floor.max(axis=1) - floor.min(axis=1)).max()
print(f'largest difference in floor across k = 3, 4, 5: {spread:.2e}')
abar = -floor.mean(axis=1)

neg = ev[ev.enrichment < 0].copy()
neg['on_floor'] = np.isclose(neg.enrichment, -neg.feature_id.map(abar), atol=1e-9)
on = neg.groupby('feature_id').on_floor.agg(['sum', 'size'])

print('\nTable 4 features')
for f in TABLE4:
    print(f'  {f:>5}  a_bar = {abar[f]:.3f}   '
          f'negative motifs on floor: {on.loc[f, "sum"]} of {on.loc[f, "size"]}')
print(f'\nall {len(abar)} features: median a_bar = {abar.median():.4f}, '
      f'range {abar.min():.4f} to {abar.max():.4f}')
