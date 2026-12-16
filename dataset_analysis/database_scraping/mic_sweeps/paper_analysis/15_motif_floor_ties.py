#!/usr/bin/env python3
"""Floor ties in the negative motif enrichments, and Table 5(a) without them.

A k-mer whose sequences all leave feature j silent has Enrichment = -a_bar_j
exactly, so every such k-mer ties at that floor. Selecting "the 25 most
negatively enriched" then picks among the tied ones by the alphabetical
tiebreak, which is why the '-' motifs of Table 4 are A-rich and shared across
features (J.B.K. comment, 2026-10-13). This script reports the tie rate,
reproduces Table 5(a) as published, and recomputes it with floor-tied rows
removed. Writes results/motif_physchem_no_floor.csv.
"""
import os
import numpy as np
import pandas as pd

SAE = '/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/biohub300_sae'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
D = ["net_charge", "charge_per_residue", "cationic_fraction", "eisenberg_hydrophobicity",
     "boman_index", "kyte_doolittle_hydropathy", "aliphatic_index", "anionic_fraction",
     "aliphatic_fraction", "has_glycine", "has_proline", "has_cysteine", "aromatic_fraction"]

ev = pd.read_csv(f'{SAE}/motif_biology_outputs/motif_feature_evidence.csv')
atlas = pd.read_csv(f'{SAE}/motif_biology_outputs/motif_biology_atlas.csv')

neg = ev.enrichment < 0
floor = ev[neg].groupby(['feature_id', 'k']).enrichment.transform('min')
at_floor = pd.Series(False, index=ev.index)
at_floor[neg] = np.isclose(ev.loc[neg, 'enrichment'], floor, atol=1e-9)
n_at_floor = at_floor.groupby([ev.feature_id, ev.k]).transform('sum')
ev['floor_tie'] = at_floor & (n_at_floor >= 2)

print(f'retained rows {len(ev)}; negative {neg.sum()}; floor-tied {ev.floor_tie.sum()} '
      f'({ev.floor_tie[neg].mean():.1%} of negative rows)')
print('first letter, negative rows:', ev[neg].motif.str[0].value_counts(normalize=True).head(3).round(3).to_dict())
print('first letter, positive rows:', ev[~neg].motif.str[0].value_counts(normalize=True).head(3).round(3).to_dict())


def table(e):
    p = e.groupby('motif').potency_effect.mean().rename('eff').reset_index()
    p = p[p.eff != 0].merge(atlas, on='motif', how='left')
    low = p.eff > 0
    rows = []
    for d in D:
        a, b = p.loc[low, d].dropna(), p.loc[~low, d].dropna()
        sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
        rows.append({'descriptor': d, 'mean_lowers_MIC': a.mean(), 'mean_raises_MIC': b.mean(),
                     'cohens_d': (a.mean() - b.mean()) / sp, 'n_lowers': len(a), 'n_raises': len(b)})
    return pd.DataFrame(rows)


pub, fix = table(ev), table(ev[~ev.floor_tie])
print('\npublished n =', pub.n_lowers[0], '/', pub.n_raises[0], '  no-floor n =', fix.n_lowers[0], '/', fix.n_raises[0])
print(pd.DataFrame({'descriptor': pub.descriptor, 'd_published': pub.cohens_d.round(3),
                    'low': fix.mean_lowers_MIC.round(3), 'raise': fix.mean_raises_MIC.round(3),
                    'd_no_floor': fix.cohens_d.round(3)}).to_string(index=False))
os.makedirs(OUT, exist_ok=True)
fix.to_csv(f'{OUT}/motif_physchem_no_floor.csv', index=False)
