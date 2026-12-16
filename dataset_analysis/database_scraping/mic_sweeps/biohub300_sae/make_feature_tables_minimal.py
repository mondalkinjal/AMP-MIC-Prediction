"""Build the main top-15 and remaining-feature CSVs from original pipeline data.

Requires pandas and numpy (source env.sh regression).
Blank correlations mean undefined/not exported, not zero.
"""
import csv
import json
import re
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
INTERP = ROOT / 'sae_interpretability_outputs'
data = pd.read_csv(ROOT.parent.parent / 'mic_pipeline/out/Ecoli_MIC_censored.csv')
test = data.loc[data.partition == 3, ['sequence', 'activity']]
assert test.sequence.is_unique
labels = test.set_index('sequence').activity.to_dict()
explanations = pd.read_csv(INTERP / 'sae_feature_explanations_with_components_and_trainval_activity.csv').set_index('feature_id')
weights = pd.read_csv(INTERP / 'physicochemical_feature_weights.csv')
evidence = pd.read_csv(ROOT / 'motif_biology_outputs/motif_feature_evidence.csv')
width = json.loads((ROOT / 'sae_output/esm_jumprelu_sae_biohub300_selected/cfg.json').read_text())['d_sae']

# The original export is grouped by feature. Read one feature at a time.
# activity is a positive affine transform of -log10(MIC), hence the minus sign.
records = []
with (ROOT / 'outputs/feature_activation_test_labels_cont.csv').open() as handle:
    for fid, rows in groupby(csv.DictReader(handle), key=lambda r: int(r['feature_id'])):
        rows = list(rows)
        assert len(rows) == len(labels) and {r['sequence'] for r in rows} == set(labels)
        a = np.array([float(r['activation_level']) for r in rows])
        y = np.array([labels[r['sequence']] for r in rows])
        r = -np.corrcoef(a, y)[0, 1] if np.ptp(a) > 0 else np.nan
        records.append((fid, 100 * np.mean(a > 0), r))

table = pd.DataFrame(records, columns=['feature_id', 'test_active_percentage', 'r_log10_mic']).set_index('feature_id')
assert table.index.is_unique and set(table.index) == set(explanations.index)
table = table.reindex(range(width))  # Include dictionary IDs absent from the export.
table = table.join(explanations[['ensemble_corr']])
table['abs_r'] = table.r_log10_mic.abs()
table['not_exported'] = table.test_active_percentage.isna()
table = table.sort_values(['not_exported', 'abs_r'], ascending=[True, False], kind='stable')
table['rank'] = pd.array(range(1, len(table) + 1), dtype='Int64')
table.loc[table.r_log10_mic.isna(), 'rank'] = pd.NA
top_ids = set(table.index[:15])

# Main table: strongest retained enrichment for each sign and k; alphabetical ties.
# Supplement: first matching sign in each original high/low motif summary.
def motif_text(fid):
    if fid not in explanations.index:
        return 'Not exported'
    parts = []
    for sign, tail in [('+', 'high'), ('-', 'low')]:
        selected = []
        for k in (3, 4, 5):
            if fid in top_ids:
                rows = evidence[(evidence.feature_id == fid) & (evidence.k == k)]
                rows = rows[rows.enrichment_z > 0] if sign == '+' else rows[rows.enrichment_z < 0]
                rows = rows.sort_values(['enrichment_z', 'motif'], ascending=[sign == '-', True])
                motif = rows.iloc[0].motif if len(rows) else 'Not reported'
            else:
                text = explanations.loc[fid, f'k{k}_{tail}_motifs']
                matches = re.findall(r'([A-Z]+)\(([+-])[0-9.]+\)', str(text))
                motif = next((m for m, s in matches if s == sign), 'Not reported')
            selected.append(motif)
        parts.append(sign + ': ' + ', '.join(selected))  # Length order: 3, 4, 5.
    return '; '.join(parts)

# Four largest absolute descriptor coefficients, preserving their activation signs.
weights['abs_weight'] = weights.standardised_weight.abs()
weights = weights.sort_values(['feature_id', 'abs_weight', 'descriptor'], ascending=[True, False, True])
descriptors = {}
for fid, rows in weights.groupby('feature_id'):
    descriptors[fid] = '; '.join(f'{r.descriptor} ({r.standardised_weight:+.6g})' for r in rows.head(4).itertuples())
table['motifs'] = [motif_text(fid) for fid in table.index]
table['physicochemical_descriptors'] = table.index.map(descriptors).fillna('Not exported')

# Keep numeric values unrounded. Main + supplement cover the dictionary once.
table = table.reset_index()[['rank', 'feature_id', 'test_active_percentage', 'r_log10_mic',
                            'motifs', 'physicochemical_descriptors', 'ensemble_corr']]
output = ROOT / 'minimal_feature_tables'
output.mkdir(exist_ok=True)
table.iloc[:15].to_csv(output / 'main_top15.csv', index=False)
table.iloc[15:].to_csv(output / 'supplement_remaining.csv', index=False)
print(f'Saved 15 main-table rows and {len(table) - 15} supplementary rows in {output}')
