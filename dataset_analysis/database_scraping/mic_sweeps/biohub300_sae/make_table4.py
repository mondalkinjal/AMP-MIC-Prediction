#!/usr/bin/env python3
"""Build the 15-feature manuscript table from installed SAE outputs (stdlib only)."""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INTERP = ROOT / 'sae_interpretability_outputs'
DATASET = ROOT.parent.parent / 'mic_pipeline/out/Ecoli_MIC_censored.csv'
OUT = ROOT / 'table4_revision'


def read_csv(path):
    with path.open(newline='') as handle:
        yield from csv.DictReader(handle)


def descriptor_label(name):
    labels = {'log_length': 'log length',
              'hydrophobic_moment_helix': 'helical hydrophobic moment',
              'hydrophobic_moment_sheet': 'sheet hydrophobic moment',
              'average_hydrophobicity': 'mean hydrophobicity',
              'net_charge_per_residue': 'charge per residue'}
    if name in labels:
        return labels[name]
    if name.startswith('aa_'):
        return name[3:-9] + ' fraction'
    if name.startswith('group_'):
        return name[6:-9] + ' fraction'
    return name


def main():
    labels = {}
    for row in read_csv(DATASET):
        if int(row['partition']) == 3:
            assert row['sequence'] not in labels, 'Duplicate test sequence'
            labels[row['sequence']] = float(row['activity'])
    assert len(labels) == 1048
    explanations = {int(r['feature_id']): r for r in read_csv(
        INTERP / 'sae_feature_explanations_with_components_and_trainval_activity.csv')}

    # Online covariance over ALL test sequences, including zero activation.
    # activity is a positive affine transform of -log10(MIC), so negate r.
    stats = {}
    seen = set()
    previous = None
    for row in read_csv(ROOT / 'outputs/feature_activation_test_labels_cont.csv'):
        fid = int(row['feature_id'])
        if fid != previous:
            if previous is not None:
                assert len(seen) == len(labels), 'Incomplete feature test partition'
            assert fid not in stats, 'Expected contiguous feature records'
            seen = set()
            previous = fid
        seq = row['sequence']
        assert seq in labels and seq not in seen
        assert row['split'] == 'test'
        seen.add(seq)
        x, y = float(row['activation_level']), labels[seq]
        assert math.isfinite(x) and math.isfinite(y)
        s = stats.setdefault(fid, [0, 0., 0., 0., 0., 0., 0])
        s[0] += 1
        dx, dy = x - s[1], y - s[2]
        s[1] += dx / s[0]
        s[2] += dy / s[0]
        s[3] += dx * (x - s[1])
        s[4] += dy * (y - s[2])
        s[5] += dx * (y - s[2])
        s[6] += int(x > 0)
    assert len(seen) == len(labels)
    ranked = []
    for fid, s in stats.items():
        assert s[0] == len(labels)
        if s[3] > 0 and s[4] > 0:
            r = -s[5] / math.sqrt(s[3] * s[4])
            ranked.append((fid, r))
    ranked.sort(key=lambda pair: (-abs(pair[1]), pair[0]))
    selected = ranked[:15]
    selected_ids = {fid for fid, _ in selected}
    assert len(selected_ids) == 15

    motifs = defaultdict(list)
    for row in read_csv(ROOT / 'motif_biology_outputs/motif_feature_evidence.csv'):
        fid = int(row['feature_id'])
        if fid in selected_ids:
            motifs[(fid, int(row['k']))].append(row)
    weights = defaultdict(list)
    for row in read_csv(INTERP / 'physicochemical_feature_weights.csv'):
        fid = int(row['feature_id'])
        if fid in selected_ids:
            weights[fid].append((row['descriptor'], float(row['standardised_weight'])))

    columns = ['Rank', 'SAE feature ID', 'Active on test (%)',
               'Pearson r with log10 MIC', 'Associated motifs (+ / - activation)',
               'Physicochemical descriptors (signed coefficient)',
               'Explanation fidelity (ensemble r)']
    rows, detail = [], []
    for rank, (fid, r) in enumerate(selected, 1):
        source = explanations[fid]
        # Validate direct recomputation against the existing strength statistic.
        assert abs(abs(r) - abs(float(source['mic_to_sae_test_pcc']))) < 1e-6
        active = 100 * stats[fid][6] / len(labels)
        assert abs(active - float(source['test_active_percentage'].rstrip('%'))) <= .0051
        motif_parts, motif_detail = [], []
        for sign, symbol in [(1, '+'), (-1, '-')]:
            chosen = []
            for k in (3, 4, 5):
                candidates = [m for m in motifs[(fid, k)]
                              if sign * float(m['enrichment_z']) > 0]
                assert candidates, (fid, k, sign)
                candidates.sort(key=lambda m: (-sign * float(m['enrichment_z']), m['motif']))
                best = candidates[0]
                chosen.append(best['motif'])
                motif_detail.append(best)
            motif_parts.append(symbol + ': ' + ', '.join(chosen))
        top_weights = sorted(weights[fid], key=lambda pair: (-abs(pair[1]), pair[0]))[:4]
        prop_text = '; '.join('{} ({:+.3f})'.format(descriptor_label(d), w)
                              for d, w in top_weights)
        row = [rank, fid, '{:.2f}'.format(active), '{:+.3f}'.format(r),
               '; '.join(motif_parts), prop_text, '{:.3f}'.format(float(source['ensemble_corr']))]
        rows.append(row)
        detail.append({'rank': rank, 'feature_id': fid, 'test_active_count': stats[fid][6],
                       'test_total': len(labels), 'test_active_percentage': active,
                       'direct_test_r_log10_mic': r,
                       'motif_evidence': motif_detail, 'top_descriptor_coefficients': top_weights,
                       'surrogate_correlations': {k: float(source[k]) for k in
                           ('ensemble_corr', 'motif_k3_corr', 'motif_k4_corr',
                            'motif_k5_corr', 'physicochemical_corr')}})

    caption = ('Table 5. The 15 SAE features most strongly associated with measured '
               'E. coli MIC in the test partition, ranked by absolute Pearson correlation '
               'between feature activation and log10(MIC).')
    notes = [
        'Test activity is 100 times the number of sequences with activation > 0 divided by '
        'all 1,048 test sequences. Correlations also include all test sequences, including zeros.',
        'Negative MIC correlation means higher activation accompanies lower MIC (greater potency). '
        'The dataset activity target is a positive affine transformation of -log10(MIC); '
        'the reported correlation is the negative of the directly computed activation-activity correlation.',
        'Motifs are listed in length order 3, 4, 5. For each length, + and - identify the strongest '
        'positive and negative activation enrichment in the retained per-feature evidence, respectively. '
        'Selection uses full-precision enrichment_z, with alphabetical tie-breaking. Motifs were '
        'required by the existing pipeline to occur in at least five training sequences. These are '
        'representative associations, not consensus motifs or demonstrated causal effects; tied motifs '
        'are not uniquely defining patterns.',
        'Four physicochemical coefficients with largest absolute magnitude are shown for each feature. '
        'Coefficients are changes in fitted activation per one training standard deviation of a '
        'descriptor, conditional on the other descriptors in the ridge surrogate. Their signs refer '
        'to activation, not MIC. The activation response is not additionally standardized here.',
        'Explanation fidelity is the test Pearson correlation between the ensemble surrogate prediction '
        'and observed activation; it is distinct from MIC association. Motifs and descriptor models '
        'were fitted on train + validation. Individual surrogate fidelities and exact selected motif '
        'scores are retained in table4_top15_provenance.json.',
        'This is a descriptive ranking on the existing test partition, which also contributed to SAE '
        'configuration selection; it is not an independent confirmatory evaluation. All 15 leading '
        'features have negative MIC correlations. Their overlapping descriptor profiles do not '
        'establish 15 independent biological mechanisms.',
    ]
    OUT.mkdir(exist_ok=True)
    with (OUT / 'table4_top15.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)
    md = caption + '\n\n|' + '|'.join(columns) + '|\n|' + '|'.join(['---']*7) + '|\n'
    md += '\n'.join('|' + '|'.join(map(str, row)) + '|' for row in rows)
    md += '\n\n' + '\n\n'.join(notes) + '\n'
    (OUT / 'table4_top15.md').write_text(md)

    def tex_escape(value):
        return str(value).replace('&', r'\&').replace('%', r'\%').replace('_', r'\_')

    tex = ('% Include with \\input; requires booktabs, tabularx, array, pdflscape.\n'
           '\\begin{landscape}\n\\begin{table}[p]\n\\centering\n\\scriptsize\n'
           '\\caption{' + caption.replace('Table 5. ', '') + '}\n'
           '\\label{tab:sae_top15}\n\\setlength{\\tabcolsep}{3pt}\n'
           '\\renewcommand{\\arraystretch}{1.2}\n'
           '\\begin{tabularx}{\\linewidth}{rrcc>{\\raggedright\\arraybackslash}X'
           '>{\\raggedright\\arraybackslash}Xc}\n\\toprule\n'
           'Rank & Feature & Active (\\%) & $r_{\\log_{10}\\mathrm{MIC}}$ & '
           'Associated motifs ($+/-$ activation) & Physicochemical coefficients & Ensemble $r$ \\\\\n'
           '\\midrule\n')
    tex += '\n'.join(' & '.join(tex_escape(cell) for cell in row) + r' \\' for row in rows)
    tex += '\n\\bottomrule\n\\end{tabularx}\n\\par\\smallskip\n'
    tex += '\\begin{minipage}{\\linewidth}\n\\scriptsize\n'
    tex += '\n\\par\n'.join(tex_escape(note) for note in notes)
    tex += '\n\\end{minipage}\n\\end{table}\n\\end{landscape}\n'
    (OUT / 'table4_top15.tex').write_text(tex)
    provenance = {'caption': caption, 'notes': notes, 'dataset': str(DATASET),
                  'feature_records_checked': len(stats), 'defined_correlations': len(ranked),
                  'selection': 'Top 15 across all exported features by descending absolute direct test Pearson r',
                  'sources': ['outputs/feature_activation_test_labels_cont.csv',
                              'sae_interpretability_outputs/sae_feature_explanations_with_components_and_trainval_activity.csv',
                              'sae_interpretability_outputs/physicochemical_feature_weights.csv',
                              'motif_biology_outputs/motif_feature_evidence.csv'],
                  'features': detail}
    (OUT / 'table4_top15_provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(md)
    print('Verified {} feature records and {} defined direct correlations.'.format(len(stats), len(ranked)))


if __name__ == '__main__':
    main()
