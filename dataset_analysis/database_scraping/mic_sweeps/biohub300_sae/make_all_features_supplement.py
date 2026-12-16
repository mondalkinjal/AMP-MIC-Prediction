#!/usr/bin/env python3
"""Rebuild the supplementary workbook with every SAE dictionary feature."""
import csv
import json
import math
import re
import zipfile
from collections import defaultdict
from xml.etree import ElementTree as ET

from make_table4 import ROOT, INTERP, DATASET, OUT, read_csv, descriptor_label
from make_table4_excel import NS, cell, sheet, row, finish_sheet


def compute_stats():
    labels = {}
    for item in read_csv(DATASET):
        if int(item['partition']) == 3:
            assert item['sequence'] not in labels
            labels[item['sequence']] = float(item['activity'])
    stats, seen, previous = {}, set(), None
    for item in read_csv(ROOT / 'outputs/feature_activation_test_labels_cont.csv'):
        fid = int(item['feature_id'])
        if fid != previous:
            if previous is not None:
                assert seen == set(labels)
            assert fid not in stats
            previous, seen = fid, set()
        sequence = item['sequence']
        assert sequence in labels and sequence not in seen and item['split'] == 'test'
        seen.add(sequence)
        x, y = float(item['activation_level']), labels[sequence]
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
    assert seen == set(labels)
    assert all(s[0] == len(labels) for s in stats.values())
    return stats, len(labels)


def motif_summary(source):
    parts = []
    for sign, tail in [('+', 'high'), ('-', 'low')]:
        motifs = []
        for k in (3, 4, 5):
            tokens = re.findall(r'([A-Z]+)\(([+-])[0-9.]+\)', source['k{}_{}_motifs'.format(k, tail)])
            candidates = [motif for motif, polarity in tokens if polarity == sign]
            motifs.append(candidates[0] if candidates else 'not reported')
        parts.append(sign + ': ' + ', '.join(motifs))
    return '\n'.join(parts)


def main():
    explanations = {int(r['feature_id']): r for r in read_csv(
        INTERP / 'sae_feature_explanations_with_components_and_trainval_activity.csv')}
    width = json.loads((ROOT / 'sae_output/esm_jumprelu_sae_biohub300_selected/cfg.json').read_text())['d_sae']
    stats, test_n = compute_stats()
    assert set(stats) == set(explanations)
    correlations = {fid: -s[5] / math.sqrt(s[3] * s[4])
                    for fid, s in stats.items() if s[3] > 0 and s[4] > 0}
    ranked = sorted(correlations, key=lambda fid: (-abs(correlations[fid]), fid))
    constant = sorted(set(stats) - set(correlations))
    missing = sorted(set(range(width)) - set(stats))
    order = ranked + constant + missing
    assert len(order) == len(set(order)) == width
    assert all(0 <= fid < width for fid in order)
    for fid, r in correlations.items():
        stored = explanations[fid]['mic_to_sae_test_pcc']
        if stored:
            assert abs(abs(r) - abs(float(stored))) < 1e-6
    prior = json.loads((OUT / 'table4_top15_provenance.json').read_text())['features']
    assert ranked[:15] == [f['feature_id'] for f in prior]
    weights = defaultdict(list)
    for item in read_csv(INTERP / 'physicochemical_feature_weights.csv'):
        weights[int(item['feature_id'])].append((item['descriptor'], float(item['standardised_weight'])))

    headers = ['Rank', 'SAE feature ID', 'Active on test (%)', 'Correlation with log10 MIC (r)',
               'Associated motifs', 'Physicochemical descriptors (signed coefficients)',
               'Explanation fidelity (ensemble r)']
    last_row = width + 4
    main_sheet, data = sheet([9, 15, 20, 28, 47, 57, 26], 'G' + str(last_row),
        {'xSplit': '2', 'ySplit': '4', 'topLeftCell': 'C5', 'activePane': 'bottomRight', 'state': 'frozen'})
    cell(row(data, 1, 32), 'A1', 'Supplementary Table S1. All SAE features ranked by MIC association', 1)
    subtitle = ('{:,} dictionary features | {:,} ranked by absolute correlation | {:,} undefined '
                '| {:,} not exported | {:,} test sequences').format(width, len(ranked), len(constant), len(missing), test_n)
    cell(row(data, 2, 34), 'A2', subtitle, 2)
    header = row(data, 4, 42)
    for letter, value in zip('ABCDEFG', headers):
        cell(header, letter + '4', value, 3)
    csv_rows = []
    for index, fid in enumerate(order, 5):
        source = explanations.get(fid)
        if source:
            active = stats[fid][6] / test_n
            assert abs(100 * active - float(source['test_active_percentage'].rstrip('%'))) <= .0051
            top = sorted(weights[fid], key=lambda pair: (-abs(pair[1]), pair[0]))[:4]
            assert len(top) == 4
            # Significant figures retain useful precision for sparsely active features.
            descriptors = '\n'.join('{} ({:+.4g})'.format(descriptor_label(name), value) for name, value in top)
            fidelity = float(source['ensemble_corr']) if source['ensemble_corr'] else 'Undefined'
            values = [index - 4 if fid in correlations else 'Unranked', fid, active,
                      correlations.get(fid, 'Undefined (constant activation)'),
                      motif_summary(source), descriptors, fidelity]
        else:
            values = ['Unranked', fid, 'Not exported', 'Not available',
                      'Not available', 'Not available', 'Not available']
        shade = (index - 5) % 2
        output_row = row(data, index, 76 if source else 30)
        styles = [6 + shade, 6 + shade, 8 + shade, 10 + shade, 4 + shade, 4 + shade, 14 + shade]
        for letter, value, style in zip('ABCDEFG', values, styles):
            cell(output_row, letter + str(index), value, style)
        csv_values = list(values)
        if isinstance(csv_values[2], float):
            csv_values[2] *= 100
        csv_rows.append(csv_values)
    finish_sheet(main_sheet, ['A1:G1', 'A2:G2'], 'A4:G' + str(last_row))

    notes = [
        ('Scope', subtitle + '. All dictionary IDs are included exactly once; no MIC-correlation gate or top-N cutoff is applied.'),
        ('Ranking', 'Descending absolute direct Pearson correlation of test activation with log10 MIC, '
         'using unrounded values; exact ties use feature ID. The displayed correlation retains its sign. '
         'Features with undefined correlations appear after ranked features, followed by features not exported.'),
        ('Correlation direction', 'Negative r: higher activation accompanies lower MIC (greater potency). '
         'Positive r: higher activation accompanies higher MIC. The dataset activity is a positive affine '
         'transformation of -log10 MIC; the reported r is the negative of direct activation-activity correlation.'),
        ('Test activity', '100 times the number of sequences with activation > 0 divided by all {:,} test '
         'sequences. Both activity percentages and correlations include inactive sequences. Numeric '
         'percentages and correlations retain full precision in Excel.'.format(test_n)),
        ('Undefined vs unavailable', '{:,} exported features have constant test activation, so Pearson '
         'correlation is undefined, not zero. The other {:,} dictionary IDs lack activation exports; '
         'their activity and correlations are not inferred. These categories receive no numeric rank.'
         .format(len(constant), len(missing))),
        ('Motifs', 'For each sign, one motif is shown at lengths 3, 4, and 5, in that order. The first '
         'motif with the corresponding enrichment sign in each length-specific high/low list is taken '
         'from the exported per-feature explanation, preserving the exporter ordering of ties. '
         'Not reported means no motif with that sign appears in that list.'),
        ('Motif signs', '+ and - mean higher and lower feature activation, respectively, not direct MIC '
         'effects. The exports round enrichment values, including small values to signed zero; the '
         'exported sign is preserved. These are representative associations, not unique consensus motifs '
         'or evidence that inserting a motif changes MIC. Unlike the earlier 15-row draft, this workbook '
         'uses the same motif-summary source for every exported feature.'),
        ('Physicochemical descriptors', 'Four descriptors with largest absolute ridge coefficients. '
         'Each coefficient is the fitted activation change per one training standard deviation of the '
         'descriptor, conditional on the other descriptors. The activation response was not additionally '
         'standardized. Signs refer to activation, not MIC. Four significant figures are displayed to '
         'avoid rounding small coefficients to zero.'),
        ('Descriptor labels', 'Single-letter labels are standard amino-acid fractions; multi-letter labels '
         'are residue-group fractions. Log length is the log-transformed sequence length. Helical and '
         'sheet hydrophobic moments correspond to the existing 100-degree and 180-degree descriptors.'),
        ('Explanation fidelity', 'Test Pearson correlation between ensemble surrogate predictions and '
         'observed feature activation; this differs from MIC correlation. Undefined denotes no reported '
         'correlation, including constant test activation. A motif or descriptor listing alone does not '
         'establish good test fidelity.'),
        ('Fitting and interpretation', 'Motif and physicochemical surrogates were fitted on train + '
         'validation. This workbook describes associations on the existing test partition, which also '
         'contributed to SAE configuration selection. It is not an independent confirmatory evaluation.'),
        ('Sources', 'Feature activation test labels; per-feature explanations with components and activity; '
         'physicochemical feature weights; selected SAE configuration. The signed MIC correlations and '
         'test activity percentages were recomputed directly and checked against existing summaries.'),
    ]
    notes_sheet, notes_data = sheet([33, 122], 'B' + str(len(notes) + 4),
        {'ySplit': '4', 'topLeftCell': 'A5', 'activePane': 'bottomLeft', 'state': 'frozen'})
    cell(row(notes_data, 1, 32), 'A1', 'Supplementary Table S1. Definitions and methods', 1)
    cell(row(notes_data, 2, 32), 'A2', 'Complete dictionary; strongest absolute MIC associations first.', 2)
    header = row(notes_data, 4, 28)
    cell(header, 'A4', 'Item', 3)
    cell(header, 'B4', 'Definition / method', 3)
    for index, (label, description) in enumerate(notes, 5):
        item = row(notes_data, index, max(48, 16 * (len(description) // 110 + 2)))
        cell(item, 'A' + str(index), label, 12)
        cell(item, 'B' + str(index), description, 13)
    finish_sheet(notes_sheet, ['A1:B1', 'A2:B2'])

    # Reuse the already validated workbook package and styles, replacing its data sheets.
    template = OUT / 'Table_S1_SAE_features.xlsx'
    with zipfile.ZipFile(str(template)) as archive:
        parts = {name: archive.read(name) for name in archive.namelist()}
    for number, tree in [(1, main_sheet), (2, notes_sheet)]:
        parts['xl/worksheets/sheet{}.xml'.format(number)] = (
            b'<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(tree, encoding='utf-8'))
    output = OUT / 'Table_S1_all_SAE_features.xlsx'
    with zipfile.ZipFile(str(output), 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, content in parts.items():
            archive.writestr(name, content)
    with zipfile.ZipFile(str(output)) as archive:
        assert archive.testzip() is None
        for name in archive.namelist():
            ET.fromstring(archive.read(name))
        ns = {'s': NS}
        parsed = ET.fromstring(archive.read('xl/worksheets/sheet1.xml'))
        records = parsed.findall('s:sheetData/s:row', ns)[3:]
        assert len(records) == width
        for record, fid in zip(records, order):
            cells = record.findall('s:c', ns)
            assert len(cells) == 7
            assert int(cells[1].find('s:v', ns).text) == fid
            if fid in correlations:
                assert float(cells[3].find('s:v', ns).text) == correlations[fid]
        assert all(abs(correlations[a]) >= abs(correlations[b]) for a, b in zip(ranked, ranked[1:]))
    # Correct the originally linked supplementary filename as well.
    template.write_bytes(output.read_bytes())
    with (OUT / 'Table_S1_all_SAE_features.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(csv_rows)
    summary = {'dictionary_features': width, 'exported_features': len(stats),
               'ranked_features': len(ranked), 'constant_test_features': len(constant),
               'not_exported_features': len(missing), 'test_sequences': test_n,
               'ranking': 'Descending absolute direct test Pearson r with log10 MIC; signed r displayed',
               'output': output.name}
    (OUT / 'Table_S1_all_SAE_features_validation.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
