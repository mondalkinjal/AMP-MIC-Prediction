#!/usr/bin/env python3
"""Independently audit feature tables against earlier pipeline outputs; no refitting."""
import csv
import itertools
import json
import math
import re
import zipfile
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'table4_revision'
INTERP = ROOT / 'sae_interpretability_outputs'
DATASET = ROOT.parent.parent / 'mic_pipeline/out/Ecoli_MIC_censored.csv'


def read(path):
    with path.open(newline='') as handle:
        yield from csv.DictReader(handle)


def close(a, b, tolerance=1e-9):
    assert math.isfinite(float(a)) and math.isfinite(float(b))
    assert abs(float(a) - float(b)) <= tolerance, (a, b, tolerance)


def main():
    original = {int(r['feature_id']): r for r in read(INTERP / 'sae_feature_explanations_with_components_and_trainval_activity.csv')}
    activity = {int(r['feature_id']): r for r in read(INTERP / 'minimal_feature_correlations_with_components_and_test_activity.csv')}
    labels = {}
    for item in read(DATASET):
        if int(item['partition']) == 3:
            assert item['sequence'] not in labels
            labels[item['sequence']] = float(item['activity'])
    full = list(read(OUT / 'Table_S1_all_SAE_features.csv'))
    supplementary = list(read(OUT / 'Table_S1_remaining_SAE_features.csv'))
    main_rows = list(read(OUT / 'table4_top15.csv'))
    main_ids = [int(r['SAE feature ID']) for r in main_rows]
    sup_ids = {int(r['SAE feature ID']) for r in supplementary}
    assert len(main_rows) == 15 and len(supplementary) == len(sup_ids) == 7665
    assert set(main_ids).isdisjoint(sup_ids)
    assert set(main_ids) | sup_ids == set(range(7680))
    full_by_id = {int(r['SAE feature ID']): r for r in full}
    assert len(full) == len(full_by_id) == 7680

    # Two-pass centered sums, independent of the table builders' online covariance.
    verified = {}
    for fid_text, group in itertools.groupby(read(ROOT / 'outputs/feature_activation_test_labels_cont.csv'),
                                            key=lambda r: r['feature_id']):
        fid = int(fid_text)
        assert fid not in verified
        records = list(group)
        assert len(records) == len(labels) == 1048
        assert {r['sequence'] for r in records} == set(labels)
        x = [float(r['activation_level']) for r in records]
        y = [labels[r['sequence']] for r in records]
        active = sum(value > 0 for value in x)
        mx, my = math.fsum(x) / len(x), math.fsum(y) / len(y)
        dx, dy = [v - mx for v in x], [v - my for v in y]
        vx, vy = math.fsum(v*v for v in dx), math.fsum(v*v for v in dy)
        corr = -math.fsum(a*b for a, b in zip(dx, dy)) / math.sqrt(vx*vy) if vx and vy else None
        old = activity[fid]
        assert active == int(old['test_active_sequence_count'])
        assert len(x) == int(old['test_total_sequences'])
        pct = 100 * active / len(x)
        close(pct, old['test_active_percentage'])
        close(pct, full_by_id[fid]['Active on test (%)'])
        if corr is None:
            assert full_by_id[fid]['Correlation with log10 MIC (r)'] == 'Undefined (constant activation)'
        else:
            close(corr, full_by_id[fid]['Correlation with log10 MIC (r)'])
            close(abs(corr), abs(float(original[fid]['mic_to_sae_test_pcc'])), 0.00000051)
        fidelity = original[fid]['ensemble_corr']
        if fidelity:
            close(fidelity, full_by_id[fid]['Explanation fidelity (ensemble r)'])
        else:
            assert full_by_id[fid]['Explanation fidelity (ensemble r)'] == 'Undefined'
        verified[fid] = {'correlation': corr, 'active_count': active, 'percentage': pct}
    defined = [fid for fid, v in verified.items() if v['correlation'] is not None]
    ranked = sorted(defined, key=lambda fid: (-abs(verified[fid]['correlation']), fid))
    # Floating-point ties can change order below display precision: validate monotonicity with tolerance.
    published = [int(r['SAE feature ID']) for r in full if r['Rank'] != 'Unranked']
    assert set(published) == set(defined)
    assert all(abs(verified[a]['correlation']) + 1e-12 >= abs(verified[b]['correlation'])
               for a, b in zip(published, published[1:]))
    assert ranked[:15] == main_ids

    weights = defaultdict(list)
    for item in read(INTERP / 'physicochemical_feature_weights.csv'):
        weights[int(item['feature_id'])].append((item['descriptor'], float(item['standardised_weight'])))
    def display_name(name):
        special = {'log_length': 'log length', 'hydrophobic_moment_helix': 'helical hydrophobic moment',
                   'hydrophobic_moment_sheet': 'sheet hydrophobic moment', 'average_hydrophobicity': 'mean hydrophobicity',
                   'net_charge_per_residue': 'charge per residue'}
        if name in special:
            return special[name]
        return re.sub(r'^(aa_|group_)', '', name).replace('_fraction', ' fraction')
    for fid in verified:
        top = sorted(weights[fid], key=lambda pair: (-abs(pair[1]), pair[0]))[:4]
        expected = '\n'.join('{} ({:+.4g})'.format(display_name(k), v) for k, v in top)
        assert full_by_id[fid]['Physicochemical descriptors (signed coefficients)'] == expected
        lines = full_by_id[fid]['Associated motifs'].splitlines()
        assert len(lines) == 2
        for line, sign, tail in zip(lines, ['+', '-'], ['high', 'low']):
            assert line.startswith(sign + ': ')
            for k, motif in zip((3, 4, 5), line[3:].split(', ')):
                tokens = re.findall(r'([A-Z]+)\(([+-])[0-9.]+\)', original[fid]['k{}_{}_motifs'.format(k, tail)])
                eligible = [m for m, s in tokens if s == sign]
                assert motif == (eligible[0] if eligible else 'not reported')

    evidence = defaultdict(list)
    for item in read(ROOT / 'motif_biology_outputs/motif_feature_evidence.csv'):
        fid = int(item['feature_id'])
        if fid in main_ids:
            evidence[(fid, int(item['k']))].append(item)
    trace, ties = [], 0
    for item in main_rows:
        fid = int(item['SAE feature ID'])
        direct = verified[fid]
        close(item['Pearson r with log10 MIC'], direct['correlation'], .00051)
        close(item['Active on test (%)'], direct['percentage'], .0051)
        close(item['Explanation fidelity (ensemble r)'], original[fid]['ensemble_corr'], .00051)
        top = sorted(weights[fid], key=lambda pair: (-abs(pair[1]), pair[0]))[:4]
        expected = '; '.join('{} ({:+.3f})'.format(display_name(k), v) for k, v in top)
        assert item['Physicochemical descriptors (signed coefficient)'] == expected
        for part, sign in zip(item['Associated motifs (+ / - activation)'].split('; '), (1, -1)):
            for k, motif in zip((3, 4, 5), part[3:].split(', ')):
                candidates = [r for r in evidence[(fid, k)] if sign * float(r['enrichment_z']) > 0]
                candidates.sort(key=lambda r: (-sign * float(r['enrichment_z']), r['motif']))
                assert candidates[0]['motif'] == motif
                ties += int(sum(float(r['enrichment_z']) == float(candidates[0]['enrichment_z']) for r in candidates) > 1)
        trace.append({'feature_id': fid, 'original_mic_to_sae_test_pcc': original[fid]['mic_to_sae_test_pcc'],
                      'recomputed_r_log10_MIC': direct['correlation'],
                      'active_test_sequences': direct['active_count'], 'total_test_sequences': len(labels),
                      'active_percent': direct['percentage'], 'original_ensemble_r': original[fid]['ensemble_corr'],
                      'original_top4_descriptor_weights': json.dumps(top), 'checks': 'PASS'})

    # Verify the actual workbook, not only the CSV, against the source-derived rows.
    with zipfile.ZipFile(str(OUT / 'Table_S1_remaining_SAE_features.xlsx')) as archive:
        assert archive.testzip() is None
        sheet = ET.fromstring(archive.read('xl/worksheets/sheet1.xml'))
        ns = {'s': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
        records = sheet.findall('s:sheetData/s:row', ns)[3:]
        assert len(records) == len(supplementary)
        for record, expected in zip(records, supplementary):
            actual = []
            for cell in record:
                node = cell.find('s:v', ns)
                actual.append(float(node.text) if node is not None else cell.find('s:is/s:t', ns).text)
            source = full_by_id[int(actual[1])]
            for i, key in enumerate(expected):
                assert expected[key] == source[key]
                if isinstance(actual[i], float):
                    close(actual[i], float(expected[key]) / 100 if i == 2 else expected[key])
                else:
                    assert actual[i] == expected[key]

    # Reproduce the existing consolidated Table 4 from earlier motif rankings and atlas.
    motif_ranking = list(read(ROOT / 'motif_potency_ranking.csv'))
    atlas = {r['motif']: r for r in read(ROOT / 'motif_biology_outputs/motif_biology_atlas.csv')}
    aggregate = list(read(ROOT / 'motif_physchem_comparison.csv'))
    for result in aggregate:
        groups = [[], []]
        for motif in motif_ranking:
            raw = atlas[motif['motif']][result['descriptor']]
            if raw and math.isfinite(float(raw)):
                groups[0 if float(motif['sae_potency_effect']) > 0 else 1].append(float(raw))
        means = [math.fsum(g) / len(g) for g in groups]
        ss = [math.fsum((v - mean)**2 for v in g) for g, mean in zip(groups, means)]
        pooled = math.sqrt(sum(ss) / (sum(map(len, groups)) - 2))
        effect = (means[0] - means[1]) / pooled
        close(means[0], result['mean_lowers_MIC'])
        close(means[1], result['mean_raises_MIC'])
        close(effect, result['cohens_d'])
        assert len(groups[0]) == int(result['n_lowers'])
        assert len(groups[1]) == int(result['n_raises'])

    with (OUT / 'verification_top15_trace.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(trace[0]))
        writer.writeheader()
        writer.writerows(trace)
    top_descriptor_lists = [sorted(weights[fid], key=lambda pair: (-abs(pair[1]), pair[0]))[:4]
                            for fid in main_ids]
    assert all([name for name, _ in top[:2]] == ['log_length', 'hydrophobic_moment_helix']
               and all(value > 0 for _, value in top[:2]) for top in top_descriptor_lists)
    serine_negative = sum(any(name == 'aa_S_fraction' and value < 0 for name, value in top)
                          for top in top_descriptor_lists)
    tryptophan_positive = sum(any(name == 'aa_W_fraction' and value > 0 for name, value in top)
                             for top in top_descriptor_lists)
    assert serine_negative == 15 and tryptophan_positive == 13
    report = {
        'status': 'PASS', 'test_sequences': len(labels), 'exported_features_checked': len(verified),
        'defined_direct_correlations': len(defined), 'main_table_rows': len(main_rows),
        'remaining_supplementary_rows': len(supplementary), 'dictionary_ids_covered': 7680,
        'main_motif_selections_with_tied_extrema': ties, 'main_motif_selections_checked': 90,
        'original_consolidated_table4_descriptors_reproduced': len(aggregate),
        'original_consolidated_table4_motifs': len(motif_ranking),
        'discussion_claims': {'negative_MIC_correlations_in_top15': sum(verified[fid]['correlation'] < 0 for fid in main_ids),
                              'positive_length_and_helical_moment_as_top2': 15,
                              'negative_serine_in_top4': serine_negative,
                              'positive_tryptophan_in_top4': tryptophan_positive},
        'scope': 'Independent arithmetic from saved activation exports, earlier summaries, motif evidence, and atlas. No encoder, SAE, or surrogate refitting.',
        'limitations': ['Main-table motifs use retained biology evidence; supplementary motifs use rounded surrogate explanation lists.',
                        'Tied motifs are representative choices, not uniquely defining sequence patterns.',
                        'The 95 non-exported dictionary IDs have unavailable measurements; zero activation is not assumed.']}
    (OUT / 'verification_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
