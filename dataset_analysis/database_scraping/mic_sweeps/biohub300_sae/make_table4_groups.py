"""Build the grouped manuscript Table 4: top 4 distinct features per feature group.

Groups are the k = 2 k-means splits of the MIC-lowering and MIC-raising gated
features (cluster_gated_features.py --best-overall --direction ...), labelled
dense or sparse by median test activity. Within each group, features are taken
in descending |r| with log10 MIC, skipping any feature whose test activation
correlates at r >= DUP_R with a feature already chosen. Motif, descriptor and
fidelity columns follow make_table4.py exactly.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from make_table4 import descriptor_label

ROOT = Path(__file__).resolve().parent
INTERP = ROOT / 'sae_interpretability_outputs'
RED = ROOT / 'redundancy_outputs'
OUT = ROOT / 'table4_revision'
DATASET = ROOT.parent.parent / 'mic_pipeline/out/Ecoli_MIC_censored.csv'
PER_GROUP = 4
DUP_R = 0.90
GROUP_ORDER = [('lowering', 'dense'), ('lowering', 'sparse'), ('raising', 'dense'), ('raising', 'sparse')]


def main():
    data = pd.read_csv(DATASET)
    log_mic = -data[data['partition'] == 3].set_index('sequence')['activity']
    acts = pd.read_csv(ROOT / 'outputs/feature_activation_test_labels_cont.csv',
                       usecols=['feature_id', 'sequence', 'activation_level'])
    mat = acts.pivot(index='sequence', columns='feature_id', values='activation_level').loc[log_mic.index]
    assert len(mat) == 1048 and not mat.isna().any().any()

    groups = {}
    for direction in ('lowering', 'raising'):
        members = pd.read_csv(RED / f'{direction}_kmeans_k2_clusters.csv')
        dens = members.groupby('cluster')['test_active_frac'].median()
        for c, sub in members.groupby('cluster'):
            groups[(direction, 'dense' if dens[c] == dens.max() else 'sparse')] = sub
    assert set(groups) == set(GROUP_ORDER)

    selected = []
    for key in GROUP_ORDER:
        sub = groups[key].assign(abs_r=lambda d: d['r_log10_mic'].abs()).sort_values(
            ['abs_r', 'feature_id'], ascending=[False, True])
        chosen, skipped = [], []
        for fid in sub['feature_id']:
            if len(chosen) == PER_GROUP:
                break
            r_prev = [np.corrcoef(mat[fid], mat[c])[0, 1] for c in chosen]
            if r_prev and max(r_prev) >= DUP_R:
                skipped.append(int(fid))
                continue
            chosen.append(int(fid))
        assert len(chosen) == PER_GROUP, key
        selected.append((key, len(sub), chosen, skipped))

    ids = {f for *_, chosen, _ in selected for f in chosen}
    motifs = defaultdict(list)
    for row in pd.read_csv(ROOT / 'motif_biology_outputs/motif_feature_evidence.csv').itertuples():
        if row.feature_id in ids:
            motifs[(row.feature_id, row.k)].append(row)
    weights = defaultdict(list)
    for row in pd.read_csv(INTERP / 'physicochemical_feature_weights.csv').itertuples():
        if row.feature_id in ids:
            weights[row.feature_id].append((row.descriptor, float(row.standardised_weight)))
    expl = pd.read_csv(INTERP / 'sae_feature_explanations_with_components_and_trainval_activity.csv'
                       ).set_index('feature_id')

    y = log_mic.to_numpy()
    rows, detail, chosen_all = [], [], []
    for (direction, density), size, chosen, skipped in selected:
        for fid in chosen:
            x = mat[fid].to_numpy()
            r = float(np.corrcoef(x, y)[0, 1])
            active = 100 * float((x > 0).mean())
            assert abs(abs(r) - abs(float(expl.loc[fid, 'mic_to_sae_test_pcc']))) < 1e-6
            parts, motif_detail = [], []
            for sign, symbol in [(1, '+'), (-1, '-')]:
                picks = []
                for k in (3, 4, 5):
                    cands = sorted((m for m in motifs[(fid, k)] if sign * m.enrichment_z > 0),
                                   key=lambda m: (-sign * m.enrichment_z, m.motif))
                    picks.append(cands[0].motif if cands else '--')
                    if cands:
                        motif_detail.append({'k': k, 'sign': symbol, 'motif': cands[0].motif,
                                             'enrichment_z': float(cands[0].enrichment_z)})
                parts.append(symbol + ': ' + ', '.join(picks))
            # group_C/G/P_fraction duplicate aa_C/G/P_fraction; keep one per label.
            top_w, labels = [], set()
            for d, w in sorted(weights[fid], key=lambda p: (-abs(p[1]), p[0])):
                if descriptor_label(d) not in labels and len(top_w) < 4:
                    labels.add(descriptor_label(d))
                    top_w.append((d, w))
            assert top_w, fid
            r_others = [float(np.corrcoef(x, mat[c])[0, 1]) for c in chosen_all]
            chosen_all.append(fid)
            rows.append({'group': f'{density.capitalize()}, {"lowers" if direction == "lowering" else "raises"} MIC',
                         'group_size': size, 'feature': fid, 'active': f'{active:.2f}', 'r': f'{r:+.3f}',
                         'motifs': '; '.join(parts),
                         'descriptors': '; '.join(f'{descriptor_label(d)} ({w:+.3f})' for d, w in top_w),
                         'ensemble': f'{float(expl.loc[fid, "ensemble_corr"]):.3f}'})
            detail.append({'feature_id': fid, 'group': [direction, density], 'r_log10_mic': r,
                           'test_active_pct': active, 'motifs': motif_detail, 'descriptors': top_w,
                           'max_r_with_earlier_rows': max(r_others) if r_others else None})
    for (direction, density), _, chosen, skipped in selected:
        print(direction, density, 'chosen', chosen, 'skipped as duplicates', skipped)

    table = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    table.to_csv(OUT / 'table4_groups.csv', index=False)

    def esc(v):
        return str(v).replace('&', r'\&').replace('%', r'\%').replace('_', r'\_')

    caption = (r'Representative SAE features associated with \textit{E. coli} MIC. The MIC-gated features were '
               r'split by the direction of their association with MIC and, within each direction, into a dense '
               r'and a sparse group by $k$-means (number of clusters chosen by silhouette score); for each group, '
               r'the four features most strongly associated with MIC are shown, excluding near-duplicates. '
               r'For each feature we show: \textit{Active (\%)}, the percentage of test sequences for which the '
               r'feature is active; \textit{$r$}, the Pearson correlation between the feature activation and '
               r'$\log_{10}(\mathrm{MIC})$ of the sequences (negative values indicate higher activation in more '
               r'potent peptides); the motifs of length $k = 3, 4, 5$ identified by the motif surrogate model '
               r'($+$ motifs activate the feature and $-$ motifs deactivate it); the four physicochemical '
               r'descriptors with the largest weights in the physicochemical surrogate model '
               r'(Eq.~\eqref{eq:ridge}), with their weights; and \textit{Ens.\ $r$}, the explainability score of '
               r'the overall ensemble surrogate model (Pearson correlation between predicted and observed '
               r'activation on the test sequences).')
    notes = []
    def num(v):
        return '$' + str(v).replace('+', '') + '$'

    def motif_cell(text):
        # '+: A, B, C; -: D, E, F' -> two lines, one per sign
        return r' \newline '.join('$' + part[0] + '$ ' + part[3:] for part in text.split('; '))

    def desc_cell(text):
        # one descriptor per line, typeset minus signs
        return r' \newline '.join(esc(part).replace('(-', '($-$').replace('(+', '($+$')
                                  for part in text.split('; '))

    # Body-size longtable: rows span several lines and the table continues across pages.
    head = ('Feature & Active (\\%) & $r$ & Associated motifs ($k = 3, 4, 5$) & '
            'Leading physicochemical coefficients & Ens.\\ $r$ \\\\\n')
    tex = ('% Include with \\input; requires booktabs, array, longtable.\n'
           '{\\setlength{\\tabcolsep}{4pt}\n'
           '\\begin{longtable}{@{}rrr>{\\raggedright\\arraybackslash}p{4.0cm}'
           '>{\\raggedright\\arraybackslash}p{6.4cm}r@{}}\n'
           '\\caption{' + caption + '}\\label{tab:sae_groups}\\\\\n'
           '\\toprule\n' + head + '\\midrule\n\\endfirsthead\n'
           '\\multicolumn{6}{@{}l}{\\textit{Table~\\thetable\\ (continued)}}\\\\\n'
           '\\toprule\n' + head + '\\midrule\n\\endhead\n'
           '\\midrule\n\\multicolumn{6}{r@{}}{\\textit{Continued on next page}}\\\\\n\\endfoot\n'
           '\\bottomrule\n\\endlastfoot\n')
    first = True
    for g, sub in table.groupby('group', sort=False):
        if not first:
            tex += '\\midrule\n'
        first = False
        tex += ('\\multicolumn{6}{@{}l}{\\textit{' + g + f' ({sub["group_size"].iloc[0]} features)'
                + '}} \\\\\n')
        for row in sub.itertuples():
            cells = [row.feature, row.active, num(row.r), motif_cell(esc(row.motifs)),
                     desc_cell(row.descriptors), row.ensemble]
            tex += ' & '.join(str(c) for c in cells) + ' \\\\[3pt]\n'
    tex += '\\end{longtable}}\n' + ''.join('\\noindent ' + n + '\n\n' for n in notes)
    (OUT / 'table4_groups.tex').write_text(tex)
    (OUT / 'table4_groups_provenance.json').write_text(json.dumps(
        {'selection': f'top {PER_GROUP} by |r| per group, skipping r >= {DUP_R} with an earlier pick in the group',
         'groups': [{'direction': d, 'density': s, 'size': n, 'chosen': c, 'skipped': k}
                    for (d, s), n, c, k in selected],
         'features': detail}, indent=2) + '\n')
    print(table.to_string(index=False))


if __name__ == '__main__':
    main()
