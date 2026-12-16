#!/usr/bin/env python3
"""
Validate both datasets. Every check corresponds to a defect found in the
original pipeline, so a passing check is a bug that cannot recur silently.
"""

import csv
import math
import os
import re
import collections

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out')
OLD = ('/home/kinjal14/scratch.energybio/AMP_Discovery/regression_gdl/'
       'esm-AxP-GDL/datasets/AMPDiscover/Ecoli_all_sources_partition3.csv')

csv.field_size_limit(10 ** 9)
STD = 'ARNDCEQGHILKMFPSTWYV'
results = []


def check(name, ok, detail=''):
    results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f'  -- {detail}' if detail else ''))


def load(p):
    with open(p, newline='', encoding='utf-8-sig') as fh:
        return list(csv.DictReader(fh))


def check_dataset(name, rows, expect_no_inequalities):
    print(f'\n--- {name} ({len(rows):,} sequences) ---')
    check('sequences are standard L-amino acids only',
          all(re.fullmatch(f'[{STD}]+', r['sequence']) for r in rows),
          'D-peptides (lowercase) excluded, not merged with their L twins')

    acts, bad = [], 0
    for r in rows:
        try:
            v = float(r['activity'])
            if math.isnan(v):
                bad += 1
            else:
                acts.append(v)
        except (TypeError, ValueError):
            bad += 1
    check('no NaN / empty labels', bad == 0, f'{bad} bad')
    check('activity in [0,1]', all(0 <= a <= 1 for a in acts),
          f'min={min(acts):.4f} max={max(acts):.4f}')
    seqs = [r['sequence'] for r in rows]
    check('no duplicates / no cross-partition leakage',
          len(seqs) == len(set(seqs)))
    p = collections.Counter(int(r['partition']) for r in rows)
    check('train is a multiple of 64', p[1] % 64 == 0,
          f'train={p[1]} val={p[2]} test={p[3]}')
    if expect_no_inequalities and rows and 'had_inequality' in rows[0]:
        n = sum(1 for r in rows if r['had_inequality'] == 'True')
        check('no sequence carries an inequality', n == 0, f'{n} found')


def main():
    unc = load(os.path.join(OUT, 'Ecoli_MIC_uncensored.csv'))
    cen = load(os.path.join(OUT, 'Ecoli_MIC_censored.csv'))
    meas = load(os.path.join(OUT, 'measurements.csv'))
    per = load(os.path.join(OUT, 'per_sequence.csv'))

    print('=' * 72)
    print('PER-DATASET')
    print('=' * 72)
    check_dataset('uncensored', unc, expect_no_inequalities=False)
    check_dataset('censored', cen, expect_no_inequalities=False)

    print()
    print('=' * 72)
    print('CROSS-DATASET')
    print('=' * 72)
    us, cs = {r['sequence'] for r in unc}, {r['sequence'] for r in cen}
    check('uncensored is a strict subset of censored', us < cs,
          f'{len(us):,} of {len(cs):,}')

    ineq = {r['sequence'] for r in per if r['had_inequality'] == 'True'}
    rng = {r['sequence'] for r in per if r['had_range'] == 'True'}
    check('no uncensored sequence has any >/< observation',
          not (us & ineq), f'{len(us & ineq)} violations')
    check('no uncensored sequence has any RANGE observation',
          not (us & rng), f'{len(us & rng)} violations '
                          f'(a range states bounds, not a MIC)')
    check('uncensored is exactly the non-excluded remainder',
          (cs - us) == (ineq | rng),
          f'{len(cs-us):,} excluded = {len(ineq):,} inequality '
          f'| {len(rng):,} range (union {len(ineq | rng):,})')

    # every measurement backing an uncensored sequence must be 'exact'
    kinds = collections.Counter(r['censor'] for r in meas
                                if r['sequence'] in us)
    check('all measurements behind uncensored sequences are exact',
          set(kinds) == {'exact'}, f'{dict(kinds)}')

    print()
    print('=' * 72)
    print('MEASUREMENTS')
    print('=' * 72)
    ex = [float(r['mic_uM']) for r in meas if r['censor'] in ('exact', 'range')]
    check('no impossible exact MICs', all(1e-4 <= m <= 1e5 for m in ex),
          f'max={max(ex):.4g} uM (old pipeline produced 8.04e6 = 8 molar)')
    check('no strain IDs as MIC values',
          not [m for m in ex if m in (25922.0, 8040726.0, 8032813.0)])
    db = collections.Counter(r['source_db'] for r in meas)
    check('all three databases present', len(db) == 3, f'{dict(db)}')
    c = collections.Counter(r['censor'] for r in meas)
    print(f'  censoring: {dict(c)}')
    ns = collections.Counter(int(r['n_sources']) for r in per)
    check('most sequences corroborated by >1 database', ns[2] + ns[3] > ns[1],
          f'1db={ns[1]:,} 2db={ns[2]:,} 3db={ns[3]:,}')

    print()
    print('=' * 72)
    print('DIFF vs ORIGINAL')
    print('=' * 72)
    if os.path.exists(OLD):
        old = load(OLD)
        oa = {}
        for r in old:
            try:
                oa[r['sequence']] = float(r['activity'])
            except (TypeError, ValueError):
                pass
        for label, rows in (('uncensored', unc), ('censored', cen)):
            na = {r['sequence']: float(r['activity']) for r in rows}
            sh = set(oa) & set(na)
            d = sorted(abs(oa[s] - na[s]) for s in sh)
            print(f'  {label:11s} n={len(na):>6,}  shared={len(sh):>6,}  '
                  f'new={len(set(na)-set(oa)):>5,}  '
                  f'|shift| median={d[len(d)//2]:.4f}')
        print(f'  original    n={len(old):>6,}')

    print()
    print('=' * 72)
    print(f'{sum(results)}/{len(results)} checks passed')
    print('=' * 72)
    return 0 if all(results) else 1


if __name__ == '__main__':
    raise SystemExit(main())
