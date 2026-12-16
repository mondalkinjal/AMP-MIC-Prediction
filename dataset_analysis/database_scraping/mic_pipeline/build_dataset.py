#!/usr/bin/env python3
"""
Build the two E. coli MIC datasets from DBAASP + dbAMP + DRAMP.

  (1) UNCENSORED  out/Ecoli_MIC_uncensored.csv
      Only sequences whose every observation is a single exact number.
      Any sequence touched by '>', '<' OR a range is excluded -- a range
      ('4-8 ug/ml') does not state a MIC either, only that it lies between
      two dilutions.

  (2) CENSORED    out/Ecoli_MIC_censored.csv
      Every sequence. Inequalities have the operator dropped and the stated
      bound used as the value ('>128 ug/ml' -> 128 ug/ml). Ranges collapse to
      the arithmetic mean. A `censor` column records what each label was
      originally so the choice stays auditable.

Both files use the id,sequence,activity,partition schema of the original
Ecoli_all_sources_partition3.csv, so either is drop-in.

Parsing notes that matter:
  * dbAMP and DRAMP store every organism's activity in ONE cell, so parsing
    is species-scoped -- otherwise Campylobacter's MIC gets attributed to
    E. coli. Non-MIC endpoints (EC50/IC50/MBC/MBIC/LD50/...) are excluded.
  * DBAASP arrives from the API with concentration and unit in separate
    structured fields, so no prose parsing is needed for it.
  * Aggregation across measurements uses the WEIGHTED GEOMETRIC mean. MIC
    comes from two-fold dilution series, uniform in log space, and the
    pipeline applies -log10 afterwards, so the geometric mean is the only
    one that commutes with the transform. (Distinct from the range rule
    above, which is an arithmetic average of two bounds by request.)
  * Replicate weight = max over databases of the count within that database,
    so replicates inside one database count while the same record indexed by
    two databases counts once.

Usage: python3 build_dataset.py
"""

import csv
import math
import os
import pickle
import random
import re
import collections

import openpyxl

from mic_units import parse_mic, is_standard

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, 'raw')
OUT = os.path.join(HERE, 'out')

SEED = 42
TRAIN_FRAC = 0.80
BATCH_MULTIPLE = 64
MIC_MIN_UM, MIC_MAX_UM = 1e-4, 1e5

ECOLI = re.compile(r'\b(escherichia\s+coli|e\.\s*coli)\b', re.I)
HAS_MIC = re.compile(r'\bMIC\b|MIC\s*[=<>:]', re.I)
OTHER_ENDPOINT = re.compile(
    r'\b(EC50|IC50|LD50|MBC|MBIC|LC50|GI50|CC50|MIC50|MIC90|MIC99)\b', re.I)

stats = collections.Counter()
rejects = []


def reject(src, seq, raw, why):
    rejects.append({'source': src, 'sequence': seq,
                    'raw_value': str(raw)[:150], 'reason': why})
    stats[f'reject:{why}'] += 1


# ===========================================================  DBAASP  =====

def read_dbaasp(rows):
    path = os.path.join(RAW, 'dbaasp_raw.csv')
    if not os.path.exists(path):
        print('  [!] raw/dbaasp_raw.csv missing -- run fetch_sources.py')
        return
    n = ec = kept = 0
    with open(path, newline='', encoding='utf-8') as fh:
        for r in csv.DictReader(fh):
            n += 1
            if not ECOLI.search(r.get('species') or ''):
                continue
            ec += 1
            seq = (r.get('sequence') or '').strip()
            conc = (r.get('concentration') or '').strip()
            unit = (r.get('unit') or '').strip()
            if not is_standard(seq):
                stats['reject:nonstandard_sequence'] += 1
                continue
            vals, err = parse_mic(conc, default_unit=unit)
            if err or not vals:
                reject('DBAASP', seq, f'{conc} [{unit}]', err or 'no_value')
                continue
            um, cerr = vals[0].to_uM(seq)
            if um is None or not (um > 0):
                reject('DBAASP', seq, f'{conc} [{unit}]', cerr or 'nonpositive')
                continue
            rows.append({'sequence': seq, 'sequence_length': len(seq),
                         'mic_uM': um, 'censor': vals[0].censor,
                         'source_db': 'DBAASP',
                         'detail': (r.get('species') or '')[:60],
                         'raw_value': f'{conc} {unit}'})
            stats['kept:DBAASP'] += 1
            stats[f'censor:{vals[0].censor}'] += 1
            kept += 1
    print(f'  dbaasp_raw.csv        {n:7,} rows  {ec:6,} E. coli  '
          f'-> {kept:6,} measurements')


# ======================================================  dbAMP / DRAMP  =====

def segments(text, sep):
    """Split a multi-organism activity cell into species-scoped segments."""
    s = re.sub(r'\[Ref\.[^\]]*\]', ' ', str(text))
    s = re.sub(r'##', ' ', s)
    s = re.sub(r'(?i)\b(gram-(?:positive|negative)\s+bacteria|fungi|yeast|'
               r'virus(?:es)?|parasites?)\s*:', ' ', s)
    parts = s.split('&&') if sep == '&&' else re.split(r'[;,]', s)
    return [p.strip() for p in parts if p.strip()]


def handle_segment(seg, seq, db, fname, rows):
    if not ECOLI.search(seg):
        return
    if not HAS_MIC.search(seg):
        stats['ecoli_listed_without_mic'] += 1
        return
    if OTHER_ENDPOINT.search(seg) and not re.search(r'MIC\s*[=<>:]', seg, re.I):
        stats['skipped_non_mic_endpoint'] += 1
        return
    m = re.search(r'MIC.*', seg, re.I | re.S)   # ignore any EC50 earlier on
    vals, err = parse_mic(m.group(0) if m else seg)
    if err or not vals:
        reject(fname, seq, seg, err or 'no_value')
        return
    um, cerr = vals[0].to_uM(seq)
    if um is None or not (um > 0):
        reject(fname, seq, seg, cerr or 'nonpositive')
        return
    rows.append({'sequence': seq, 'sequence_length': len(seq),
                 'mic_uM': um, 'censor': vals[0].censor, 'source_db': db,
                 'detail': re.sub(r'\s+', ' ', seg.split('(')[0]).strip()[:60],
                 'raw_value': re.sub(r'\s+', ' ', seg)[:150]})
    stats[f'kept:{db}'] += 1
    stats[f'censor:{vals[0].censor}'] += 1


def read_xlsx(path, seq_col, target_col, db, sep, rows):
    fname = os.path.basename(path)
    if not os.path.exists(path):
        print(f'  [!] missing {fname}')
        return
    wb = openpyxl.load_workbook(path, read_only=True)
    ws = wb[wb.sheetnames[0]]
    it = ws.iter_rows(values_only=True)
    hdr = list(next(it))
    if seq_col not in hdr or target_col not in hdr:
        print(f'  {fname:32s} no {target_col} column -- activity labels only, '
              f'no MIC data')
        wb.close()
        return
    si, ti = hdr.index(seq_col), hdr.index(target_col)
    before, n, ec = len(rows), 0, 0
    for row in it:
        n += 1
        seq = str(row[si] or '').strip()          # case preserved
        tgt = row[ti]
        if not seq or not tgt or not ECOLI.search(str(tgt)):
            continue
        ec += 1
        if not is_standard(seq):
            stats['reject:nonstandard_sequence'] += 1
            continue
        for seg in segments(tgt, sep):
            handle_segment(seg, seq, db, fname, rows)
    wb.close()
    print(f'  {fname:32s} {n:6,} rows  {ec:5,} E. coli  '
          f'-> {len(rows)-before:5,} measurements')


# =========================================================  aggregate  =====

# Anything that is not a single reported number is "not exact". A range is
# as much a non-exact observation as an inequality: '4-8 ug/ml' does not say
# the MIC is 5.66, only that it lies between two dilutions.
UNCENSORED_EXCLUDES = frozenset({'gt', 'lt', 'range'})


def aggregate(rows, exclude):
    """
    sequence -> record.

    `exclude` is the set of censor kinds that disqualify a sequence. Any
    sequence with even one observation of an excluded kind is dropped
    entirely, and those observations never contribute a value.

      uncensored build: exclude = {'gt','lt','range'}  -> exact values only
      censored build:   exclude = frozenset()          -> keep everything,
                        inequality operators dropped, ranges averaged
    """
    counts = collections.defaultdict(collections.Counter)
    seqlen, srcs = {}, collections.defaultdict(set)
    saw = collections.defaultdict(set)      # sequence -> censor kinds seen

    for r in rows:
        seq, cen = r['sequence'], r['censor']
        saw[seq].add(cen)
        if cen in exclude:
            continue
        counts[(seq, round(r['mic_uM'], 6))][r['source_db']] += 1
        seqlen[seq] = r['sequence_length']
        srcs[seq].add(r['source_db'])

    per = {}
    for (seq, val), by_db in counts.items():
        per.setdefault(seq, []).append((val, max(by_db.values())))

    out = {}
    for seq, vw in per.items():
        if saw[seq] & exclude:
            continue
        wsum = sum(w for _, w in vw)
        geo = math.exp(sum(math.log(v) * w for v, w in vw) / wsum)
        out[seq] = {'sequence': seq, 'sequence_length': seqlen[seq],
                    'mic_uM': geo, 'n_values': len(vw),
                    'n_observations': wsum, 'n_sources': len(srcs[seq]),
                    'sources': ';'.join(sorted(srcs[seq])),
                    'had_inequality': bool(saw[seq] & {'gt', 'lt'}),
                    'had_range': 'range' in saw[seq]}
    return out


def partition(recs, seed=SEED):
    rnd = random.Random(seed)
    items = list(recs)
    rnd.shuffle(items)
    n = len(items)
    n_tr = int(TRAIN_FRAC * n) // BATCH_MULTIPLE * BATCH_MULTIPLE
    rest = n - n_tr
    n_va = rest // 2
    for i, r in enumerate(items):
        r['partition'] = 1 if i < n_tr else (2 if i < n_tr + n_va else 3)
    return items


def write_dataset(recs, name, extra_cols=()):
    recs = [r for r in recs]
    lo = min(-math.log10(r['mic_uM']) for r in recs)
    hi = max(-math.log10(r['mic_uM']) for r in recs)
    span = hi - lo
    for r in recs:
        r['activity'] = (-math.log10(r['mic_uM']) - lo) / span

    ordered = partition(recs)
    path = os.path.join(OUT, f'{name}.csv')
    cols = ['id', 'sequence', 'activity', 'partition'] + list(extra_cols)
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for i, r in enumerate(ordered, 1):
            w.writerow([i, r['sequence'], r['activity'], r['partition']]
                       + [r.get(c, '') for c in extra_cols])
    with open(os.path.join(OUT, f'scaler_{name}.pkl'), 'wb') as fh:
        pickle.dump({'kind': 'minmax_on_neg_log10_uM', 'min': lo, 'max': hi,
                     'inverse': 'mic_uM = 10 ** (-(activity*(max-min)+min))'}, fh)

    c = collections.Counter(r['partition'] for r in ordered)
    # A value above MIC_MAX_UM derived from an EXACT measurement is a parse
    # artefact and must be investigated. The same value derived from a
    # dropped inequality is legitimate -- '>128 mM' really does say the
    # peptide was inactive at 128 mM, and this build uses the stated bound.
    over = [r for r in recs if not (MIC_MIN_UM <= r['mic_uM'] <= MIC_MAX_UM)]
    from_ineq = [r for r in over if r.get('had_inequality')]
    from_exact = [r for r in over if not r.get('had_inequality')]
    print(f'\n{name}.csv')
    print(f'  sequences   : {len(ordered):,}')
    print(f'  train/val/test: {c[1]}/{c[2]}/{c[3]}  '
          f'(train % {BATCH_MULTIPLE} = {c[1] % BATCH_MULTIPLE})')
    print(f'  -log10 span : {span:.2f} log units  ({lo:.3f} .. {hi:.3f})')
    print(f'  out-of-range: {len(from_exact)} from exact measurements'
          f'{"  <-- INVESTIGATE" if from_exact else " (ok)"}'
          f', {len(from_ineq)} from dropped inequalities (expected)')
    for r in sorted(from_exact, key=lambda x: -x['mic_uM'])[:3]:
        print(f'      {r["sequence"][:30]:30s} {r["mic_uM"]:.4g} uM')
    return ordered


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []

    print('DBAASP')
    read_dbaasp(rows)
    print('dbAMP')
    read_xlsx(os.path.join(RAW, 'dbAMP3_pepinfo.xlsx'), 'Seq', 'Targets',
              'dbAMP', '&&', rows)
    print('DRAMP')
    for f in sorted(os.listdir(RAW)):
        if f.startswith('DRAMP_') and f.endswith('.xlsx'):
            read_xlsx(os.path.join(RAW, f), 'Sequence', 'Target_Organism',
                      'DRAMP', ',', rows)

    with open(os.path.join(OUT, 'measurements.csv'), 'w', newline='',
              encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=['sequence', 'sequence_length',
                                           'mic_uM', 'censor', 'source_db',
                                           'detail', 'raw_value'])
        w.writeheader()
        for r in rows:
            w.writerow({**r, 'mic_uM': f'{r["mic_uM"]:.6g}'})
    with open(os.path.join(OUT, 'rejected.csv'), 'w', newline='',
              encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=['source', 'sequence', 'raw_value',
                                           'reason'])
        w.writeheader()
        w.writerows(rejects)

    print(f'\n{len(rows):,} measurements, {len(rejects)} rejected')
    for k in sorted(stats):
        print(f'  {k:34s} {stats[k]:,}')

    unc = aggregate(rows, exclude=UNCENSORED_EXCLUDES)
    cen = aggregate(rows, exclude=frozenset())
    print(f'\nunique sequences: uncensored={len(unc):,}  censored={len(cen):,}')

    write_dataset(list(unc.values()), 'Ecoli_MIC_uncensored')
    write_dataset(list(cen.values()), 'Ecoli_MIC_censored',
                  extra_cols=('had_inequality', 'had_range', 'n_observations',
                              'n_sources', 'sources'))

    cols = ['sequence', 'sequence_length', 'mic_uM', 'n_values',
            'n_observations', 'n_sources', 'sources', 'had_inequality',
            'had_range']
    with open(os.path.join(OUT, 'per_sequence.csv'), 'w', newline='',
              encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=cols + ['in_uncensored'])
        w.writeheader()
        for s in sorted(cen):
            r = dict(cen[s])
            r['mic_uM'] = f'{r["mic_uM"]:.6g}'
            r['in_uncensored'] = s in unc
            w.writerow({k: r[k] for k in cols + ['in_uncensored']})
    print(f'\nout/per_sequence.csv  ({len(cen):,} rows)')


if __name__ == '__main__':
    main()
