#!/usr/bin/env python3
"""
Download all three databases into raw/.

Nothing here runs unless the corresponding raw file is missing, so this is
safe to re-run. raw/ already contains a complete set.

  DBAASP  dbaasp.org REST API. Paged listing for monomer ids, then one card
          per id (parallel, cached, resumable). `concentration` and `unit`
          come back as separate structured fields.
  dbAMP   ycclab.cuhk.edu.cn/dbAMP/download/3.0/dbAMP2024.zip
          (the old awi.cuhk.edu.cn host now 403s)
  DRAMP   dramp.cpu-bioinfor.org DRAMP3.0_new xlsx exports

Usage:  python3 fetch_sources.py [--force]
"""

import csv
import json
import os
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

requests.packages.urllib3.disable_warnings()

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, 'raw')
CACHE = os.path.join(RAW, '_dbaasp_cards')
UA = {'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64)'}

DBAASP_BASE = 'https://dbaasp.org/peptides'
DBAMP_ZIP = 'https://ycclab.cuhk.edu.cn/dbAMP/download/3.0/dbAMP2024.zip'
DRAMP_BASE = ('http://dramp.cpu-bioinfor.org/downloads/download.php'
              '?filename=download_data/DRAMP3.0_new/')
DRAMP_FILES = ['general_amps.xlsx', 'specific_amps.xlsx', 'patent_amps.xlsx',
               'clinical_amps.xlsx', 'natural_amps.xlsx',
               'synthetic_amps.xlsx', 'Antibacterial_amps.xlsx',
               'Anti-Gram-_amps.xlsx']

WORKERS, PAGE = 8, 100
_lock = threading.Lock()


def log(m):
    with _lock:
        print(m, flush=True)


def get_json(url, params=None, tries=4):
    for a in range(tries):
        try:
            r = requests.get(url, params=params, timeout=30)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            if a == tries - 1:
                log(f'    [!] {url} -> {e}')
                return None
            time.sleep(2 ** a)


def download(url, dest, force=False):
    if os.path.exists(dest) and os.path.getsize(dest) and not force:
        log(f'  cached  {os.path.basename(dest)}')
        return True
    try:
        r = requests.get(url, timeout=300, verify=False, headers=UA, stream=True)
        if r.status_code != 200:
            log(f'  HTTP {r.status_code}  {os.path.basename(dest)}')
            return False
        tmp = dest + '.part'
        with open(tmp, 'wb') as fh:
            for c in r.iter_content(65536):
                fh.write(c)
        os.replace(tmp, dest)
        log(f'  OK      {os.path.basename(dest)}  {os.path.getsize(dest):,} B')
        return True
    except Exception as e:
        log(f'  FAIL    {os.path.basename(dest)}: {e}')
        return False


# ---------------------------------------------------------------- DBAASP ---

def _card(pid):
    p = os.path.join(CACHE, f'{pid}.json')
    if os.path.exists(p):
        try:
            with open(p) as fh:
                return json.load(fh)
        except Exception:
            pass
    c = get_json(f'{DBAASP_BASE}/{pid}')
    if c is not None:
        with open(p + '.tmp', 'w') as fh:
            json.dump(c, fh)
        os.replace(p + '.tmp', p)
    return c


def _rows(card):
    """One row per MIC measurement. concentration and unit stay verbatim so
    censoring markers survive; the derived `activity` field is NOT used to
    filter, unlike the original script which dropped valid rows that way."""
    if not card:
        return []
    seq = card.get('sequence') or ''
    out = []
    for a in card.get('targetActivities') or []:
        if (a.get('activityMeasureGroup') or {}).get('name') != 'MIC':
            continue
        conc = (a.get('concentration') or '').strip()
        if not conc or conc.upper() in ('NA', '-', 'ND'):
            continue
        out.append({
            'peptide_id': card.get('id'),
            'species': (a.get('targetSpecies') or {}).get('name') or '',
            'concentration': conc,
            'unit': (a.get('unit') or {}).get('name') or '',
            'sequence': seq,
            'sequence_length': len(seq),
            'n_terminus': (card.get('nTerminus') or {}).get('name') or '',
            'c_terminus': (card.get('cTerminus') or {}).get('name') or '',
        })
    return out


def fetch_dbaasp(force=False):
    dest = os.path.join(RAW, 'dbaasp_raw.csv')
    if os.path.exists(dest) and not force:
        log(f'  cached  dbaasp_raw.csv ({os.path.getsize(dest):,} B)')
        return
    os.makedirs(CACHE, exist_ok=True)
    first = get_json(DBAASP_BASE, {'offset': 0, 'limit': PAGE})
    if first is None:
        log('  [!] DBAASP unreachable')
        return
    total = first.get('totalCount', 0)
    ids = set()

    def harvest(p):
        for rec in p.get('data', []):
            if rec.get('complexity') == 'monomer' and rec.get('id'):
                ids.add(rec['id'])
            for m in rec.get('monomers') or []:
                if m.get('complexity') == 'monomer' and m.get('id'):
                    ids.add(m['id'])

    harvest(first)
    with ThreadPoolExecutor(WORKERS) as pool:
        for f in as_completed([pool.submit(get_json, DBAASP_BASE,
                                           {'offset': o, 'limit': PAGE})
                               for o in range(PAGE, total + PAGE, PAGE)]):
            if f.result():
                harvest(f.result())
    log(f'  {len(ids)} monomer ids; fetching cards (~25 min first run)')

    rows, done = [], 0
    with ThreadPoolExecutor(WORKERS) as pool:
        for f in as_completed([pool.submit(_card, i) for i in sorted(ids)]):
            rows.extend(_rows(f.result()))
            done += 1
            if done % 2000 == 0:
                log(f'    {done}/{len(ids)} cards, {len(rows)} MIC rows')

    cols = ['peptide_id', 'species', 'concentration', 'unit', 'sequence',
            'sequence_length', 'n_terminus', 'c_terminus']
    with open(dest, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    log(f'  OK      dbaasp_raw.csv  {len(rows)} MIC rows')


# ------------------------------------------------------------ dbAMP/DRAMP ---

def fetch_dbamp(force=False):
    z = os.path.join(RAW, 'dbAMP2024.zip')
    x = os.path.join(RAW, 'dbAMP3_pepinfo.xlsx')
    if os.path.exists(x) and not force:
        log(f'  cached  dbAMP3_pepinfo.xlsx')
        return
    if download(DBAMP_ZIP, z, force):
        with zipfile.ZipFile(z) as zf:
            for n in zf.namelist():
                if n.endswith('dbAMP3_pepinfo.xlsx'):
                    with open(x, 'wb') as fh:
                        fh.write(zf.read(n))
                    log(f'  extracted dbAMP3_pepinfo.xlsx')


def fetch_dramp(force=False):
    for f in DRAMP_FILES:
        download(DRAMP_BASE + f, os.path.join(RAW, f'DRAMP_{f}'), force)


def main():
    force = '--force' in sys.argv
    os.makedirs(RAW, exist_ok=True)
    print('DBAASP ...')
    fetch_dbaasp(force)
    print('dbAMP ...')
    fetch_dbamp(force)
    print('DRAMP ...')
    fetch_dramp(force)
    print('\nraw/:')
    for f in sorted(os.listdir(RAW)):
        p = os.path.join(RAW, f)
        if os.path.isfile(p):
            print(f'  {os.path.getsize(p):>12,}  {f}')


if __name__ == '__main__':
    main()
