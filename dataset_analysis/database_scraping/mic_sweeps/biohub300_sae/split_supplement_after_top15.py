#!/usr/bin/env python3
"""Exclude the main-text top 15 from Table S1, retaining global feature ranks."""
import csv
import json
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parent / 'table4_revision'
NS = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'
ET.register_namespace('', NS)
ns = {'s': NS}


def text_cell(cell, value):
    cell.find('s:is/s:t', ns).text = value


def main():
    excluded = {f['feature_id'] for f in json.loads((ROOT / 'table4_top15_provenance.json').read_text())['features']}
    with zipfile.ZipFile(str(ROOT / 'Table_S1_all_SAE_features.xlsx')) as archive:
        parts = {name: archive.read(name) for name in archive.namelist()}
    table = ET.fromstring(parts['xl/worksheets/sheet1.xml'])
    data = table.find('s:sheetData', ns)
    rows = list(data)
    assert len(rows[3:]) == 7680
    removed, retained = [], []
    for record in rows[3:]:
        cells = record.findall('s:c', ns)
        fid = int(cells[1].find('s:v', ns).text)
        if fid in excluded:
            removed.append(fid)
            data.remove(record)
        else:
            retained.append(fid)
            number = len(retained) + 4
            record.set('r', str(number))
            for cell in cells:
                cell.set('r', re.sub(r'\d+$', str(number), cell.get('r')))
    assert set(removed) == excluded and len(retained) == 7665
    assert not set(retained) & excluded
    text_cell(rows[0][0], 'Supplementary Table S1. Remaining SAE features ranked by MIC association')
    text_cell(rows[1][0], '7,665 features excluding the main-text top 15 | Global ranks 16-6,004 | '
              '1,581 undefined correlations | 95 not exported | 1,048 test sequences')
    table.find('s:dimension', ns).set('ref', 'A1:G7669')
    table.find('s:autoFilter', ns).set('ref', 'A4:G7669')

    notes = ET.fromstring(parts['xl/worksheets/sheet2.xml'])
    note_rows = list(notes.find('s:sheetData', ns))
    text_cell(note_rows[1][0], 'Companion to the 15-feature main-text table; the top 15 are excluded.')
    for record in note_rows[3:]:
        cells = record.findall('s:c', ns)
        key = cells[0].find('s:is/s:t', ns).text
        if key == 'Scope':
            value = ('The 7,665 dictionary features remaining after excluding the 15 features in the '
                     'main-text table. Includes 5,989 features with defined correlations (global ranks '
                     '16-6,004), 1,581 features with constant test activation, and 95 features not '
                     'exported. Together the main-text and supplementary tables cover all 7,680 IDs without overlap.')
            text_cell(cells[1], value)
        elif key == 'Ranking':
            value = ('Global ranks from the complete dictionary are preserved: the first row has rank 16. '
                     'Defined correlations are ordered by descending absolute direct Pearson correlation '
                     'between test activation and log10 MIC. Unrounded values determine order; exact '
                     'ties use feature ID. Undefined and unavailable correlations appear at the end without numeric ranks.')
            text_cell(cells[1], value)
        elif key == 'Motif signs':
            value = cells[1].find('s:is/s:t', ns).text
            value = value.replace(' Unlike the earlier 15-row draft, this workbook uses the same motif-summary source for every exported feature.', '')
            text_cell(cells[1], value)
    for number, tree in [(1, table), (2, notes)]:
        parts['xl/worksheets/sheet{}.xml'.format(number)] = (
            b'<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(tree, encoding='utf-8'))
    output = ROOT / 'Table_S1_remaining_SAE_features.xlsx'
    with zipfile.ZipFile(str(output), 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, content in parts.items():
            archive.writestr(name, content)
    with zipfile.ZipFile(str(output)) as archive:
        assert archive.testzip() is None
        for name in archive.namelist():
            ET.fromstring(archive.read(name))
        loaded = ET.fromstring(archive.read('xl/worksheets/sheet1.xml'))
        records = loaded.findall('s:sheetData/s:row', ns)[3:]
        assert len(records) == 7665
        ranks = [int(r[0].find('s:v', ns).text) for r in records if r[0].find('s:v', ns) is not None]
        assert ranks == list(range(16, 6005))
        assert {int(r[1].find('s:v', ns).text) for r in records} == set(range(7680)) - excluded
    with (ROOT / 'Table_S1_all_SAE_features.csv').open(newline='') as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        csv_rows = [r for r in reader if int(r['SAE feature ID']) not in excluded]
    assert len(csv_rows) == 7665
    with (ROOT / 'Table_S1_remaining_SAE_features.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(csv_rows)
    (ROOT / 'Table_S1_SAE_features.xlsx').write_bytes(output.read_bytes())
    print('Validated 7,665 supplementary rows; ranks 16-6,004; no overlap with the main-text top 15.')


if __name__ == '__main__':
    main()
