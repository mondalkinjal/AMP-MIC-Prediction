#!/usr/bin/env python3
"""Create a formatted supplementary XLSX using only the Python standard library."""
import csv
import json
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parent / 'table4_revision'
NS = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'
REL = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
ET.register_namespace('', NS)


def element(parent, tag, attributes=None, text=None):
    node = ET.SubElement(parent, '{%s}%s' % (NS, tag), attributes or {})
    if text is not None:
        node.text = str(text)
    return node


def cell(row, address, value, style=0):
    attributes = {'r': address, 's': str(style)}
    if isinstance(value, (int, float)):
        element(element(row, 'c', attributes), 'v', text=repr(value))
    else:
        attributes['t'] = 'inlineStr'
        node = element(element(element(row, 'c', attributes), 'is'), 't', text=value)
        node.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')


def sheet(widths, last_cell, freeze):
    root = ET.Element('{%s}worksheet' % NS)
    properties = element(root, 'sheetPr')
    element(properties, 'pageSetUpPr', {'fitToPage': '1'})
    element(root, 'dimension', {'ref': 'A1:' + last_cell})
    view = element(element(root, 'sheetViews'), 'sheetView',
                   {'workbookViewId': '0', 'showGridLines': '0'})
    element(view, 'pane', freeze)
    element(root, 'sheetFormatPr', {'defaultRowHeight': '18'})
    cols = element(root, 'cols')
    for i, width in enumerate(widths, 1):
        element(cols, 'col', {'min': str(i), 'max': str(i), 'width': str(width), 'customWidth': '1'})
    return root, element(root, 'sheetData')


def row(data, number, height):
    return element(data, 'row', {'r': str(number), 'ht': str(height), 'customHeight': '1'})


def finish_sheet(root, merges, area=None):
    if area:
        element(root, 'autoFilter', {'ref': area})
    merged = element(root, 'mergeCells', {'count': str(len(merges))})
    for ref in merges:
        element(merged, 'mergeCell', {'ref': ref})
    element(root, 'pageMargins', {'left': '0.3', 'right': '0.3', 'top': '0.4',
                                  'bottom': '0.4', 'header': '0.2', 'footer': '0.2'})
    element(root, 'pageSetup', {'paperSize': '9', 'orientation': 'landscape',
                               'fitToWidth': '1', 'fitToHeight': '0'})


def styles():
    root = ET.Element('{%s}styleSheet' % NS)
    formats = element(root, 'numFmts', {'count': '1'})
    element(formats, 'numFmt', {'numFmtId': '164', 'formatCode': '+0.000;-0.000;0.000'})
    fonts = element(root, 'fonts', {'count': '4'})
    for size, color, bold in [(11, 'FF243746', False), (16, 'FFFFFFFF', True),
                              (11, 'FFFFFFFF', True), (11, 'FF243746', True)]:
        font = element(fonts, 'font')
        element(font, 'sz', {'val': str(size)})
        element(font, 'color', {'rgb': color})
        element(font, 'name', {'val': 'Calibri'})
        if bold:
            element(font, 'b')
    fills = element(root, 'fills', {'count': '4'})
    for pattern, color in [('none', None), ('gray125', None),
                            ('solid', 'FF203E56'), ('solid', 'FFF0F5F9')]:
        fill = element(element(fills, 'fill'), 'patternFill', {'patternType': pattern})
        if color:
            element(fill, 'fgColor', {'rgb': color})
            element(fill, 'bgColor', {'indexed': '64'})
    borders = element(root, 'borders', {'count': '1'})
    border = element(borders, 'border')
    for side in ('left', 'right', 'top', 'bottom', 'diagonal'):
        element(border, side)
    defaults = element(root, 'cellStyleXfs', {'count': '1'})
    element(defaults, 'xf', {'numFmtId': '0', 'fontId': '0', 'fillId': '0', 'borderId': '0'})
    # Style IDs: 0 ordinary, 1 title, 2 subtitle, 3 header, 4-11 paired data styles,
    # 12 notes label, 13 notes text. Paired styles provide alternating row shading.
    specs = [(0, 0, 0, 'left'), (1, 2, 0, 'left'), (0, 3, 0, 'left'),
             (2, 2, 0, 'left')]
    for number_format, align in [(0, 'left'), (0, 'center'), (10, 'right'), (164, 'right')]:
        specs.extend([(0, 0, number_format, align), (0, 3, number_format, align)])
    specs.extend([(3, 3, 0, 'left'), (0, 0, 0, 'left'),
                  (0, 0, 165, 'right'), (0, 3, 165, 'right')])
    element(formats, 'numFmt', {'numFmtId': '165', 'formatCode': '0.000'})
    formats.set('count', '2')
    cell_styles = element(root, 'cellXfs', {'count': str(len(specs))})
    for font, fill, number_format, align in specs:
        xf = element(cell_styles, 'xf', {'numFmtId': str(number_format), 'fontId': str(font),
                      'fillId': str(fill), 'borderId': '0', 'xfId': '0',
                      'applyAlignment': '1', 'applyNumberFormat': '1'})
        element(xf, 'alignment', {'horizontal': align, 'vertical': 'center', 'wrapText': '1'})
    named = element(root, 'cellStyles', {'count': '1'})
    element(named, 'cellStyle', {'name': 'Normal', 'xfId': '0', 'builtinId': '0'})
    return root


def main():
    with (ROOT / 'table4_top15.csv').open(newline='') as handle:
        table = list(csv.DictReader(handle))
    provenance = json.loads((ROOT / 'table4_top15_provenance.json').read_text())
    assert len(table) == len(provenance['features']) == 15
    main_sheet, data = sheet([7, 15, 20, 24, 39, 53, 25], 'G19',
                             {'xSplit': '2', 'ySplit': '4', 'topLeftCell': 'C5',
                              'activePane': 'bottomRight', 'state': 'frozen'})
    cell(row(data, 1, 32), 'A1', 'Supplementary Table S1. MIC-associated SAE features', 1)
    cell(row(data, 2, 34), 'A2', 'Top 15 features ranked by absolute test correlation with log10 MIC '
         '| 1,048 test sequences | Definitions and methods are provided on the Notes sheet.', 2)
    headers = ['Rank', 'SAE feature ID', 'Active on test (%)', 'Correlation with log10 MIC (r)',
               'Associated motifs', 'Physicochemical descriptors (signed coefficients)',
               'Explanation fidelity (ensemble r)']
    header = row(data, 4, 42)
    for letter, value in zip('ABCDEFG', headers):
        cell(header, letter + '4', value, 3)
    for i, (record, detail) in enumerate(zip(table, provenance['features']), 5):
        assert int(record['SAE feature ID']) == detail['feature_id']
        shade = (i - 5) % 2
        values = [detail['rank'], detail['feature_id'],
                  detail['test_active_count'] / detail['test_total'],
                  detail['direct_test_r_log10_mic'],
                  record['Associated motifs (+ / - activation)'].replace('; ', '\n'),
                  record['Physicochemical descriptors (signed coefficient)'].replace('; ', '\n'),
                  detail['surrogate_correlations']['ensemble_corr']]
        styles_by_column = [6 + shade, 6 + shade, 8 + shade, 10 + shade,
                            4 + shade, 4 + shade, 14 + shade]
        output_row = row(data, i, 76)
        for letter, value, style in zip('ABCDEFG', values, styles_by_column):
            cell(output_row, letter + str(i), value, style)
    finish_sheet(main_sheet, ['A1:G1', 'A2:G2'], 'A4:G19')

    definitions = [
        ('Scope and ranking', 'The 15 features with largest absolute Pearson correlation between '
         'activation and log10 MIC, among 6,004 features with a defined correlation. All 7,585 '
         'exported feature records were checked. Sorting uses unrounded correlations.'),
        ('SAE feature ID', 'Original feature identifier in the selected SAE dictionary; not a biological accession.'),
        ('Active on test (%)', 'Percentage of all 1,048 test sequences with feature activation > 0. '
         'Percentages are stored numerically and displayed to two decimal places.'),
        ('MIC correlation', 'Direct Pearson correlation across all test sequences, including zero '
         'activations. Negative r means higher activation accompanies lower MIC (greater potency). '
         'Correlation values are stored at full precision and displayed to three decimals.'),
        ('Motif signs and order', '+: motifs associated with higher activation; -: motifs associated '
         'with lower activation. Each list contains a 3-mer, a 4-mer, and a 5-mer, in that order. '
         'These signs refer to activation, not directly to MIC.'),
        ('Physicochemical coefficients', 'Four descriptors with the largest absolute ridge coefficients. '
         'A coefficient describes the fitted activation change per one training standard deviation of '
         'the descriptor, conditional on the other descriptors. Positive/negative signs refer to '
         'activation. R, W, S, and F denote arginine, tryptophan, serine, and phenylalanine fractions.'),
        ('Explanation fidelity', 'Pearson correlation of ensemble surrogate predictions with actual '
         'test activation. This measures how well the feature is explained, not its MIC association.'),
    ]
    methodology = [('Method note ' + str(i), note) for i, note in enumerate(provenance['notes'], 1)]
    entries = definitions + methodology + [
        ('Interpretation of repeated motifs', 'The negative-enrichment lists include tied minima, '
         'resolved alphabetically. Repeated motifs should not be read as uniquely defining each feature.'),
        ('Sources', 'Existing test activation labels, per-feature surrogate explanations, '
         'physicochemical feature weights, and motif feature evidence from the selected SAE pipeline.'),
    ]
    notes_sheet, notes_data = sheet([34, 120], 'B' + str(4 + len(entries)),
                                    {'ySplit': '4', 'topLeftCell': 'A5', 'activePane': 'bottomLeft',
                                     'state': 'frozen'})
    cell(row(notes_data, 1, 32), 'A1', 'Supplementary Table S1. Notes and definitions', 1)
    cell(row(notes_data, 2, 32), 'A2', 'Read these definitions when interpreting the feature table.', 2)
    note_header = row(notes_data, 4, 28)
    cell(note_header, 'A4', 'Item', 3)
    cell(note_header, 'B4', 'Definition / method', 3)
    for i, (label, description) in enumerate(entries, 5):
        # Do not point supplementary readers to a local provenance artifact.
        description = description.replace(' Individual surrogate fidelities and exact selected motif '
              'scores are retained in table4_top15_provenance.json.', '')
        output_row = row(notes_data, i, max(48, 16 * (len(description) // 110 + 2)))
        cell(output_row, 'A' + str(i), label, 12)
        cell(output_row, 'B' + str(i), description, 13)
    finish_sheet(notes_sheet, ['A1:B1', 'A2:B2'])

    content_types = '''<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>
<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
<Override PartName="/xl/worksheets/sheet2.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
</Types>'''
    package_rels = '''<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>'''
    workbook_rels = '''<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet2.xml"/>
<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
</Relationships>'''
    workbook = ET.Element('{%s}workbook' % NS)
    views = element(workbook, 'bookViews')
    element(views, 'workbookView', {'activeTab': '0'})
    sheets = element(workbook, 'sheets')
    for i, name in enumerate(['Table S1', 'Notes'], 1):
        element(sheets, 'sheet', {'name': name, 'sheetId': str(i), '{%s}id' % REL: 'rId' + str(i)})
    parts = {'[Content_Types].xml': content_types, '_rels/.rels': package_rels,
             'xl/_rels/workbook.xml.rels': workbook_rels}
    for name, tree in [('xl/workbook.xml', workbook), ('xl/styles.xml', styles()),
                       ('xl/worksheets/sheet1.xml', main_sheet), ('xl/worksheets/sheet2.xml', notes_sheet)]:
        parts[name] = b'<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(tree, encoding='utf-8')
    output = ROOT / 'Table_S1_SAE_features.xlsx'
    with zipfile.ZipFile(str(output), 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, content in parts.items():
            archive.writestr(name, content)
    with zipfile.ZipFile(str(output)) as archive:
        assert archive.testzip() is None
        for name in archive.namelist():
            ET.fromstring(archive.read(name))
        parsed = ET.fromstring(archive.read('xl/worksheets/sheet1.xml'))
        ns = {'s': NS}
        data_rows = parsed.findall('s:sheetData/s:row', ns)[3:]
        assert len(data_rows) == 15
        for parsed_row, detail in zip(data_rows, provenance['features']):
            cells = parsed_row.findall('s:c', ns)
            assert len(cells) == 7
            assert int(cells[1].find('s:v', ns).text) == detail['feature_id']
            assert float(cells[2].find('s:v', ns).text) == detail['test_active_count'] / detail['test_total']
            assert float(cells[3].find('s:v', ns).text) == detail['direct_test_r_log10_mic']
    print('Created and validated: ' + str(output))


if __name__ == '__main__':
    main()
