#!/usr/bin/env python3
"""
MIC parsing: units, censoring, molecular weight.

Rules, each one fixing a defect found in the original pipeline:

 1. EXPLICIT UNIT TABLE. Every unit spelling occurring in any source is
    enumerated. Anything else is a parse FAILURE that gets counted and
    reported -- never silently assumed to be uM.

 2. A NUMBER ONLY COUNTS IF A KNOWN UNIT FOLLOWS IT. Taking the first number
    in a string turned "E. coli 08040726 (MIC = 150microg/ml)" into
    8,040,726 uM.

 3. RANGES KEEP BOTH BOUNDS; the point estimate is their ARITHMETIC MEAN.

 4. INEQUALITIES keep their operator here. How to treat them is decided by
    the caller, not baked in at parse time.

 5. MW RETURNS None for anything outside the 20 standard L-residues, rather
    than scoring unknown residues 0 or 110.
"""

import re

# --------------------------------------------------------------------------
# molecular weight
# --------------------------------------------------------------------------

AA_WEIGHTS = {
    'A': 89.09, 'R': 174.20, 'N': 132.12, 'D': 133.10, 'C': 121.16,
    'E': 147.13, 'Q': 146.15, 'G': 75.07, 'H': 155.16, 'I': 131.17,
    'L': 131.17, 'K': 146.19, 'M': 149.21, 'F': 165.19, 'P': 115.13,
    'S': 105.09, 'T': 119.12, 'W': 204.23, 'Y': 181.19, 'V': 117.15,
}
WATER = 18.015
STANDARD = set(AA_WEIGHTS)


def is_standard(sequence):
    """
    True only for sequences of the 20 standard L-amino acids.

    Case is significant and must NOT be normalised first. DBAASP and dbAMP
    both write D-amino acids as lowercase ('AkTrVf', 'WGRRCCGWGaGRRYCVRW').
    Upper-casing before this check would admit them and collapse each
    D-peptide onto its L twin -- two distinct molecules under one label.
    """
    s = (sequence or '').strip()
    return bool(s) and all(c in STANDARD for c in s)


def peptide_mw(sequence):
    """MW in Da, or None if the sequence is not all-standard.

    MW = sum(free amino acid masses) - (n-1) * water
    """
    s = (sequence or '').strip()
    if not is_standard(s):
        return None
    return sum(AA_WEIGHTS[c] for c in s) - WATER * (len(s) - 1)


# --------------------------------------------------------------------------
# units
# --------------------------------------------------------------------------

def _normalise_unit(tok):
    """
    Fold the many spellings onto one key.

    U+00B5 MICRO SIGN and U+03BC GREEK MU both occur, sometimes in the same
    file, and 'micro' also appears spelled out. After folding, case is
    dropped -- 'mM' -> 'mm' stays distinct from 'uM'/'microM' -> 'um'
    because mu is not the letter m.
    """
    t = tok.strip().replace('µ', 'μ')
    t = re.sub(r'micro', 'μ', t, flags=re.IGNORECASE)
    return re.sub(r'\s+', '', t.lower())


# canonical key -> (kind, factor)
#   'molar' factor converts to uM;  'mass' factor converts to ug/ml
# 1 mg/L == 1 ug/ml. The precomputed MIC_uM column in the old derived CSVs
# gets this wrong by 1000x, which is why raw text is reparsed.
UNIT_TABLE = {
    'μm': ('molar', 1.0),      'um': ('molar', 1.0),
    'mm': ('molar', 1000.0),   'nm': ('molar', 0.001),
    'μg/ml': ('mass', 1.0),    'ug/ml': ('mass', 1.0),
    'mg/l': ('mass', 1.0),     'mg/ml': ('mass', 1000.0),
    'ng/ml': ('mass', 0.001),  'μg/l': ('mass', 0.001),
}

_UNIT_PATTERN = '|'.join(re.escape(u) for u in sorted(
    {'µM', 'μM', 'uM', 'microM', 'mM', 'nM',
     'µg/ml', 'μg/ml', 'ug/ml', 'microg/ml',
     'µg/mL', 'μg/mL', 'ug/mL', 'microg/mL',
     'mg/L', 'mg/l', 'mg/ml', 'mg/mL', 'ng/ml', 'ng/mL',
     'µg/L', 'μg/L'}, key=len, reverse=True))

# Longest first: with the character class in front, ">=100" would match ">"
# and then choke on "=100", silently dropping every >= / <= record.
_OP = r'>>|<<|>=|<=|[<>≤≥]'

_MEASUREMENT_RE = re.compile(
    r'(?P<op>' + _OP + r')?\s*'
    r'(?P<lo>\d+(?:[.,]\d+)?)'
    r'(?:\s*[-–]\s*(?P<hi>\d+(?:[.,]\d+)?))?'
    r'\s*(?P<op2>[<>≤≥])?\s*'          # dbAMP writes "64.0<μM"
    r'(?P<unit>' + _UNIT_PATTERN + r')', re.IGNORECASE)

_BARE_RE = re.compile(
    r'^\s*(?P<op>' + _OP + r')?\s*'
    r'(?P<lo>\d+(?:[.,]\d+)?)'
    r'(?:\s*[-–]+\s*>?\s*(?P<hi>\d+(?:[.,]\d+)?))?'
    r'\s*(?:±\s*\d+(?:[.,]\d+)?)?'
    r'\s*(?P<op2>[<>≤≥])?\s*$')

# "2.4±0.7μM" is MIC 2.4 with sd 0.7. Strip the dispersion first or the
# unit-adjacency rule latches onto it ("32±0μg/ml" -> 0 ug/ml). DRAMP writes
# "6.7 _± 2.9 microM" with a stray underscore, so eat those too.
_PLUSMINUS_RE = re.compile(r'[\s_]*[±][\s_]*\d+(?:[.,]\d+)?')

_EMPTY = ('', 'nan', 'na', 'none', '-', 'nd')


class MicValue:
    """One parsed measurement. `lo`/`hi` are in uM (molar) or ug/ml (mass)."""

    __slots__ = ('lo', 'hi', 'censor', 'kind', 'unit_raw')

    def __init__(self, lo, hi, censor, kind, unit_raw):
        self.lo, self.hi = lo, hi
        self.censor = censor          # 'exact' | 'gt' | 'lt' | 'range'
        self.kind = kind              # 'molar' | 'mass'
        self.unit_raw = unit_raw

    def point(self):
        """Point estimate. A range collapses to the ARITHMETIC MEAN of its
        bounds; an inequality yields its stated bound."""
        if self.censor == 'range' and self.hi:
            return (self.lo + self.hi) / 2.0
        return self.lo

    def to_uM(self, sequence=None, mw=None):
        """Convert to uM. Mass units need a molecular weight.
        Returns (value_uM, error_or_None)."""
        v = self.point()
        if self.kind == 'molar':
            return v, None
        if mw is None:
            mw = peptide_mw(sequence)
        if mw is None or mw <= 0:
            return None, 'no_mw'
        return v * 1000.0 / mw, None

    def __repr__(self):
        body = (f'{self.lo:g}-{self.hi:g}' if self.censor == 'range'
                else f'{self.lo:g}')
        op = {'gt': '>', 'lt': '<'}.get(self.censor, '')
        return f'<MIC {op}{body} {self.unit_raw}>'


def _censor(op):
    if op in ('>', '≥', '>=', '>>'):
        return 'gt'
    if op in ('<', '≤', '<=', '<<'):
        return 'lt'
    return 'exact'


def parse_mic(text, default_unit=None):
    """
    Parse a MIC string into (list_of_MicValue, error).

    `text` may be prose ("E. coli 08040726 (MIC = 150microg/ml)"), a tidy
    value ("=7.66μg/ml"), or a bare number when `default_unit` is supplied
    out of band (the DBAASP case, which has separate concentration and unit
    columns).

    `error` is None on success, else 'empty' | 'no_unit' | 'unknown_unit'.
    A number with no recognisable unit is NEVER assumed to be uM.
    """
    if text is None:
        return [], 'empty'
    s = str(text).strip()
    if s.lower() in _EMPTY:
        return [], 'empty'
    s = _PLUSMINUS_RE.sub('', s)

    out = []
    for m in _MEASUREMENT_RE.finditer(s):
        entry = UNIT_TABLE.get(_normalise_unit(m.group('unit')))
        if entry is None:
            continue
        kind, factor = entry
        lo = float(m.group('lo').replace(',', '.')) * factor
        hi_raw = m.group('hi')
        hi = float(hi_raw.replace(',', '.')) * factor if hi_raw else lo
        cen = 'range' if hi_raw else _censor(m.group('op') or m.group('op2'))
        out.append(MicValue(lo, hi, cen, kind, m.group('unit')))
    if out:
        return out, None

    if default_unit:
        entry = UNIT_TABLE.get(_normalise_unit(default_unit))
        if entry is None:
            return [], 'unknown_unit'
        kind, factor = entry
        m = _BARE_RE.match(s)
        if not m:
            return [], 'no_unit'
        lo = float(m.group('lo').replace(',', '.')) * factor
        hi_raw = m.group('hi')
        hi = float(hi_raw.replace(',', '.')) * factor if hi_raw else lo
        cen = 'range' if hi_raw else _censor(m.group('op') or m.group('op2'))
        return [MicValue(lo, hi, cen, kind, default_unit)], None

    return [], ('unknown_unit' if re.search(r'\d', s) else 'no_unit')
