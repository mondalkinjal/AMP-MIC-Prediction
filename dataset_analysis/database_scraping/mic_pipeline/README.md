# E. coli MIC pipeline — DBAASP + dbAMP + DRAMP

Self-contained. Downloads all three databases from source and produces two
datasets. **No file outside this directory is written or modified**; the
original scripts and CSVs in the parent directory are untouched.

## Run

```bash
module load python/3.10.10/gcc          # only Python here with pandas/requests
python3 -m pip install --user openpyxl  # not in the module

python3 fetch_sources.py     # -> raw/   (skips what is already downloaded)
python3 build_dataset.py     # -> out/
python3 validate.py          # 19 checks
```

`raw/` is already populated, so `fetch_sources.py` is a no-op unless you pass
`--force`. A cold DBAASP download takes ~25 min and is cached per peptide, so
an interrupted run resumes.

## Files

| file | role |
|---|---|
| `mic_units.py` | unit table, MIC parser, censoring, molecular weight |
| `fetch_sources.py` | downloads DBAASP (API), dbAMP 3.0, DRAMP 3.0 |
| `build_dataset.py` | parses all three, builds both datasets |
| `validate.py` | assertions for every bug that was fixed |
| `raw/` | the downloaded sources |
| `out/` | the generated datasets |

## The two datasets

Both use the `id,sequence,activity,partition` schema of the original
`Ecoli_all_sources_partition3.csv`, so either is drop-in.

### 1. `out/Ecoli_MIC_uncensored.csv` — 7,222 sequences

Only sequences whose **every** observation is a single exact number. A
sequence is excluded if any observation is `>`, `<`, **or a range** — a range
like `4-8 µg/ml` does not state a MIC either, only that it lies somewhere
between two dilutions.

- train / val / test = 5,760 / 731 / 731
- `-log10` span 6.84 log units
- excluded: 2,625 sequences for an inequality, 640 for a range (3,193 union)

### 2. `out/Ecoli_MIC_censored.csv` — 10,415 sequences

Every sequence. **Inequalities have the operator dropped and the stated bound
used as the value** (`>128 µg/ml` → 128 µg/ml). Ranges collapse to the
arithmetic mean.

- train / val / test = 8,320 / 1,047 / 1,048
- `-log10` span 7.41 log units
- extra columns: `had_inequality`, `had_range`, `n_observations`,
  `n_sources`, `sources`

`had_inequality` (2,625 sequences) and `had_range` (640) mark labels that
came wholly or partly from a dropped inequality or an averaged range, so the
choice stays auditable and you can filter on either later.

### Supporting output

| file | rows | what |
|---|---|---|
| `out/measurements.csv` | 35,323 | one row per measurement, with provenance |
| `out/per_sequence.csv` | 10,415 | aggregated, with `in_uncensored` flag |
| `out/rejected.csv` | 32 | everything not parsed, **with a stated reason** |
| `out/scaler_*.pkl` | | MinMax params + the inverse formula |

## Source contributions

| database | measurements | how MIC is stored |
|---|---|---|
| DBAASP | 18,363 | API, `concentration` + `unit` as separate structured fields |
| dbAMP 3.0 | 12,126 | `Targets` column, `&&`-separated, species-scoped prose |
| DRAMP 3.0 | 4,834 | `Target_Organism` column, comma-separated, species-scoped prose |

Censoring across all measurements: 27,889 exact · 5,762 `>` · 1,478 range ·
194 `<`.

Cross-database corroboration: **1,523** sequences appear in all three
databases, **5,930** in two, 2,962 in one.

## Rules

- **Explicit unit table.** Every spelling in the sources is enumerated
  (`µM`/`μM`/`microM`/`uM`/`mM`/`nM`, `µg/ml`/`microg/ml`/`mg/L`/`mg/ml`/…).
  Anything else is rejected with a reason, never assumed to be µM. 1 mg/L is
  treated as 1 µg/ml.
- **A number counts only if a known unit follows it**, so a strain ID cannot
  become a concentration.
- **Ranges → arithmetic mean** of the bounds, in the censored dataset only.
  The uncensored dataset excludes them outright.
- **Aggregation across measurements → weighted geometric mean.** MIC comes
  from two-fold dilution series, uniform in log space, and the pipeline
  applies `-log10` afterwards, so the geometric mean is the only one that
  commutes with the transform. This is separate from the range rule above.
- **Replicate weight** = max over databases of the count within that
  database, so replicates inside one database count while the same record
  re-indexed by two databases counts once.
- **Species-scoped parsing** for dbAMP/DRAMP, which list every organism's
  activity in a single cell. Without scoping, *Campylobacter*'s MIC gets
  attributed to E. coli.
- **Non-MIC endpoints excluded**: EC50, IC50, MBC, MBIC, LD50, LC50, GI50,
  CC50, MIC50, MIC90, MIC99.
- **Case-sensitive sequence check.** D-amino acids are written lowercase in
  DBAASP and dbAMP (`AkTrVf`); upper-casing before the check would merge each
  D-peptide with its L twin under one label.
- **UTF-8 BOM** handled on every read.

## Exclusions

- **7,367 measurements on non-standard sequences** — D-amino acid peptides
  and stapled peptides written with `Ⓚ`. Set the check in `mic_units.is_standard`
  to accept them if you want them as distinct entities, but the downstream
  model would then see lowercase in its alphabet.
- **4,395 segments list E. coli with no MIC given** (qualitative annotation).
- **32 rejected** with a reason, mostly dbAMP `>619`/`>256` rows that carry no
  unit anywhere.
- **4 DRAMP files carry no MIC data** (`Antibacterial`, `natural`, `synthetic`,
  `patent`) — reduced schema whose `Activity` column holds labels like
  `Antimicrobial`. Note "Anti**mic**robial" contains "MIC" and fools a naive
  substring search.

## Caveats

- **Terminal modifications are not in the molecular weight.** N-terminal
  acetyl (+42 Da) or C-terminal amide (−0.98 Da) is ignored — a 1–2% error on
  the µg/ml→µM conversion for modified peptides. `raw/dbaasp_raw.csv` carries
  `n_terminus` / `c_terminus` if you want to correct it.
- **Strains are pooled** under "E. coli". `out/measurements.csv` keeps
  `detail` if you want to stratify.
- **Dropping the inequality is a modelling choice, not a correction.**
  `>128 µg/ml` means the peptide was inactive at the highest concentration
  tested; recording it as MIC = 128 makes an inactive peptide look
  moderately active. The censored dataset does this by request and flags it
  in `had_inequality`. A censored-regression (Tobit) loss on the same column
  would be more faithful.
- **The uncensored dataset has no confirmed inactives at all.** It trains
  only on peptides that produced a measurable MIC, which is a selection bias
  for candidate ranking.
