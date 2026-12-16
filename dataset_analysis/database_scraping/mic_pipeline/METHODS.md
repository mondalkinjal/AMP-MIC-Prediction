# Methods

## Dataset construction

### Data sources

Minimum inhibitory concentration (MIC) measurements against *Escherichia coli*
were assembled from three public antimicrobial peptide repositories: DBAASP
(Database of Antimicrobial Activity and Structure of Peptides), dbAMP 3.0, and
DRAMP 3.0. The three were chosen because they curate MIC values from the
primary literature under different inclusion criteria and different record
formats, so their union is broader than any one of them and their intersection
provides cross-database corroboration of individual labels. All sources were
retrieved on 29 July 2026.

DBAASP was queried through its REST API (`https://dbaasp.org/peptides`). The
paged peptide listing was traversed to enumerate all monomeric peptide
identifiers, and one record was then retrieved per identifier; requests were
issued through a bounded thread pool and cached on disk per peptide so that an
interrupted download resumes rather than restarts. Retrieval yielded 19,266
monomeric peptide records covering 16,450 distinct sequences, from which
135,487 rows carrying an MIC-type activity measurement were extracted. DBAASP
returns the concentration and its unit as separate structured fields, which
were retained verbatim so that inequality markers survived into the parsing
stage.

dbAMP 3.0 was obtained as the `dbAMP2024.zip` release archive
(`ycclab.cuhk.edu.cn/dbAMP/download/3.0/`), from which the peptide information
table `dbAMP3_pepinfo.xlsx` (35,600 records) was extracted. DRAMP 3.0 was
obtained as its eight `DRAMP3.0_new` spreadsheet exports (general, specific,
patent, clinical, natural, synthetic, antibacterial, and anti-Gram-negative
subsets). Four of these exports (`Antibacterial`, `natural`, `synthetic`,
`patent`) use a reduced schema with no target-organism field and were therefore
found to carry no MIC data; they contribute only qualitative activity labels
and were excluded. Note that the string "Antimicrobial", which appears as such
a label, contains the substring "MIC" and would be spuriously matched by a
naive keyword search.

### Species scoping and endpoint selection

Unlike DBAASP, dbAMP and DRAMP record every tested organism's activity for a
peptide inside a single free-text cell (`Targets` and `Target_Organism`
respectively). These cells were therefore split into organism-scoped segments
(on `&&` for dbAMP, on commas and semicolons for DRAMP) after stripping
reference markers and taxonomic group headers, and each segment was parsed
independently. Only segments naming *Escherichia coli* (matching
`Escherichia coli` or `E. coli`) were retained. Without this scoping the MIC
reported for a co-listed organism would be misattributed to *E. coli*.

Only MIC endpoints were admitted. Segments reporting EC50, IC50, MBC, MBIC,
LD50, LC50, GI50, CC50, MIC50, MIC90, or MIC99 were excluded unless an explicit
`MIC =` / `MIC <` / `MIC >` construction was also present, in which case
parsing began at the `MIC` token so that a preceding non-MIC value could not be
captured (17 segments excluded on this rule). A further 4,395 segments named
*E. coli* but reported activity only qualitatively, with no concentration
given, and were discarded. *E. coli* strains were pooled; the originating
strain designation is retained in the per-measurement output for downstream
stratification.

### MIC parsing and unit harmonisation

Concentrations were parsed against an explicit unit table enumerating every
spelling occurring in any of the three sources, covering both the U+00B5 MICRO
SIGN and U+03BC GREEK SMALL LETTER MU as well as the spelled-out prefix
"micro" (µM/μM/uM/microM, mM, nM, µg/ml/ug/ml/microg/ml, mg/L, mg/ml, ng/ml,
µg/L, in either letter case). A numeral was accepted as a concentration only
when a recognised unit token followed it; a number carrying no recognisable
unit was rejected and counted rather than assumed to be micromolar. This
adjacency requirement prevents strain identifiers embedded in prose — for
example `E. coli 08040726 (MIC = 150 microg/ml)` — from being read as
concentrations. Dispersion terms (`2.4 ± 0.7 µM`) were stripped before parsing
so that the standard deviation could not be mistaken for the value. Mass
concentrations were converted to micromolar using a molecular weight computed
as the sum of the constituent free amino acid masses less one water molecule
per peptide bond; 1 mg/L was treated as equivalent to 1 µg/ml. Only 32 records
across all three databases failed to parse (26 with an unrecognised unit, 6
with no unit anywhere in the record); these are enumerated with their stated
reason in the accompanying `rejected.csv`.

Parsing produced 35,323 usable *E. coli* MIC measurements: 18,363 from DBAASP,
12,126 from dbAMP, and 4,834 from DRAMP.

### Sequence filtering

Sequences were required to consist exclusively of the twenty standard
L-amino acids. This check was applied to the sequence as written, without case
normalisation, because DBAASP and dbAMP both denote D-amino acids by lowercase
letters (for example `AkTrVf`); upper-casing prior to the check would admit
these entries and collapse each D-peptide onto its L-configured counterpart,
assigning two chemically distinct molecules a single label. On this basis 7,367
measurements on non-standard sequences — D-amino-acid and stapled peptides —
were excluded. No length filter was applied; retained sequences span 1–204
residues (median 17), including 162 sequences shorter than five residues and
172 of fifty residues or more.

### Aggregation across measurements

Measurements were grouped by sequence and reduced to a single value per
sequence by a weighted geometric mean. The geometric mean was chosen because
MIC values originate from two-fold serial dilution assays and are therefore
uniform in logarithmic rather than linear space, and because the modelling
target is a log-transformed quantity: the geometric mean is the only summary
that commutes with the subsequent −log10 transform. Replicate weight for a
distinct value was taken as the maximum of its occurrence counts across the
three databases, so that genuine replicate determinations within one database
contribute proportionally while a single primary-literature record indexed by
two or three databases is counted once rather than triple-weighted.

Aggregation yielded 10,415 unique sequences with a mean of 2.09 contributing
measurements each. Of these, 1,523 sequences are supported by all three
databases and 5,930 by two, so 71.6% of labels carry cross-database
corroboration; 2,962 sequences derive from a single database.

### Censoring and the two released datasets

A substantial fraction of reported MICs are not point values: across all
35,323 measurements, 27,889 are exact, 5,762 are lower-bounded (`>`), 1,478 are
stated as a range, and 194 are upper-bounded (`<`). Censoring was preserved
through parsing and resolved only at dataset assembly, in two alternative ways,
yielding two datasets.

The **uncensored** dataset (7,222 sequences) retains only sequences for which
*every* contributing observation is a single exact number. A sequence was
excluded if any of its observations carried an inequality (2,625 sequences) or
was stated as a range (640 sequences; 3,193 in union) — a range such as
`4–8 µg/ml` no more states an MIC than an inequality does, asserting only that
the value lies between two dilutions.

The **censored** dataset (10,415 sequences) retains every sequence. Inequality
operators are dropped and the stated bound is used as the value
(`>128 µg/ml` → 128 µg/ml), and ranges collapse to the arithmetic mean of their
bounds. Two boolean columns, `had_inequality` and `had_range`, flag the
sequences whose label derives wholly or partly from these operations, so the
substitution remains auditable and can be filtered on post hoc. We emphasise
that dropping the inequality is a modelling choice and not a correction:
`>128 µg/ml` records that the peptide was *inactive* at the highest
concentration tested, and encoding it as MIC = 128 µg/ml renders an inactive
peptide moderately active. Conversely, the uncensored dataset contains no
confirmed inactives at all and is thus subject to a selection bias toward
peptides that produced a measurable MIC. A censored-regression (Tobit)
objective applied to the censored dataset, using the flags to identify the
censored observations, would be more faithful than either alternative and is
supported by the released columns.

Aggregated MICs span 0.005–1.28 × 10⁵ µM (median 14.1 µM; interquartile range
4.0–52.4 µM) in the censored dataset, and 0.005–3.43 × 10⁴ µM (median 8.0 µM)
in the uncensored dataset.

### Target transformation and data partitioning

Aggregated MIC values were transformed to −log10(MIC in µM), so that higher
values denote greater potency, and then min–max scaled to [0, 1] over the
dataset. The transform spans 6.84 log units in the uncensored dataset and 7.41
in the censored dataset. Scaling parameters and the closed-form inverse,
MIC = 10^−(activity·(max − min) + min), were serialised alongside each dataset
so that predictions can be returned to micromolar units.

Sequences were shuffled under a fixed seed (42) and split at the sequence level
into training, validation, and test partitions in an approximate 80/10/10 ratio,
with the training partition truncated down to the nearest multiple of 64 to
give an integral number of full mini-batches. This gives 5,760/731/731
sequences for the uncensored dataset and 8,320/1,047/1,048 for the censored
dataset. Because splitting is performed after aggregation to unique sequences,
no sequence appears in more than one partition and no label is shared across
partitions.

### Validation and availability

The assembled datasets were subjected to an automated assertion suite covering
label validity (no missing or NaN targets, all scaled activities within
[0, 1]), sequence integrity (standard L-residues only, no duplicate sequences,
no cross-partition leakage, training partition a multiple of 64), censoring
consistency (the uncensored set is a strict subset of the censored set and is
exactly its remainder after removing inequality- and range-derived sequences;
every measurement backing an uncensored sequence is exact), and plausibility of
the parsed values (no aggregated MIC outside 10⁻⁴–10⁵ µM arising from an exact
measurement; no known strain identifier appearing as a concentration). All
checks pass on the released datasets.

The pipeline is released as three scripts — source retrieval, dataset
construction, and validation — together with the raw downloads, and regenerates
both datasets deterministically. Supporting outputs are provided at every level
of aggregation: `measurements.csv` (35,323 rows, one per measurement, with
source database, originating strain, and the verbatim source text),
`per_sequence.csv` (10,415 rows, aggregated, with observation and source counts
and censoring flags), and `rejected.csv` (32 rows, each with a stated reason).

### Known limitations

Terminal modifications are not reflected in the computed molecular weight:
N-terminal acetylation (+42 Da) and C-terminal amidation (−0.98 Da) are
ignored, introducing a 1–2% error in the µg/ml → µM conversion for modified
peptides. The N- and C-terminus annotations are retained in the raw DBAASP
export for correction if required. *E. coli* strains are pooled under a single
label despite documented strain-to-strain variation in susceptibility, though
the strain designation is preserved per measurement. Finally, MIC values
originate from assays that differ in medium, inoculum, and readout across the
underlying primary literature, and no inter-laboratory normalisation was
attempted; the cross-database corroboration statistics above should be read as
a measure of redundancy in curation, not as independent replication.

---

## Table 1. Source contributions

| Database | Version / release | Records screened | *E. coli* records | MIC measurements | MIC storage format |
|---|---|---|---|---|---|
| DBAASP | REST API, accessed 29 Jul 2026 | 135,487 activity rows (19,266 peptides) | 24,344 | 18,363 | `concentration` + `unit` as separate structured fields |
| dbAMP | 3.0 (`dbAMP2024`) | 35,600 | 10,102 | 12,126 | `Targets` column, `&&`-separated, organism-scoped prose |
| DRAMP | 3.0 (`DRAMP3.0_new`) | 20,666 across 4 usable exports | 4,811 | 4,834 | `Target_Organism` column, comma-separated, organism-scoped prose |
| **Total** | | | | **35,323** | |

## Table 2. Dataset composition

| | Uncensored | Censored |
|---|---|---|
| Sequences | 7,222 | 10,415 |
| Train / validation / test | 5,760 / 731 / 731 | 8,320 / 1,047 / 1,048 |
| MIC range (µM) | 0.005 – 3.43 × 10⁴ | 0.005 – 1.28 × 10⁵ |
| Median MIC (µM) | 8.0 | 14.1 |
| −log10 span (log units) | 6.84 | 7.41 |
| Sequences with an inequality-derived label | 0 | 2,625 |
| Sequences with a range-derived label | 0 | 640 |
