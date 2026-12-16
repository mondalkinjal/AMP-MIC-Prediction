# Methods — dataset construction (condensed)

*Escherichia coli* MIC measurements were assembled on 29 July 2026 from three
public antimicrobial peptide repositories: DBAASP, retrieved through its REST
API as 19,266 monomeric peptide records covering 16,450 sequences and 135,487
activity rows; dbAMP 3.0, retrieved as the `dbAMP2024` release archive
(`dbAMP3_pepinfo.xlsx`, 35,600 records); and DRAMP 3.0, retrieved as its eight
`DRAMP3.0_new` spreadsheet exports, of which four proved to use a reduced
schema carrying no target-organism field and hence no MIC data, leaving 20,666
records across the four usable exports. Because dbAMP and DRAMP record every
tested organism's activity within a single free-text cell, these cells were
split into organism-scoped segments and parsed independently, retaining only
segments naming *E. coli*, so that a co-listed organism's MIC could not be
misattributed; *E. coli* strains were pooled, with the strain designation
retained per measurement. Only MIC endpoints were admitted, with EC50, IC50,
MBC, MBIC, LD50, LC50, GI50, CC50, MIC50, MIC90, and MIC99 excluded, and 4,395
segments naming *E. coli* without any stated concentration discarded.
Concentrations were parsed against an explicit table enumerating every unit
spelling occurring in the sources (covering both the micro sign and Greek mu,
and the spelled-out "micro" prefix), with a numeral accepted only when a
recognised unit token followed it — an adjacency requirement that prevents
strain identifiers embedded in prose from being read as concentrations — and
mass units converted to micromolar via a molecular weight computed from the
constituent residue masses; 32 records whose units were unrecognisable or
absent were discarded and are enumerated with their reason. Sequences were
required to consist exclusively of the twenty standard L-amino acids, checked
without case normalisation because DBAASP and dbAMP denote D-residues by
lowercase letters and upper-casing first would collapse each D-peptide onto its
L counterpart; this excluded 7,367 measurements on D-amino-acid and stapled
peptides. Parsing yielded 35,323 measurements (18,363 DBAASP, 12,126 dbAMP,
4,834 DRAMP), which were grouped by sequence and reduced to one value per
sequence by a weighted geometric mean — appropriate because MICs arise from
two-fold dilution series and are uniform in log space — with replicate weight
taken as the maximum count across databases so that a single primary record
indexed by several databases is not multiply weighted, giving 10,415 unique
sequences at a mean of 2.09 measurements each, of which 1,523 are corroborated
by all three databases and 5,930 by two. Since 7,434 of the 35,323 measurements
are censored (5,762 `>`, 194 `<`, 1,478 stated as ranges), two datasets were
released: an *uncensored* set of 7,222 sequences, retaining only those whose
every observation is a single exact number and excluding any sequence touched
by an inequality (2,625) or a range (640), and a *censored* set of all 10,415
sequences, in which inequality operators are dropped in favour of the stated
bound (`>128 µg/ml` → 128 µg/ml) and ranges collapse to the arithmetic mean of
their bounds, with `had_inequality` and `had_range` flags marking these labels
so the substitution — a modelling choice rather than a correction, since
`>128 µg/ml` in fact records inactivity — remains auditable and filterable.
Aggregated MICs were transformed to −log10(MIC in µM) and min–max scaled to
[0, 1], with the scaling parameters and closed-form inverse serialised for
recovery of micromolar predictions, then shuffled under a fixed seed and split
at the sequence level into training, validation, and test partitions in an
approximate 80/10/10 ratio with the training partition truncated to the nearest
multiple of 64, giving 5,760/731/731 sequences for the uncensored dataset and
8,320/1,047/1,048 for the censored dataset; because splitting follows
aggregation to unique sequences, no sequence or label is shared across
partitions.
