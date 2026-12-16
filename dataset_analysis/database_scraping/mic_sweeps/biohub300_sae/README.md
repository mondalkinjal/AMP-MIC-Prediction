# biohub300 SAE — MIC interpretability pipeline

A JumpReLU sparse autoencoder over ESM-C CLS embeddings of the biohub300 peptide
set, used to explain *E. coli* MIC in terms of sequence motifs and
physicochemistry.

This README covers **selection onward** — picking a winner from the 144-cell
stage-3 grid, running the biology chain, and producing the final rankings and
comparison. For everything upstream of that (activation cache, SAE training,
the 144-cell surrogate array itself) see **`REPRODUCE_STAGE3.md`**, which
documents stages 0–4b with cost, failure modes and cold-start commands.
Superseded stage-0/1/2 code is in `archive_superseded_code/`.

---

## 1. Environment

`env.sh` is sourced by every script and takes one argument selecting a conda
environment:

```bash
source env.sh regression   # regression_updated — pandas/numpy/sklearn/scipy (CPU stages)
source env.sh biohub       # ESMC_BioHub      — torch + ESM-C (GPU stages 02 only)
```

It exports (all under `PROJ=/scratch/zt1/project/energybio/user/kinjal14`):

| variable | points at |
|---|---|
| `SAE_DIR` | this directory |
| `ESMC_DIR` | `.../esm-AxP-GDL/models/esmc_contrastive` — the four pipeline scripts stages 03–07 call |
| `SAE_MODEL_PATH` | ESM-C encoder checkpoint `.../esmc_biohub_300m/mlm0.1_t1.0_lr0.0001/best_checkpoint` |
| `SAE_DATASET` | `.../mic_pipeline/out/Ecoli_MIC_censored.csv` — sequences, `activity` (= −log10 MIC), `partition` (1 train / 2 val / 3 test) |
| `ACT_CACHE` | `activations/cls_activations_biohub300.npz` (36 MB) |
| `SAE_OUTPUT_PATH` | `sae_output/esm_jumprelu_sae_biohub300_selected` — the installed SAE |
| `HP_DIR` | `hp_sweep` — `stage3/<tag>/` holds all 144 trained SAEs |
| `FEATSEQ_DIR`, `ACT_DIR`, `INTERP_DIR`, `MOTIF_DIR`, `PHYS_DIR`, `COMBINED_DIR` | stage 02–07 output dirs |

**`ACT_CACHE` is a hard requirement of `sae_analyse_cached.py`.** Only
`archive_superseded_code/cache_activations.py` can rebuild it.

---

## 2. Installed model

`ex8_l0c1e-04_lr1e-04_bw0.5_th0.05`, installed 2026-08-25 by `--rule pareto`.
Stages 02–07 and both potency rankings were re-run against it the same day, so
everything in §7 is this model.

| | |
|---|---|
| d_sae | 7,680 (expansion 8) |
| l0_coefficient / bandwidth / init threshold | 1e-4 / 0.5 / 0.05 |
| lr / steps / seed | 1e-4 / 300,000 / 42 |
| val L0 | 219.4 (2.86% of d_sae) |
| val MSE / explained variance | 2.52e-06 / 0.99914 |
| test MSE / explained variance | 4.19e-06 / 0.99853 |
| alive / dead | 7,585 / 95 (1.2%) |
| probe val / test R² | 0.6122 / 0.6391 |
| features \|MIC r\| > 0.30 | 257 in-sample; **208 held-out** over all alive; **207 in the top-1000 dump the biology ran on** (see §6) |
| median explainability of the 207 | 0.641 |
| median \|MIC r\| among the 207 | 0.501 |
| fraction of d_sae in the band | 0.0335 |

Source of every row: `sae_output/.../{cfg,metrics}.json` and the installed
tag's row in `stage3_surrogate/score_report.csv`.

Provenance is written to `sae_output/.../selected_from.json` at install time.
Read it before trusting this table — it is the only record of what is actually
on disk, and §10.7 covers the commands that write it. The three
`sae_output/..._selected__archived_*` directories are prior winners, each with
its own `selected_from.json`; nothing was overwritten.

### The selection rule

Rank configs on the **median surrogate score (ensemble r) of features with
\|MIC PCC\| > 0.30**, read against the **fraction of the dictionary in that band**
(`n>0.30 / d_sae`). Three findings shaped this, all reproducible from
`stage3_surrogate/score_report.csv`:

- **Reconstruction does not discriminate.** val explained variance spans
  0.9928–0.9995 across all 144 configs. MSE spans 14x and correlates −0.15 with
  log L0 and +0.13 with gated explainability. Across the full grid the sparsest
  config (L0 4.5) reconstructs at 3.56e-06 against 2.48e-06 at the densest
  (L0 685.1) — **152x more active features for a 30% MSE gain**. Treat MSE as a
  sanity floor, never a ranking key.
- **L0 is the real axis.** It correlates **+0.83** with log(frac_of_dsae) and
  **−0.64** with gated explainability. The frac-vs-explainability trade-off is
  the L0 choice in disguise.
- **Gated explainability alone selects degenerate models.** 51 of 144 configs
  sit within 0.02 of its maximum, and it is anti-correlated with band size
  (r = −0.68 vs log n>0.30). Maximising it returns a 99.8%-dead dictionary with
  10 features in the band. Always read it against the fraction.

Applying that rule to the 144-cell grid: 14 configs are Pareto-efficient on
(`frac_of_dsae`, `median_ens_gated`), 10 of them clear the 0.50 band-quality
floor, and the largest `frac_of_dsae` among those is
`ex8_l0c1e-04_lr1e-04_bw0.5_th0.05` at 0.0335. The four rejected at step 2 are
the high-`frac` end of the frontier, where the band grows to 0.0474 but its
median \|MIC r\| decays to 0.40–0.44. Reproduce the whole frontier with
`python3 select_stage3_winner.py --dry-run`, which prints all 14 with the
rejections marked.

**This config is what the default rule returns** — no `--tag` needed. Pinning is
only for overriding the rule; §10.7 has the syntax.

---

## 3. Pipeline

```
env.sh                       sourced by everything

--- rank the grid, pick a winner --------------------------------------------
hp_report.py                 collate hp_sweep/stage3/*/metrics.json
                               -> hp_sweep/hp_sweep_results_stage3.csv
                             collation only -- no winner is picked here
make_surrogate_grid.py       -> stage3_surrogate/configs.tsv (144 rows)
run_stage3_surrogate.sh      sbatch array: surrogates for every ALIVE feature
                             of all 144 configs        [see REPRODUCE_STAGE3.md]
stage3_surrogate_report.py   -> stage3_surrogate/results.csv
stage3_score_report.py       -> stage3_surrogate/score_report.{csv,md}
select_stage3_winner.py      archive current SAE, install the winner

--- the chain (submit_post_sweep.sh submits all seven with dependencies) -----
08_post_sweep.sh             gate: archive outputs -> report -> select -> install
02_analyse_sae.sh            dump top-N feature activations          (GPU)
03_prepare_features.sh       feature activation CSVs
04_surrogate.sh              motif + physicochemical surrogates
05_motif_biology.sh          -> motif_feature_evidence.csv
                                motif_biology_atlas.csv
06_physchem_biology.sh       -> feature_descriptor_weights_signed.csv
07_rankings.sh               the deliverable -- runs both of:
                               make_potency_rankings.py
                                 -> motif_potency_ranking.csv
                                 -> physchem_potency_ranking.csv
                               compare_motif_physchem.py
                                 -> motif_physchem_comparison.csv
```

**Stage 07 changed on 2026-08-28.** It used to be
`07_combined_explanations.sh` (cross-surrogate convergence, archetype
synthesis, design rules). Nothing downstream read any of it, while the two
scripts that build the actual deliverable were never in the chain at all — they
were run by hand, so a winner swap could leave the top-level rankings
describing a superseded SAE with nothing to catch it. Stage 07 is now
`07_rankings.sh`, which runs exactly those two scripts. The old stage lives in
`archive_superseded_code/` and its last outputs in `combined_explanation_outputs/`.

**Stages 05 and 06 were trimmed the same day**, to the five CSVs the rankings
consumed at the time (three of those five survive today — see below). Stage 05 lost its concordance JSON, its markdown report and the
`feature_potency_directions` / `motif_family_summary` / `motif_family_pwms`
byproducts (1,285 → 916 lines); stage 06 lost the archetype clustering, decile
response curves, chemical-niche landscape, measured-optimum curves, motif
cross-tab, concordance JSON and report (1,506 → 631 lines), along with the
`--n-archetypes`, `--n-deciles`, `--motif-evidence-file` and `--motif-atlas-file`
flags. Everything still computed feeds a column of the ranking or the chemistry
comparison — verified by rerunning both stages and diffing those five CSVs.

**Stage 05 lost `empirical_association` too** (2026-08-28, on request), taking
`build_kmer_index`, `benjamini_hochberg`, `adjusted_effects`, the `COVARIATES`
list and the `--scaler-file` / `--min-motif-sequences` flags with it — 916 → 727
lines. This was the only measured-MIC test in the pipeline: the atlas drops from
51 to 37 columns and `motif_potency_ranking.csv` from 14 to 10 (and to 8 later
that day, §5), losing
`adjusted_fdr`, `n_peptides_with_motif`, `raw_activity_delta` and
`raw_log10_mic_effect`. Every surviving column is bit-identical and motif ranks
and directions are unchanged; `physchem_potency_ranking.csv` and
`motif_physchem_comparison.csv` are untouched. **The ranking now rests entirely
on the SAE-implied effect with no independent check against measured MIC** (§7).

**Stage 05 then lost `structural_context` and `longest_cationic_run`**
(2026-08-28, on request) — 727 → 650 lines, and the mic/discovery load in
`main()` went with it since nothing else used it. The atlas drops 37 → 31
columns and the chemistry comparison 26 → 20 descriptors. Removed:
`longest_cationic_run`, `mean_relative_position`, `n_terminal_fraction`,
`c_terminal_fraction`, `face_cosine`, `on_hydrophobic_face_fraction`. The 20
surviving d values are identical to 1e-12 and `motif_potency_ranking.csv` is
byte-identical. `hydrophobic_periodicity` and the three Chou-Fasman propensities
were **kept** at that point — they were descriptors in the chemistry comparison,
which had become their only consumer once `mechanistic_class` was removed later
that day (below). They went on 2026-08-29 (next entry).
**Stage 05 then lost the whole BLOSUM62 family layer and `mechanistic_class`**
(2026-08-28, on request) — 650 → 431 lines. Gone: `motif_family_membership.csv`,
`blosum_matrix`, `cluster_families`, `family_consensus`, `summarise_families`,
the `--max-family-motifs` / `--family-distance` flags, the Bio
`substitution_matrices` import, and six now-unused scipy/stdlib imports.
`aggregate_motif_effects` became `motif_universe`: the ranking pools the
evidence itself, so the atlas is now just `motif`, `k` and the chemical
descriptors (31 → 22 columns).

**Stage 05 then lost its seven structural descriptors** (2026-08-29, on
request) — the atlas goes 22 → 15 columns and the chemistry comparison 20 → 13
descriptors. Removed from `motif_descriptors`, along with the
`helical_wheel_vector` helper, the three Chou-Fasman tables and the now-unused
`math` / `re` imports: `hydrophobic_moment`, `amphipathicity_ratio`,
`helix_propensity`, `sheet_propensity`, `turn_propensity`,
`longest_hydrophobic_run`, `hydrophobic_periodicity`. The reasoning is that a
k = 3–5 window has no secondary structure of its own, so these were reporting
k-mer composition in a structural vocabulary the fragment cannot support.

Layer A never touched the atlas, so **`motif_potency_ranking.csv` and
`physchem_potency_ranking.csv` are both byte-identical** (verified by rebuild),
and `motif_physchem_comparison.csv` is the old file **minus exactly those seven
rows** — the 13 surviving d values are unchanged. The physchem side was left
alone by explicit decision: `hydrophobic_moment_helix` (rank 2, +0.041) and
`hydrophobic_moment_sheet` (rank 6, +0.013) come from stage 4's
`sequence_feature_matrix`, are computed over the whole peptide rather than a
k-mer, and stay in `physchem_potency_ranking.csv`.

**Stage 06 lost `descriptor_potency_consensus.csv`** the same day — 631 → 517
lines, taking `pool_descriptor_consensus`, `direct_descriptor_sar` and the
`--min-phys-fidelity` flag (removed from `06_physchem_biology.sh`; passing it
now fails).

**Stage 06 was then cut to the weights alone** (2026-08-28, on request) — 517 →
278 lines. `build_feature_profiles` now emits three columns, `descriptor`,
`mediated_dlog10_mic_per_sd`, `evidence_weight`, and computes nothing else.
Removed: the per-feature `profiles` frame, the activation-decile dose-response,
the chemical-niche Cohen's d block, and the whole length-residualised duplicate
of the Ridge fit — with `residualise`, `participation_ratio`,
`partial_correlation`, `CANONICAL`, `DESCRIPTOR_LABEL`, `DESCRIPTOR_AXIS` and
the `spearmanr` import. The output goes 11 columns → 3.

Unlike the others this one **was verified by re-running the pipeline**, since it
touches the code path that generates the numbers: same 7,659 rows, and
`descriptor` / `mediated_dlog10_mic_per_sd` / `evidence_weight` identical at
**max|diff| = 0**. The rankings rebuilt from the re-run output all `MATCH`.

Two consequences worth knowing. **`feature_id` is gone from the weights file**,
so a descriptor's votes can no longer be traced back to individual features, and
`direction_r` / `phys_fidelity_test_r` — the two factors whose product *is*
`evidence_weight` — are gone with it, so a weight can no longer be decomposed
after the fact. Re-running stage 06 is the only way back to either. And **the
runtime collapsed**: a full stage-06 run is now ~55 s, not the 3 h its `#SBATCH`
block reserves.

Both were verified without a pipeline rerun: the atlas is a pure function of
`motif_feature_evidence.csv`, so it was rebuilt from the existing evidence and
joined against the old — same 3,681 motifs, exactly the 9 dead columns dropped,
21 shared descriptors agreeing to 2.8e-14 — and
`motif_physchem_comparison.csv` rebuilt from it is byte-identical. The rankings
and the comparison all still reproduce `MATCH`.

**This removes the only check on window redundancy.** `family_id` was what
flagged `GYCF`/`YCFT`/`FTAC`/`ACYL` as four windows over `GYCFTACYLR`. Nothing
in the pipeline collapses them now — they each get a near-identical score and
sit as separate rows near the top of the ranking. Judge blocks of similar
top-ranked motifs by eye.

The pre-trim files are in the session backup and in
`archive_superseded_code/pre_family_trim_20260828/`, not in git: **these
pipelines are untracked**, so those are the only copies. Note both pipelines
live in `$ESMC_DIR` and are shared with `censored_sae`, which was trimmed too —
that arm's stage 05/06 will now produce the reduced outputs.

---

## 4. Reproducing, step by step

Assumes the 144 SAEs and the surrogate array are already done
(`REPRODUCE_STAGE3.md` §8 if not). This section is the happy path; **§10 is the
per-script reference** — every flag, its default, and the `file:line` for each
value that has no flag.

```bash
cd $SAE_DIR
source env.sh regression
```

**a. Collate the grid metrics.** Source of every reconstruction / L0 / d_sae /
MIC-fraction number used in selection:

```bash
python3 hp_report.py --stages stage3 --out-prefix hp_sweep/hp_sweep_results_stage3
```
→ `hp_sweep/hp_sweep_results_stage3.csv`, **144 rows**, 25 columns, plus a
`.md` view of 14 of them.

Rows are sorted by `probe_val_r2` for readability and **the top row is not a
winner** — see §2 on why that metric cannot rank this grid. The script picks
and installs nothing; that is steps (c) and (d).

**b. Verify the surrogate array is complete** before trusting any ranking:

```bash
cd stage3_surrogate
for t in $(tail -n +2 configs.tsv | cut -f1); do
  [ -f "$t/interp/median_correlation_by_mic_pcc_threshold.csv" ] || echo "INCOMPLETE $t"
done; cd ..
```
That file is written **last** by stage 4 and is the only safe completion
sentinel — `run_summary.csv` appears part-way through. Expect no output.

**c. Score and rank the grid:**

```bash
python3 stage3_surrogate_report.py                      # -> results.csv (144 rows)
python3 stage3_score_report.py --sort median_ens_gated  # -> score_report.{csv,md}
```

`--sort` sets row order only, and the copy on disk was written with the default
`composite`. Both orderings carry identical values, so a `diff` against the live
file will show every row moved while nothing has actually changed — sort both
before comparing.

`score_report.csv` columns: `val_ev`, `val_mse`, `recon_score` (−log10 MSE),
`n_mic_gt_030_train` / `_surr`, `frac_of_dsae` / `_alive` / `_defined`,
`median_mic_gated`, `median_ens_gated`, per-criterion percentile ranks, and a
`composite`. `--frac-denom {dsae,alive,defined}` changes which fraction feeds
the composite; `dsae` is the default and what we used.

Checkpoints: best `median_ens_gated` = `ex32_l0c8e-03_lr1e-04_bw4_th0.05` at
0.6836 (degenerate, 10 band features); best `frac_of_dsae` =
`ex8_l0c1e-04_lr1e-04_bw1_th0.01` at 0.0474.

**d. Install the winner and run the chain.** The gate job runs
`select_stage3_winner.py --install` itself, so do **not** install by hand first
— that archives twice:

```bash
./submit_post_sweep.sh                                          # let the rule choose
WINNER_TAG=ex8_l0c1e-04_lr1e-04_bw0.5_th0.05 ./submit_post_sweep.sh   # or pin it
```

The unpinned form is what produced the current install. `WINNER_TAG` only
matters if you want a config the rule would not pick.

Submits seven jobs, each `afterok` on the last. `DRY_RUN=1` prints the sbatch
calls without submitting. Watch and verify:

```bash
squeue -u $USER -o '%.12i %.24j %.2t %.11M %.24E'
grep -h "rc=" logs/0*_2*.out          # expect rc=0 from all seven
```

The gate moves the previous stage-2..7 outputs to
`archive_pre_stage3_<timestamp>/` and copies the two ranking CSVs in beside
them. Nothing is deleted.

**e. Build the rankings.** Stage 07 does this for you; run it by hand only if
you changed a stage-5/6 output without rerunning the chain:

```bash
python3 make_potency_rankings.py
```
→ `motif_potency_ranking.csv` — **3,681** rows (1,917 lowers / 1,764 raises),
  **3 columns**: `rank`, `motif`, `sae_potency_effect`
→ `physchem_potency_ranking.csv` — **34** rows (17 / 17), **3 columns**:
  `rank`, `descriptor`, `sae_potency_effect`

**Reading these files.** There is no `direction` column. Rows are written
MIC-lowering half first, then MIC-raising, and `rank` restarts at 1 for each
half — so **two rows share every rank number**, and the sign of
`sae_potency_effect` is what separates them (positive = lowers MIC). To recover
the old label:

```python
direction = np.where(df.sae_potency_effect > 0, "lowers_MIC", "raises_MIC")
```

`k` is not written either: it is `len(motif)` for every row of every input,
verified across all 3,681.

Both files were 10 columns on 2026-08-27 and are 3 now, cut in two passes on
request (§5). No surviving value, rank or row order changed in either pass.

**f. Compare motif chemistry:**

```bash
python3 compare_motif_physchem.py
```
→ `motif_physchem_comparison.csv` — **13 descriptors** over all **3,681**
motifs (1,917 lowers / 1,764 raises), **8 columns**, sorted by \|Cohen's d\|.
Effect size only — no p-values, no significance flag.

It takes the ranking's split from the **sign of `sae_potency_effect`** (it read
a `direction` column until that column was cut), and joins the atlas on `motif`
alone. Byte-identical across the two 2026-08-28 trims; the 2026-08-29
structural trim removed 7 of its 20 rows and changed none of the other 13.

**g. Minimal path — the rankings and Cohen's d only.**

If the SAE is already installed and stages 02–06 have run, the entire analysis
is two scripts reading **three** CSVs. Nothing else in this directory is
required to reproduce the three result files. Run them in this order — the
comparison reads the ranking the first script writes.

```bash
source env.sh regression          # numpy/pandas are NOT on the base python
python3 make_potency_rankings.py --root .
python3 compare_motif_physchem.py --root .
```

Inputs consumed (produced by stages 05 and 06), by reader:

```
make_potency_rankings.py
  motif_biology_outputs/motif_feature_evidence.csv           the per-(motif,feature) votes
  physchem_biology_outputs/feature_descriptor_weights_signed.csv   the per-descriptor votes (3 cols)

compare_motif_physchem.py
  motif_potency_ranking.csv                                  sign of sae_potency_effect
  motif_biology_outputs/motif_biology_atlas.csv              motif, k + 13 descriptors
```

Stages 05 and 06 now produce **exactly these three files and nothing else**
(2026-08-28, §3). The two they used to also write are retired, not deleted:
`motif_biology_outputs/_retired_family/motif_family_membership.csv` and
`physchem_biology_outputs/_retired/descriptor_potency_consensus.csv`. Nothing
regenerates either.

Verify the rebuild rather than trusting it — write to a scratch directory and
compare checksums against what is committed:

```bash
V=$(mktemp -d)
ln -s "$PWD/motif_biology_outputs" "$PWD/physchem_biology_outputs" "$V/"
python3 make_potency_rankings.py --root . --out-dir "$V"
python3 compare_motif_physchem.py --root "$V"
for f in motif_potency_ranking.csv physchem_potency_ranking.csv \
         motif_physchem_comparison.csv; do
    cmp -s "$f" "$V/$f" && echo "$f MATCH" || echo "$f DIFFERS"
done
```

Expect three `MATCH` lines. Last run 2026-08-28 against
`ex8_l0c1e-04_lr1e-04_bw0.5_th0.05`, after the structural trim: all three
bit-for-bit, at 8 columns each and 3,681 / 34 / 13 rows.

If a rebuild differs, check these three before suspecting the data:

- **`source env.sh regression` was skipped.** The base python has no
  numpy/pandas and the scripts die on import, not on a bad number.
- **`--aggregate` was left at `weighted`.** That is a different published
  number, not a rounding difference (§5).
- **`diff` was used instead of `cmp` on a re-ranked archive.** 912 of the 3,681
  motifs sit in exact-tie groups; join on `(motif, k)` and compare values (§5).

---

## 5. Methods

### Potency rankings — unweighted mean

Stages 5 and 6 emit one signed vote per (unit, feature), already the product of
an enrichment term and the feature's correlation to MIC:

- motif: `potency_effect = enrichment_z × direction_r`
  → `motif_biology_outputs/motif_feature_evidence.csv`
- physchem: `mediated_dlog10_mic_per_sd`
  → `physchem_biology_outputs/feature_descriptor_weights_signed.csv`

`make_potency_rankings.py` pools these by **unweighted mean**, splits on the sign
of the result, ranks each half by descending magnitude, and renumbers.

Unweighted by choice: the pipelines' own `evidence_weight` is
`|MIC PCC| × surrogate_fidelity`, but fidelity is already reflected in the
enrichment term, so weighting double-counts it. Measured on the current run
(2026-08-26, `--aggregate unweighted` vs `weighted`): motifs agree at
**r = 0.9992** (Spearman 0.9991) with **34 of 3,681 direction flips (0.9%)**;
descriptors at **r = 0.9986** with **2 of 34 flips**. Concordance against the
measured effect is unchanged either way — **0.8295 unweighted vs 0.8301
weighted** over the 937 motifs that were testable at the time — a comparison
that cannot be rerun since `empirical_association` was removed (§7).

That second number is also why `sae_vs_mic_concordance.json` (a **retired**
stage-05 output, no longer regenerated) read 0.8301 rather
than 0.8295: stage 5 computes it from its own weighted effect (§8), not from the
unweighted ranking. §7 quotes the file, so it quotes the weighted figure.

`--aggregate weighted` reproduces the pipeline behaviour and exists as a
self-check. Run against the 2026-08-17 inputs it returns those files to
floating-point equality — 2,996/2,996 motifs join, max effect difference
1.6e-15, no direction changes — but **`diff` will not be clean**: 322 rows
differ in `rank`, every one of them inside an exact-tie group (566 motifs tie
with at least one other). Those files predate the deterministic tiebreak below,
so their within-tie order is hash order. Verify by joining on `(motif, k)` and
comparing values:

```bash
python3 make_potency_rankings.py --root archive_pre_stage3_20260819T210855 \
        --out-dir /tmp/check --aggregate weighted
```

Sign convention throughout: activity = −log10(MIC), so a **positive potency
effect means the unit LOWERS MIC**. On the physchem side the pooled quantity is
a MIC effect, so `sae_potency_effect` is its negation.

Three single-residue `group_C/G/P_fraction` descriptors are dropped as
duplicates of `aa_C/G/P_fraction` (37 descriptors → 34). This is now read off
the evidence file directly; `descriptor_potency_consensus.csv` is no longer
opened.

Ties are broken deterministically on (|effect|, motif, k). This matters more
than it sounds: **912 of the 3,681 motifs share a bit-identical pooled effect
with at least one other**, in 328 tie groups. Without an explicit secondary key
their order follows hash order and shifts between runs, so two rankings of the
same numbers would not compare equal.

### Motif chemistry comparison

`compare_motif_physchem.py` splits the ranking on the **sign of
`sae_potency_effect`** (positive = lowers MIC), joins it to the per-motif
descriptors in `motif_biology_atlas.csv` on `motif`, and compares the two groups.
It reports **effect size only**, over every motif in the ranking.

- **d** is pooled Cohen's d: `(mean_lowers − mean_raises) / pooled_sd`, pooled
  sd with ddof=1, over every motif in the ranking regardless of k. This is the
  only effect-size column written.
- **The length confound was checked, not corrected for.** The groups are *not*
  balanced on k (lowers `{3:513, 4:663, 5:741}` vs raises `{3:565, 4:607,
  5:592}`) and `net_charge` is a sum rather than a rate, so a pooled d could in
  principle be reporting "lowers_MIC motifs are longer". (`boman_index` and both
  hydrophobicity scales are per-residue means; the run-length columns that also
  grew with k left on 2026-08-29.) A second column, `cohens_d_within_k` — the same statistic
  on descriptors z-scored inside each k stratum — tracked the pooled value
  across all 26 descriptors then compared (net_charge 0.271 vs 0.307;
  eisenberg_hydrophobicity
  −0.248 vs −0.255), showing the imbalance was not moving the number. It was
  dropped on 2026-08-28 as a control that had done its job.
- **That does not mean the effect is constant in k — it is not.** Broken out per
  stratum the leading descriptors climb steeply with motif length
  (`eisenberg_hydrophobicity` −0.053 / −0.248 / −0.417 and `boman_index` 0.041 /
  0.214 / 0.396 at k = 3/4/5). At k = 3 the hydrophobicity contrast is
  essentially null. The pooled d is an average over that range, so it understates
  k = 5 and overstates k = 3.
- **No significance testing.** The Mann-Whitney U test, the Benjamini-Hochberg
  correction and the `--fdr-only` subset were removed on 2026-08-26: with 3,681
  motifs, n alone drives p-values and descriptors with d ≈ 0.02 cleared FDR
  while carrying no practical meaning. Rank descriptors by \|d\| and read
  `n_lowers` / `n_raises` for how much data is behind each.
- `adjusted_fdr` is **gone** from `motif_potency_ranking.csv` as of 2026-08-28,
  along with `n_peptides_with_motif`, `raw_activity_delta` and
  `raw_log10_mic_effect`. Stage 5's `empirical_association` was the only thing
  that produced them and it was removed.

- **The rankings were cut from 10 columns to 3 on 2026-08-28**, on request, in
  two passes. Every surviving value, rank and row order is bit-identical across
  both, and `motif_physchem_comparison.csv` is byte-identical across both.

  1. `direction_agreement`, `mechanistic_class`, `feature_agreement`,
     `sae_dlog10_mic_per_sd_lengthfree` (10 → 8). `pool()` collapsed to a plain
     mean; the `motif_biology_atlas.csv` read left this script.
  2. `supporting_features`, `evidence_weight_total`, `family_id`, `k`,
     `direction` from the motif ranking, and `n_voting_features`,
     `descriptor_label`, `axis`, `sae_dlog10_mic_per_sd`, `direction` from the
     physchem ranking (8 → 3). Both frames now rank on `sae_potency_effect`
     with the same sign convention, so `split_rank`'s `lowers_when_positive`
     parameter went too; the family and consensus reads left the script.

  **`sae_dlog10_mic_per_sd` is not lost information** — `sae_potency_effect` is
  its exact negation, same units (Δlog10 MIC per SD).
  **`supporting_features` is lost from the CSV**, and it was the last support
  signal in it; see §8.

---

## 6. Feature scope — 257 vs 208 vs 207

Three counts appear for "features above the 0.30 MIC gate". They are three
different statistics, not one statistic on three populations:

| count | what it is | where |
|---|---|---|
| **257** | direct Pearson between each feature's activation and MIC, **in-sample on train+val**, over all 7,680 units | `metrics.json` → `mic_features.n_mic_pcc_gt_030`; computed at `archive_superseded_code/sae_train_cached.py:278-289` |
| **208** | **held-out** criterion over all 7,585 alive features | `stage3_surrogate/<tag>/interp/`, the grid run with `SAE_N_FEATURES=alive` |
| **207** | the same held-out criterion over the **top-1000 dump** | `sae_interpretability_outputs/`, the live stage-04 run — **this is what stages 05–07 used** |

The held-out count is not a correlation. It fits activation ~ activity on
train/val, predicts activation on the **test partition**, and correlates
predicted against actual
(`$ESMC_DIR/sae_interpretability_pipeline_cluster_sklearn.py:258-280`).

**257 → 208.** The 49 lost are features whose in-sample MIC correlation does not
generalise. Dropping them is the pipeline working as intended; the biology rests
on the stricter criterion.

**208 → 207: the top-1000 dump costs exactly one feature.** Both runs exist for
this SAE, so this is measured, not argued. Band counts side by side:

| \|MIC r\| band | all 7,585 alive | top-1000 dump |
|---|---|---|
| > 0.20 | 412 | 383 |
| **> 0.30** | **208** | **207** |
| > 0.40 | 144 | 144 |
| > 0.50 | 104 | 104 |
| > 0.60 | 66 | 66 |
| > 0.70 | 1 | 1 |

From 0.40 upward the two agree exactly — MIC-correlated features are among the
most active, so they are already inside the top 1,000. Set
`SAE_N_FEATURES=alive` (§10.9) to recover the last one; it costs a much larger
stage-03/04, and nothing in §7 turns on it.

Both biology stages ran on the same 207: `motif_feature_evidence.csv` and
`feature_descriptor_weights_signed.csv` each carry exactly 207 distinct
`feature_id`s.

---

## 7. Results

All numbers below are the installed `ex8_l0c1e-04_lr1e-04_bw0.5_th0.05`, chain
run 2026-08-25.

**Motifs** — 3,681 ranked (1,917 lowers MIC / 1,764 raises) from 31,050
(motif, feature) evidence rows over 207 features.

**The measured-MIC validation below is historical.** It came from stage 5's
`empirical_association`, removed on 2026-08-28 at the user's request. Of 3,681
motifs, 937 were testable against the measured MIC effect and 512 cleared
`adjusted_fdr < 0.05`; SAE-implied direction vs measured effect was **r = 0.830,
90.5% sign agreement, 84.5% held-out sign replication**. Nothing regenerates
these numbers now, and the ranking no longer carries any measured-MIC column —
it rests entirely on the SAE-implied effect. The last outputs are in
`motif_biology_outputs/_retired_empirical/`.

Motif support is thin in the tail: median 3 supporting features, mean 8.4,
range 1–135. **That count is no longer a column** — `supporting_features` was
cut on 2026-08-28 (§5). The figures here stand as recorded; recompute from
`motif_feature_evidence.csv` if you need them per motif (§8).

**Physicochemistry** — 34 ranked descriptors (17 / 17), reduced from 37
consensus rows. SAE-derived vs direct **multivariate** effects **r = 0.994**
(89.2% sign agreement); vs direct **univariate** r = 0.721 (70.3%); length-free
r = 0.732 (`physchem_biology_outputs/physchem_concordance.json`, likewise a
retired stage-06 output).

**Motif chemistry, lowers vs raises MIC** — Cohen's d over all 3,681 motifs,
positive = higher in MIC-lowering motifs. Pooled across k. Effect size only;
the significance layer was removed on 2026-08-26 and the within-k control on
2026-08-28 (§5). All 13 descriptors, the whole of
`motif_physchem_comparison.csv`:

| descriptor | d |
|---|---|
| net_charge | +0.307 |
| cationic_fraction | +0.299 |
| charge_per_residue | +0.299 |
| eisenberg_hydrophobicity | −0.255 |
| boman_index | +0.220 |
| kyte_doolittle_hydropathy | −0.203 |
| aliphatic_index | −0.141 |
| anionic_fraction | −0.129 |
| aliphatic_fraction | −0.081 |
| has_glycine | −0.042 |
| has_proline | −0.039 |
| has_cysteine | −0.031 |
| aromatic_fraction | −0.008 |

The bottom four sit below \|d\| = 0.05 and are not interpretable at this sample
size.

Thirteen descriptors have been removed from this comparison, in two passes.
**2026-08-28:** `longest_cationic_run` (d = +0.293, then the 4th-largest effect)
and the five positional/helical-face columns from stage 5's `structural_context`
layer — `mean_relative_position`, `n_terminal_fraction`, `c_terminal_fraction`,
`face_cosine`, `on_hydrophobic_face_fraction`. **2026-08-29:** the seven
structural descriptors — `hydrophobic_moment` (+0.243), `amphipathicity_ratio`
(+0.062), `longest_hydrophobic_run` (−0.046), `sheet_propensity` (−0.032),
`turn_propensity` (+0.023), `hydrophobic_periodicity` (−0.023),
`helix_propensity` (+0.011). Surviving d values are unchanged in both passes.

Cationic chemistry lowers MIC; aliphatic/hydrophobic bulk raises it — the
canonical cationic picture, recovered without being built in. Both
hydrophobicity scales oppose potency (Eisenberg −0.255, Kyte-Doolittle −0.203)
and `boman_index`, which rises as a segment prefers water and protein over
membrane, favours it (+0.220): all three are reading the same charge/polarity
axis as `net_charge` from different directions.

**The amphipathicity half of that story is no longer measured here.** Until
2026-08-29 the table also carried `hydrophobic_moment` at +0.243 — 5th of 20,
and the basis for reading this as *facially segregated* hydrophobicity rather
than plain charge. It was dropped with the other structural descriptors on the
grounds that a 3–5mer has no helix to have a face on. It was correlated with
what remains but not redundant with it (r = +0.54 `cationic_fraction`, +0.43
`boman_index`, −0.44 `eisenberg_hydrophobicity` over the 3,681-motif atlas), so
the amphipathicity claim is not recoverable from the 13 columns that stayed. On
the whole-peptide side, where a helical wheel does mean something,
`hydrophobic_moment_helix` is still rank 2 in `physchem_potency_ranking.csv`
(+0.041) and carries that reading instead.

Charge is the leading signal on every measure: the top three descriptors are all
charge terms, and the ordering was unchanged by the within-k control before that
control was retired, so it is not a length artefact. (This read "four" until
2026-08-29 — it was counting `longest_cationic_run`, which left on 2026-08-28.)

An internal consistency check: `net_charge` and `charge_per_residue` give
identical d *within* any fixed k (0.209 / 0.240 / 0.357 at k = 3/4/5), because
within a stratum the two differ by the constant factor k and Cohen's d is
scale-invariant. They diverge only pooled (+0.307 vs +0.299), where the three
scalings mix.

---

## 8. Caveats

- **The MIC band is small, and the ranking no longer shows you how small.**
  207 features carry both the motif and the physchem accounts, and the median
  motif is supported by 3 of them (range 1–135); 1,299 of the 3,681 motifs rest
  on a **single** feature, including the largest effect in the whole ranking
  (`VKVC`, +4.16). Sorting by `sae_potency_effect` puts those singletons at the
  top of both halves.

  As of 2026-08-28 **`motif_potency_ranking.csv` carries no support column at
  all** — `supporting_features` was cut on request (§5), and the
  `n_peptides_with_motif` cross-check went earlier with `empirical_association`.
  The ranking is now effect size and nothing else, so a rank-1 motif backed by
  one feature and a rank-20 motif backed by 115 look the same in the file. Two
  ways back:

  ```bash
  # per-motif support, straight from the stage-5 evidence
  python3 - <<'PY'
  import pandas as pd
  ev = pd.read_csv("motif_biology_outputs/motif_feature_evidence.csv")
  sup = ev.groupby("motif")["feature_id"].nunique().rename("supporting_features")
  r = pd.read_csv("motif_potency_ranking.csv").join(sup, on="motif")
  print(r[r.supporting_features >= 20].head(20))
  PY
  ```

  or re-add the column at `make_potency_rankings.py:66` (`MOTIF_COLS`) and in
  the `rows.append` at `:123`. The value is one `nunique()`; only the output
  column was removed, not the ability to compute it.
- **Aromatic chemistry is unresolved.** `aromatic_fraction` is flat across all
  3,681 motifs (d = −0.008; the retired within-k control gave +0.004 — the two
  disagreed on sign, which is what a null looks like). Aromatics are also where the two
  surrogates agree least by a wide margin:
  `aromatic_fraction` vs `group_FWY_fraction` is 41.1% sign agreement at
  **r = −0.105**, the only negative of the seven paired chemistries in
  `combined_explanation_outputs/convergence_by_property.csv` (the other six run
  0.39 to 0.72). That file is a **retired** stage-07 output: the combined-
  explanation stage was removed on 2026-08-28 and the directory is no longer
  regenerated. The number stands as recorded against
  `ex8_l0c1e-04_lr1e-04_bw0.5_th0.05`; nothing rebuilds it now. Note that one of
  its seven pairs, motif `hydrophobic_moment` vs peptide
  `hydrophobic_moment_helix` (62% agreement, r = +0.394), is no longer
  reproducible even in principle — the motif half of it left on 2026-08-29. The
  frozen report keeps it as a record; do not read it as a live column.
- **There is no significance test on the chemistry comparison** (§5), so the
  cutoff is yours to draw. Four of the 13 descriptors sit below \|d\| = 0.05,
  which at n ≈ 1,800 per group is a difference you can measure but should not
  interpret. The break in the table is clean — charge and hydrophobicity terms
  run \|d\| 0.08–0.31, and the four that are left fall off to ≤ 0.042.
- **Cohen's d assumes a pooled sd that some descriptors do not really have.**
  `has_proline`, `has_glycine` and `has_cysteine` are near-binary. Their d
  values are reported for completeness and are all in the uninterpretable band
  anyway. (The other offender, `amphipathicity_ratio` — a quotient that went
  infinite for uncharged motifs and had to be masked to NaN — left with the
  structural descriptors on 2026-08-29, and the mask went with it.)
- **The physchem ranking is built from stage 6**, i.e. over the 207 MIC-gated
  features — not the raw 1,000-feature surrogate weights in
  `sae_interpretability_outputs/physicochemical_feature_weights.csv`. Those raw
  weights are unsigned with respect to MIC and have no potency direction for the
  793 features outside the gate.
- **Nothing but the evidence files carries a potency effect any more.** The
  stage 5/6 pipelines used to write their own WEIGHTED effect into
  `motif_biology_atlas.csv` and `descriptor_potency_consensus.csv`, which
  disagreed with the unweighted rankings by design and was a standing trap. As
  of 2026-08-28 the consensus file is retired and the atlas carries only
  `motif`, `k` and descriptors, so `make_potency_rankings.py` is the single
  source of the effect (§3).
- **`REPRODUCE_STAGE3.md` §6 is stale on the installed model.** Its third
  paragraph describes an earlier install chosen on the capped top-1000
  shortlist; §2 here is authoritative. Its first two paragraphs (the probe
  cannot rank the grid; the top table row is not a winner) still hold.
- **`KEEP_MANIFEST.md` does not exist.** `select_stage3_winner.py:266` and
  `08_post_sweep.sh:33` both cite it in comments. The archiving they describe
  works regardless — the reference is dead, not the behaviour.

---

## 9. File map

| file | role |
|---|---|
| `env.sh` | paths + conda; sourced by everything |
| `hp_report.py` | grid metrics → `hp_sweep_results_stage3.csv`; selects nothing |
| `make_surrogate_grid.py` | → `stage3_surrogate/configs.tsv` |
| `run_stage3_surrogate.sh` | 144-cell surrogate array |
| `sae_analyse_cached.py` | feature dump against `ACT_CACHE`; used by the array and stage 02 |
| `stage3_surrogate_report.py` | → `stage3_surrogate/results.csv` |
| `stage3_score_report.py` | → `score_report.{csv,md}` — the selection criteria |
| `select_stage3_winner.py` | archive + install winner; `--tag` to pin |
| `02`–`08_*.sh`, `submit_post_sweep.sh` | the chain; `07_rankings.sh` is the final stage |
| `make_potency_rankings.py` | the two potency rankings |
| `compare_motif_physchem.py` | lowers-vs-raises chemistry comparison |
| `REPRODUCE_STAGE3.md` | stages 0–4b: cache, training, surrogate array |
| `archive_superseded_code/` | stage-0/1/2 code; holds the ONLY copy of the SAE training and activation-cache scripts |

Per-script flags and edit points for all of the above: **§10**.

---

## 10. Per-script reference — every flag, and what to edit for anything that isn't one

Everything below runs from `$SAE_DIR` after `source env.sh regression`. Two
kinds of knob are listed for each script:

- **Flags** — exposed on the command line, safe to change per run.
- **Edit points** — values with no flag. The `file:line` is where to change
  them. Line numbers are as of **2026-08-26**; if the file has moved on, grep
  the quoted token rather than trusting the number.

Nothing in this section changes what the pipeline does by default. It is a map
of the surface, so a number in §2 or §7 can be traced to the command that made
it and re-made under different settings.

### 10.1 Output → command

Every artifact in this directory, and the single command that regenerates it.
Run them in this order; each consumes the previous one's output.

| output | command |
|---|---|
| `hp_sweep/hp_sweep_results_stage3.{csv,md}` | `python3 hp_report.py --stages stage3 --out-prefix hp_sweep/hp_sweep_results_stage3` |
| `stage3_surrogate/configs.tsv` | `python3 make_surrogate_grid.py` |
| `stage3_surrogate/<tag>/interp/*.csv` | `sbatch --array=1-104 run_stage3_surrogate.sh` (+ `105-144 --mem=340000`) |
| `stage3_surrogate/results.{csv,md}` | `python3 stage3_surrogate_report.py --out stage3_surrogate/results` |
| `stage3_surrogate/score_report.{csv,md}` | `python3 stage3_score_report.py --sort median_ens_gated` |
| `sae_output/.../selected_from.json` + installed weights | `python3 select_stage3_winner.py --install` |
| `most_frequently_active_feature_sequences/` | stage 02 (`02_analyse_sae.sh`) |
| `outputs/` feature activation CSVs | stage 03 |
| `sae_interpretability_outputs/` | stage 04 |
| `motif_biology_outputs/` (3 CSVs) | stage 05 |
| `physchem_biology_outputs/` (2 CSVs) | stage 06 |
| `motif_potency_ranking.csv`, `physchem_potency_ranking.csv` | stage 07 — `python3 make_potency_rankings.py` |
| `motif_physchem_comparison.csv` | stage 07 — `python3 compare_motif_physchem.py` |

Stages 02–07 are not run individually in practice — `./submit_post_sweep.sh`
submits all of them plus the gate with dependencies (§10.8).

### 10.2 `hp_report.py` — collate the grid

Reads `hp_sweep/<stage>/*/metrics.json`. Writes `<prefix>.csv` (25 cols),
`<prefix>.md` (14 cols), `<prefix>_excel.csv`. **Selects nothing.**

| flag | default | effect |
|---|---|---|
| `--hp-dir` | `$HP_DIR` → `hp_sweep` | where `stage3/<tag>/` lives |
| `--stages` | `stage1 stage2` | **must pass `stage3`** for this grid |
| `--out-prefix` | `""` (stdout only) | omit it and nothing is written to disk |

Rows sort by descending `probe_val_r2`, which is presentation only — §6 and
`REPRODUCE_STAGE3.md` §6 explain why that metric cannot rank this grid.

### 10.3 `make_surrogate_grid.py` — the stage-4 work list

Reads the collated grid CSV, sorts configs by alive-feature count ascending,
writes the TSV the array indexes into. Prints the two array ranges on stdout.

| flag | default | effect |
|---|---|---|
| `--sweep` | `hp_sweep/hp_sweep_results_stage3.csv` | input grid |
| `--out` | `stage3_surrogate/configs.tsv` | work list |
| `--split` | `10000` | alive-count boundary between the small and large arrays |

`--split` is the only real decision here: cells above it need `--mem=340000`
(`REPRODUCE_STAGE3.md` §5). Raise it and large cells land in the small array and
OOM; lower it and you buy 340 GB reservations you do not need. Re-run the script
after changing it — **the printed ranges change**, and the `sbatch --array=`
bounds must be retyped to match.

### 10.4 `run_stage3_surrogate.sh` — the 144-cell array

One array task = one config, running analyse → prepare → surrogates over every
alive feature. Full operational detail in `REPRODUCE_STAGE3.md` §3 and §9.

| env knob | default | effect |
|---|---|---|
| `GRID` | `stage3_surrogate/configs.tsv` | work list to index into |
| `MIN_FREE_GIB` | `250` | free-space floor; the cell aborts below it rather than half-writing |

| edit point | where | note |
|---|---|---|
| features fitted per cell | `run_stage3_surrogate.sh:97` (`SAE_N_FEATURES=alive`) | `alive` is the whole point of the grid run; an integer here caps the dump instead (§6) |
| walltime / memory | `run_stage3_surrogate.sh:4`, `:7` | or override per submission with `-t` / `--mem` |
| keep intermediates | `run_stage3_surrogate.sh:194` (`rm -rf`) | delete this line to keep `featseq/` + `outputs/`; costs **~1 TB** across the grid |

### 10.5 `stage3_surrogate_report.py` — collate the four fidelity metrics

Reads `stage3_surrogate/<tag>/interp/`. Configs without the completion sentinel
are **excluded**, not partially counted, so this is safe to run mid-array.

| flag | default | effect |
|---|---|---|
| `--root` | `stage3_surrogate` | where the per-config `interp/` dirs live |
| `--sweep` | the stage-3 grid CSV | joins in `d_sae`, L0, dead % |
| `--out` | `stage3_surrogate/results` | writes `.csv` and `.md` |
| `--sort` | `median_ens_active` | display order only — **not** a selection |

Column meanings are tabulated in `REPRODUCE_STAGE3.md` §3 (Stage 4b).

### 10.6 `stage3_score_report.py` — the selection criteria

Turns `results.csv` into the four criteria of §2 plus per-criterion percentile
ranks and a `composite`.

| flag | default | effect |
|---|---|---|
| `--root` | `stage3_surrogate` | per-config `interp/` dirs |
| `--sweep` | the stage-3 grid CSV | source of `d_sae` |
| `--out` | `stage3_surrogate/score_report` | writes `.csv` and `.md` |
| `--frac-denom` | `dsae` | denominator of the band fraction: `dsae` \| `alive` \| `defined`. **`dsae` is what §2 used** |
| `--sort` | `composite` | we quote the table sorted `median_ens_gated` |
| `--top` | `0` (all) | truncate the markdown table only; the CSV keeps all 144 |

| edit point | where | note |
|---|---|---|
| the 0.30 MIC gate | `stage3_score_report.py:121` (`bands.get(">0.30")`) | must match a threshold stage 4 actually emitted — see §10.9 |
| composite weighting | `stage3_score_report.py:165` | plain mean of the four percentile ranks; there are no weights to tune, by design (§2) |

**The composite is not the selection rule.** `select_stage3_winner.py` ignores
it entirely and re-derives the Pareto frontier from `frac_of_dsae` and
`median_ens_gated`. The composite exists to make the table readable.

### 10.7 `select_stage3_winner.py` — pick and install

Reads `results.csv` (always) and `score_report.csv` (for `--rule pareto`).
Archives whatever is installed, copies the winner into `$SAE_OUTPUT_PATH`, and
writes `selected_from.json` beside the weights.

```bash
source ./env.sh                                   # sets SAE_OUTPUT_PATH -> --target
python3 select_stage3_winner.py --dry-run         # decide, write nothing
python3 select_stage3_winner.py --install         # archive + install + provenance
python3 select_stage3_winner.py --install --tag ex8_l0c1e-04_lr1e-04_bw1_th0.05
```

| flag | default | effect |
|---|---|---|
| `--results` | `stage3_surrogate/results.csv` | required input; the script exits if absent |
| `--score-report` | `stage3_surrogate/score_report.csv` | required by `--rule pareto` |
| `--hp-dir` | `$HP_DIR` → `hp_sweep` | source of the winner's weights, at `stage3/<tag>/` |
| `--target` | `$SAE_OUTPUT_PATH` | install destination. **Empty without `source env.sh` → the script exits** |
| `--rule` | `pareto` | `pareto` = §2 (frontier + band-quality floor); `gates` = the superseded floors rule, kept for provenance |
| `--min-mic-gated` | `0.50` | `pareto` step 2: floor on median \|MIC r\| inside the >0.30 band |
| `--rank-by` | `median_ens_active` | `gates` only; one of the five columns in `RANKABLE` |
| `--min-defined-frac` | `0.50` | `gates` only: `defined/n_alive` floor |
| `--min-mic-features` | `100` | `gates` only: band-size floor — the incoherent one (§2, docstring) |
| `--tag` | `""` | pin a config outright, skipping **both** rules and every gate |
| `--install` | off | **required to write anything.** Without it the script prints the decision and stops |
| `--dry-run` | off | same as omitting `--install`, stated explicitly |

Three behaviours worth knowing before running it:

1. **`selected_from.json` is written only on `--install`.** The early return is
   `select_stage3_winner.py:256`; the write is `:282`. A bare run prints
   `dry run -- would install ...` and the tag, and touches nothing.
2. **Installing archives, never overwrites** (`:268-278`). The current occupant
   moves to `<target>__archived_<its-tag>_<timestamp>/`, carrying its own
   `selected_from.json`. That is why several `..._selected__archived_*`
   directories exist — they are prior winners, not duplicates. Re-running
   `--install` with no change still archives, so it is not idempotent.
3. **Do not install by hand before `./submit_post_sweep.sh`** — the gate calls
   the selector itself (`08_post_sweep.sh:76`) and you would archive twice.

To change the rule itself rather than its thresholds, the three Pareto steps are
implemented under `--rule pareto` and described line by line in the module
docstring (`select_stage3_winner.py:8-41`) — including why a knee-point rule was
rejected. Change the docstring with the code; §2 quotes it.

### 10.8 The chain — `submit_post_sweep.sh` and `08_post_sweep.sh`

```bash
./submit_post_sweep.sh                        # auto-detect the array to wait on
./submit_post_sweep.sh 21096657 21096699      # or name the array job ids
WINNER_TAG=ex8_... ./submit_post_sweep.sh     # pin the config
DRY_RUN=1 ./submit_post_sweep.sh              # print the sbatch calls only
```

| env knob | effect |
|---|---|
| `WINNER_TAG` | passed through as `--tag` to the selector (`08_post_sweep.sh:75-76`); skips the rule and the gates |
| `DRY_RUN` | print seven `sbatch` lines, submit nothing |
| positional args | array job ids to depend on; default is `squeue -n bh300-s3surr` |

The gate is `afterany` on the array (it is *expected* to lose cells) and
`afterok` on everything downstream. What it does, in order: verify sentinels →
`stage3_surrogate_report.py` → `select_stage3_winner.py --install` → archive the
previous stage 02–07 outputs to `archive_pre_stage3_<timestamp>/`. Nothing is
deleted.

Watch and verify:

```bash
squeue -u $USER -o '%.12i %.24j %.2t %.11M %.24E'
grep -h "rc=" logs/0*_2*.out          # expect rc=0 from all seven
scancel --name=bh300-post-sweep,bh300-sae-analyse,bh300-sae-prep,bh300-sae-surrogate,bh300-sae-motif-bio,bh300-sae-physchem-bio,bh300-sae-combined
```

That `scancel` kills the chain without touching the surrogate array.

### 10.9 Stages 02–07 — path-driven, few flags

Stages 05 and 06 were trimmed on 2026-08-28, in two passes, to the **three**
CSVs the rankings consume — evidence, atlas, signed weights (§3); stage 07 is
now `07_rankings.sh`. The second pass also removed stage 06's
`--min-phys-fidelity`, so that flag now fails like the ones below. Flags removed from stage 06
on that date: `--n-archetypes`, `--n-deciles`, `--motif-evidence-file`,
`--motif-atlas-file` — passing any of them now fails with *unrecognized
argument*. Stage 05 lost `--scaler-file` and `--min-motif-sequences` the same
way.

These take no arguments. They source `env.sh` themselves and read every path
from it, so **changing where they read and write means editing `env.sh`**, not
the stage scripts. `02_analyse_sae.sh` sources `regression`, not `biohub` — it
only runs SAE encodes against `$ACT_CACHE` and never loads the encoder.

| edit point | where | note |
|---|---|---|
| all input/output dirs | `env.sh:41-46` (`FEATSEQ_DIR` … `COMBINED_DIR`) | the stages have no path flags at all; `COMBINED_DIR` is now used only by stage 08's archive loop |
| installed SAE read by 02 | `env.sh:38` (`SAE_OUTPUT_PATH`) | also the selector's `--target` |
| features dumped by 02 | `SAE_N_FEATURES` env, read at `sae_analyse_cached.py:145` | default `1000`; `alive` dumps every feature that fires. §6 shows top-1000 loses no MIC-correlated feature |
| MIC thresholds in stage 04 | `04_surrogate.sh:40` | `0.0 0.10 … 0.70`. `stage3_score_report.py` reads the `>0.00` and `>0.30` rows — **drop either and the score report goes blank** |
| stage-04 surrogate hyperparameters | `04_surrogate.sh:33-41` | min-count 5, ridge-alpha 10.0 etc. are left at the upstream defaults and not exposed; add flags to the `python3` call to change them |
| walltime / memory / partition | `#SBATCH` block at the top of each `0N_*.sh` | 02 is the only GPU stage |

The pipeline scripts themselves live in `$ESMC_DIR`, outside this directory —
`03` calls `prepare_feature_evaluation.py`, `04` calls
`sae_interpretability_pipeline_cluster_sklearn.py`. Editing those changes every
project that uses them, not just this one.

### 10.10 `make_potency_rankings.py` — the two rankings

Reads exactly two files: `motif_biology_outputs/motif_feature_evidence.csv`
and `physchem_biology_outputs/feature_descriptor_weights_signed.csv`. Writes
both ranking CSVs, three columns each (`rank`, name, `sae_potency_effect`).
Stage 07 runs it; nothing else builds these files.

| flag | default | effect |
|---|---|---|
| `--root` | `.` | directory holding `motif_biology_outputs/` and `physchem_biology_outputs/`; point it at an `archive_pre_stage3_*` to re-rank an old run |
| `--out-dir` | `--root` | where the two CSVs land; set it when re-ranking an archive so you do not overwrite the live files |
| `--aggregate` | `unweighted` | `weighted` reproduces the old pipeline behaviour; kept as a self-check, not for use (§5) |

| edit point | where | note |
|---|---|---|
| tie-break key | `make_potency_rankings.py:101-102` | `(|effect|, name)`. **912 of 3,681 motifs are exact ties** — remove this and rankings stop comparing equal between runs (§5) |
| duplicate-descriptor drop | `:137-140` | drops `group_X_fraction` where `aa_X_fraction` exists (37 → 34) |
| output columns | `:66` (`MOTIF_COLS`), `:67` (`PHYS_COLS`) | the three written columns; add a name back here **and** to the matching `rows.append` to restore it |
| the lowers/raises split | `:93-95` (`split_rank`) | on the sign of `sae_potency_effect`; both rankings share the convention, so there is no per-caller flag |

The pooling rule is unweighted mean by choice, argued in §5. Changing
`--aggregate` changes the published numbers; changing the tie-break changes only
the order inside exact ties, which is still enough to break a `diff`.

### 10.11 `compare_motif_physchem.py` — lowers vs raises chemistry

Reads `motif_potency_ranking.csv` + `motif_biology_outputs/motif_biology_atlas.csv`.
Writes one comparison CSV. **Effect size only** — no p-values, no FDR, no
significance flag; the whole significance layer was removed on 2026-08-26 (§5).
Runs over every motif in the ranking, so there is one run and one output.

| flag | default | effect |
|---|---|---|
| `--root` | `.` | where the ranking and the atlas live |
| `--out` | `motif_physchem_comparison.csv` | resolved **relative to `--root`** |

Output columns: `descriptor`, `mean_lowers_MIC`, `mean_raises_MIC`,
`raw_difference`, `cohens_d`, `n_lowers`, `n_raises`,
`favours`. Rows sort by descending \|`cohens_d`\|.

| edit point | where | note |
|---|---|---|
| descriptor list | `compare_motif_physchem.py:69` (`DESCRIPTORS`) | the 13 compared; absent columns are skipped silently |
| pooled-sd convention | `:102-107` (`cohens_d`) | Cohen's d, ddof=1; returns NaN below 3 per group |
| the group split | `:97` | `sae_potency_effect > 0`; read a `direction` column until that column was cut (§5) |

`favours` is derived from the sign of `cohens_d` alone and carries no
confidence claim — a descriptor at d = 0.01 still gets a label. Rank by
\|d\| and ignore the tail (§8).
