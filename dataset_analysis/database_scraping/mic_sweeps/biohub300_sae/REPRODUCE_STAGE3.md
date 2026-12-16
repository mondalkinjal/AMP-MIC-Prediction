# Reproducing the stage-3 SAE sweep and its surrogate scoring

End-to-end instructions for the stage-3 hyperparameter sweep (144 SAEs) and the
stage-4 surrogate scoring built on top of it. `README.md` explains *why* the
chain is shaped the way it is; this file is the operational counterpart — what
to run, in what order, what it costs, and what breaks.

Everything below is on `zaratan.umd.edu`, under

```
/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/biohub300_sae
```

referred to as `$SAE_DIR` throughout.

---

## 1. Provenance — what actually ran, and when

Stated plainly so results are not over-credited to a single clean run.

| Step | Job ID(s) | When | Status |
|---|---|---|---|
| Stage 0 — activation cache | — | 15 Aug, 09:11 | complete, reused throughout |
| Stage 1 / 2 training (36 + 11 cells) | — | 15 Aug, morning | complete |
| Capped shortlist, 10 configs | 21073298, 21073318-9 | 15 Aug, ~10:00 | complete |
| Full-population shortlist, 10 configs | 21073369 | 15 Aug, 11:09–15:28 | complete |
| **Stage 3 training, 144 cells** | 21073873 | 15 Aug 13:32 – 16 Aug 00:17 | 133/144, 11 lost to filesystem faults |
| Stage 3 recovery, 11 cells | 21075591 | 16 Aug, 00:53–01:32 | 10/11 recovered |
| Stage 3 recovery, last cell | 21075863 | 16 Aug, ~02:00 | **144/144 complete** |
| Stage 4 validation, 1 cell | 21076262 | 16 Aug, 03:14 | complete |
| **Stage 4 surrogates, 144 cells** | 21076277, 21076278 | 16 Aug, 03:21 → | 124/144, 20 lost to filesystem faults |
| Stage 4 recovery, 20 cells | 21076436, 21076437 | 16 Aug, ~03:40 | **144/144 complete** |
| Selection + biology chain re-run | — | 25 Aug, 13:40–14:43 | complete — installed `ex8_l0c1e-04_lr1e-04_bw0.5_th0.05` |

Two honesty notes:

- **The `lr` and step-count decision is not scripted.** Stage 3 fixes `lr=1e-4`
  and `steps=300000` on the strength of the `hp_sweep/lrtest/` ladder
  (L0 1319 → 442 → 151 at 30k / 90k / 300k). Those two runs exist on disk but no
  script in this directory generates them — they were run ad hoc. Reproducing
  that specific decision means re-running them by hand with
  `sae_train_cached.py --total-training-steps`.
- **Stage 4 over the full grid is complete** as of 2026-08-25: both sentinel
  counts are 144/144 and `stage3_surrogate/results.csv` has 144 rows. Any
  number quoted from a partial `results.md` before that date was a
  cheapest-first prefix of the grid, biased toward small dictionaries — re-check
  anything carried over from those drafts.

---

## 2. Prerequisites

### Two conda environments, and why

This is the single most important structural fact about the chain.

| Env | Holds | Used by |
|---|---|---|
| `ESMC_BioHub` | transformers ≥4.57 (`model_type=esmc`) | stage 0 only |
| `regression_updated` | `sae_lens` 6.39.0, transformers 5.3 | every other stage |

The biohub ESM-C encoder only loads under `ESMC_BioHub`; `sae_lens` is only
installed in `regression_updated`. **No single environment can both run the
encoder and train an SAE.** That is why stage 0 exists: it dumps CLS
activations once under `ESMC_BioHub`, and every later stage reads that cache
under `regression_updated` and never touches the encoder again. The encoder is
frozen and in `eval()` throughout, so the cache is exact, not an approximation
— `archive_superseded_code/cache_activations.py --verify-invariance` checks this.

`env.sh` selects the env by argument:

```bash
source env.sh biohub       # stage 0
source env.sh regression   # everything else (also the default)
```

### Inputs

| What | Path |
|---|---|
| Encoder checkpoint | `rnc_multi/runs/esmc_biohub_300m/mlm0.1_t1.0_lr0.0001/best_checkpoint` |
| MIC dataset (10,415 peptides) | `mic_pipeline/out/Ecoli_MIC_censored.csv` |
| MIC scaler | `mic_pipeline/out/scaler_Ecoli_MIC_censored.pkl` |

The encoder is Campaign B's RnC grid winner (`mlm_weight 0.1 / rnc_temperature
1.0 / lr 1e-4`, test R² 0.6318). It supersedes `censored_sae`'s ESM++ 600M
source, which is why the two are not directly comparable — different `d_model`
(960 vs 1152) and different `d_sae`.

### Hardware

- Stage 0 and all SAE training: **one H100** (`--partition=gpu`, `--gpus=h100:1`).
- Stage 4 surrogates: CPU only (`--partition=standard`, 8 cores).

**Pin the GPU generation.** `encoder_baselines/README.md` measured a ~0.031
test-R² swing from device alone at fixed seed — larger than most differences
this grid resolves. Every cell must run on the same silicon or the comparison
is between GPUs, not configs.

---

## 3. The pipeline

### Stage 0 — cache activations (once, ~5 min)

```bash
cd $SAE_DIR
sbatch archive_superseded_code/00_cache_activations.sh
```

Writes `activations/cls_activations_biohub300.npz` — CLS activations for all
10,415 sequences in CSV row order, `d_in=960`. Every later stage reads this and
nothing else from the encoder. Set `CACHE_OVERWRITE=1` to force a rebuild.

### Stage 1a — the sweep grids

Three grids, each written by the same generator, which prints the cell count on
stdout so the array size is never hand-typed. The generator and the training
array driver are stage-0/1/2 code and now live under
`archive_superseded_code/` — the ONLY copies. Call them by that path but stay
in `$SAE_DIR`: both write their outputs relative to the working directory, so
`cd`-ing into the archive would put `configs_stage*.tsv` in the wrong
`hp_sweep/`. (`make_hp_grid.py` imports `sae_selection`, which resolves without
help — Python puts a script's own directory on `sys.path`.)

```bash
cd $SAE_DIR
A=archive_superseded_code

# stage 1 (36 cells): expansion x l0_coefficient x lr
n=$(python3 $A/make_hp_grid.py --stage 1)
sbatch --array=1-${n}%6 \
  --export=ALL,GRID=hp_sweep/configs_stage1.tsv,STAGE=stage1 $A/run_hp_sweep.sh

# stage 2 (11 cells): JumpReLU shape knobs, anchored on the stage-1 winner
n=$(python3 $A/make_hp_grid.py --stage 2 --from-results hp_sweep/stage1)
sbatch --array=1-${n}%6 \
  --export=ALL,GRID=hp_sweep/configs_stage2.tsv,STAGE=stage2 $A/run_hp_sweep.sh

# stage 3 (144 cells): full factorial, lr fixed, long training
n=$(python3 $A/make_hp_grid.py --stage 3)
sbatch --array=1-${n}%6 \
  --export=ALL,GRID=hp_sweep/configs_stage3.tsv,STAGE=stage3,STEPS=300000 $A/run_hp_sweep.sh
```

Stage 3 is the one this document is about: a complete **3 × 4 × 4 × 3**
factorial with `lr` held at 1e-4 and 300,000 steps.

| Axis | Values |
|---|---|
| `expansion_factor` | 8, 16, 32 → `d_sae` 7680 / 15360 / 30720 |
| `l0_coefficient` | 1e-4, 5e-4, 2e-3, 8e-3 |
| `jumprelu_bandwidth` | 0.5, 1.0, 2.0, 4.0 |
| `jumprelu_init_threshold` | 0.01, 0.05, 0.2 |
| `lr` | **fixed** 1e-4 |
| steps | **fixed** 300,000 |

`STEPS=300000` is required and easy to forget — `run_hp_sweep.sh` defaults to
30,000, and a stage-3 cell trained for 30k is not comparable to the rest of the
grid. Verify after the fact with:

```bash
python3 -c "import json;print(json.load(open('hp_sweep/stage3/ex8_l0c1e-04_lr1e-04_bw2_th0.2/metrics.json'))['config']['total_training_steps'])"
# 300000
```

Each cell trains one SAE on the cached activations — no encoder, no tokenizer,
no forward passes — and writes `metrics.json` beside the weights. Cost is
~16–23 min per cell on an H100.

Cells are skipped if `metrics.json` already exists, **before** Python starts, so
a partially completed array can be resubmitted verbatim. That check is deliberate:
importing torch/transformers/sae_lens off this filesystem costs 2–5 minutes cold,
and on a resubmission almost every cell is already done.

### Stage 1b — collate and select

```bash
python3 hp_report.py --stages stage3 --out-prefix hp_sweep/hp_sweep_results_stage3
```

Writes `.csv` (25 columns) and `.md` (14 columns) sorted by descending
`probe_val_r2`, and marks the (L0, val EV) Pareto front.

**It selects nothing and installs nothing.** The row order is presentation
only — §6 explains why `probe_val_r2` cannot rank these configs. Selection
happens after stage 4, on surrogate fidelity: `stage3_score_report.py` ranks
the grid and `select_stage3_winner.py --install` installs, archiving the
outgoing SAE as it goes. See `README.md` §2 and §4.

`hp_report.py` used to carry the stage-1/2 rule and an `--install-winner`
flag; both were removed on 2026-08-20 together with its `sae_selection`
import, which pointed at a file that had already moved into
`archive_superseded_code/` and left the script unrunnable.

### Stage 4 — surrogate scoring over the whole grid

```bash
python3 make_surrogate_grid.py          # writes stage3_surrogate/configs.tsv
# prints:  small  1-104  104
#          large  105-144  40

sbatch --array=1-104                          run_stage3_surrogate.sh
sbatch --array=105-144 --mem=340000 -t 24:00:00 run_stage3_surrogate.sh
```

Each cell runs analyse → prepare → surrogates on **every alive feature** of one
config (`SAE_N_FEATURES=alive`), producing per-feature motif (k=3,4,5) and
physicochemical surrogates plus their ensemble, scored against a held-out test
split the surrogates never saw.

The array is ordered by alive count ascending, which makes the memory split a
contiguous range and surfaces systematic breakage in minutes rather than after
an eight-hour fit. Run one cell first — `--array=1` takes ~3 min — before
committing the grid.

### Stage 4b — collate

```bash
python3 stage3_surrogate_report.py --out stage3_surrogate/results
```

Safe to run at any time; configs without the completion sentinel are excluded
rather than contributing partial numbers. Columns:

| Column | Source | Meaning |
|---|---|---|
| `median_ens_active` | `model_correlation_summary.csv`, ensemble | median surrogate r over every feature that got a surrogate |
| `defined` | same | how many features that median covers |
| `median_mic_all` | `>0.00` band | typical feature's correlation to MIC |
| `n_mic_gt_030` | `>0.30` band | features clearing the MIC gate |
| `median_ens_gated` | `>0.30` band | how explainable the gated features are |
| `median_mic_gated` | `>0.30` band | how strongly the gated features track MIC |

---

## 4. Cost

| Stage | Work | Cost |
|---|---|---|
| 0 | 10,415 forward passes | ~5 min, 1×H100 |
| 1a stage 3 | 144 SAE trainings | ~16–23 min each; ~45 GPU-h total |
| 4 | 1,121,122 features fitted | ~17 min per 1000 → **~318 CPU-h** |

Stage 4 wall-clock depends entirely on concurrency: ~42 h throttled to 8/6
concurrent, ~9 h unthrottled. The tail is set by one cell —
`ex32_l0c1e-04_bw1_th0.2`, 29,835 alive features, ~8.5 h — so no amount of
extra parallelism beats that.

**Disk.** `run_stage3_surrogate.sh` deletes `featseq/` and `outputs/` after the
completion sentinel lands, keeping only `interp/`. Without that the grid leaves
**~1 TB** on shared scratch to preserve ~230 MB of numbers: `interp/` is 1.6 MB
per config while the intermediates are several GB. The delete is gated on the
sentinel, so a cell that dies mid-run keeps its intermediates for inspection.
To keep everything, delete the `rm -rf` block.

---

## 5. Failure modes

### Transient filesystem faults (the big one)

Both arrays hit this repeatedly. Symptoms differ but the cause is one thing —
BeeGFS returning `ENOENT` for files that exist, under load:

```
FileNotFoundError: .../numpy/_core/arrayprint.py          # training array
ModuleNotFoundError: No module named 'pandas'             # surrogate array
env.sh: line 50: .../conda.sh: No such file or directory
```

The second form is the nastier one: `conda.sh` fails to source, `conda
activate` never runs, and the cell falls through to the system Python 3.6 —
dying in seconds with a misleading `ModuleNotFoundError` rather than an
environment error.

**Slurm reports these cells `COMPLETED`.** The traceback happens inside Python
and the exit code is masked by the wrapper, so array accounting is not a
reliable progress signal. Count sentinels instead:

```bash
ls hp_sweep/stage3/*/metrics.json | wc -l                                   # training
ls stage3_surrogate/*/interp/median_correlation_by_mic_pcc_threshold.csv | wc -l   # surrogates
```

`run_stage3_surrogate.sh` mitigates it two ways: starts are staggered over
2 minutes keyed to task id (not `$RANDOM`, so a resubmitted cell lands in the
same slot and two arrays cannot resonate), and the env is re-sourced and
re-verified up to 6 times with backoff before the cell gives up with exit 9.
`run_hp_sweep.sh` has **no** such guard — it is worth adding.

Recovery is always the same: find the holes, resubmit those indices. Both
drivers skip completed cells, so this is safe to repeat.

```bash
# training: which grid rows have no metrics.json
for i in $(seq 1 144); do
  t=$(sed -n "$((i+1))p" hp_sweep/configs_stage3.tsv | cut -f1)
  [ -f "hp_sweep/stage3/$t/metrics.json" ] || echo -n "$i,"
done
```

Note the off-by-one: array task *i* reads TSV line *i+1*, so **array index =
row number − 1**. Getting this wrong resubmits already-complete cells, which
then skip and exit 0, leaving the holes exactly where they were.

### Memory

Stage 4 memory scales with alive-feature count (the activation CSV is ~356 MB
per 1000 features and is held in pandas). 120 GB suffices below 10k alive;
above that use `--mem=340000`. Submitting a large cell at the small array's
memory is the easiest mistake to make when resubmitting failures by index.

---

## 6. Interpreting the result — three caveats

**The intrinsic probe cannot rank these configs.** Across all 144, probe val R²
spans 0.5944–0.6241 and test R² 0.6150–0.6454 — 0.03 across a grid that moves
sparsity 152×, dead fraction 0.3%→99.8%, and `d_sae` 4×. Val EV is ≥0.9928
everywhere, so the EV ≥ 0.99 constraint in the selection rule excludes nothing.
This is exactly why stage 4 exists.

**The top row of the table is not a winner.** `hp_report.py` sorts rows by raw
`probe_val_r2` for readability and nothing else. The retired stage-1/2 rule
(`archive_superseded_code/sae_selection.py`) returned
`(val_EV ≥ 0.99, round(val_r2 / 0.005), −dead_frac)`, and 90 of 144 configs
moved ≥8 places between the two orderings — its R² term was a **fixed 0.005
grid, not a window around the leader**, so 2,783 config pairs closer than
0.005 R² landed in different buckets (some 0.0002 apart) and whether two
near-identical configs counted as tied depended on where they fell relative to
grid lines. That rule no longer runs anywhere; it is recorded here because the
`.md` header used to quote it as "ties inside 0.005", which was looser than
what the code did.

**This caveat is resolved — it described an install that is no longer there.**
It used to record that `sae_output/` held `ex8_l0c1e-04_lr1e-04_bw2_th0.05`,
chosen on the *capped* top-1000 shortlist, on a metric the full-population rerun
contradicted. That SAE was archived on 2026-08-19 and now sits at
`sae_output/..._selected__archived_ex8_l0c1e-04_lr1e-04_bw2_th0.05_20260819T210922/`.
Two more installs came and went after it — `ex16_l0c1e-04_lr1e-04_bw2_th0.01`
(archived 08-20) and `ex8_l0c5e-04_lr1e-04_bw0.5_th0.05` (archived 08-25) — each
kept under its own `__archived_` directory with its `selected_from.json`.

The current install is `ex8_l0c1e-04_lr1e-04_bw0.5_th0.05`, chosen by
`select_stage3_winner.py --rule pareto` over the **complete** 144-cell surrogate
grid, and stages 05–07 were re-run against it. `README.md` §2 is authoritative
for what is installed and why; §7 there is the biology that came out of it.

The two paragraphs above this one still hold — they are about the grid, not the
winner.

Related: participation ratio among gated features is 2.6–11.9 across every
config, against gated counts of 22–4,827. Even 4,827 MIC-correlated features
span ~4.4 effective directions, so feature *counts* measure how finely a config
shreds a handful of directions at least as much as they measure substance.

---

## 7. File map

| File | Role | Added |
|---|---|---|
| `env.sh` | shared paths, env selection | pre-existing |
| `archive_superseded_code/cache_activations.py`, `.../00_cache_activations.sh` | stage 0 | pre-existing |
| `archive_superseded_code/make_hp_grid.py` | grids for stages 1/2/3 | pre-existing |
| `archive_superseded_code/run_hp_sweep.sh` | training array driver | pre-existing |
| `archive_superseded_code/sae_train_cached.py` | trains one SAE, writes `metrics.json` | pre-existing |
| `archive_superseded_code/sae_selection.py` | the RETIRED stage-1/2 selection rule | pre-existing |
| `hp_report.py` | collate `metrics.json` → the grid table (no selection) | pre-existing |
| `sae_analyse_cached.py` | dumps feature-activating sequences | pre-existing |
| `archive_superseded_code/run_shortlist_full.sh` | stage 4 over the 10-config shortlist | pre-existing |
| `archive_superseded_code/shortlist_report.py`, `.../redundancy.py` | shortlist scoring | pre-existing |
| `stage3_score_report.py`, `select_stage3_winner.py` | rank the grid and install a winner — see `README.md` | later session |
| **`make_surrogate_grid.py`** | stage-4 work list over all 144 | **this session** |
| **`run_stage3_surrogate.sh`** | stage-4 driver for the stage-3 grid | **this session** |
| **`stage3_surrogate_report.py`** | collates the four fidelity metrics | **this session** |
| **`REPRODUCE_STAGE3.md`** | this file | **this session** |

Outputs:

```
hp_sweep/stage3/<tag>/{cfg.json,metrics.json,sae_weights.safetensors}
hp_sweep/hp_sweep_results_stage3.{csv,md}          # 144 rows, 25 columns
hp_sweep/hp_sweep_results_stage3_excel.csv         # Excel-ready variant
stage3_surrogate/<tag>/interp/*.csv                # per-config surrogate tables
stage3_surrogate/results.{csv,md}                  # the four requested metrics
```

---

## 8. Cold-start reproduction

From nothing, assuming both conda envs and the three input files exist:

```bash
cd $SAE_DIR

# stage 0 — activation cache (~5 min, H100)
sbatch --wait archive_superseded_code/00_cache_activations.sh

# stage 3 — 144 SAEs (~45 GPU-h; raise %6 if the queue allows)
# call the archived driver by path, but stay in $SAE_DIR -- it writes relative
# to the working directory
n=$(python3 archive_superseded_code/make_hp_grid.py --stage 3)
sbatch --wait --array=1-${n}%6 \
  --export=ALL,GRID=hp_sweep/configs_stage3.tsv,STAGE=stage3,STEPS=300000 \
  archive_superseded_code/run_hp_sweep.sh

# verify before trusting the array's exit status
ls hp_sweep/stage3/*/metrics.json | wc -l     # must be 144

python3 hp_report.py --stages stage3 --out-prefix hp_sweep/hp_sweep_results_stage3

# stage 4 — surrogates over all 144 (~318 CPU-h)
python3 make_surrogate_grid.py
sbatch --array=1                              run_stage3_surrogate.sh   # validate first
sbatch --array=2-104                          run_stage3_surrogate.sh
sbatch --array=105-144 --mem=340000 -t 24:00:00 run_stage3_surrogate.sh

ls stage3_surrogate/*/interp/median_correlation_by_mic_pcc_threshold.csv | wc -l   # must be 144
python3 stage3_surrogate_report.py --out stage3_surrogate/results
```

That is where this document ends. Selection, installation and the biology
chain are `README.md` §4 — pick up at step (c).

**Expect to resubmit.** Both arrays lost cells to transient filesystem faults on
every run so far — 11/144 then 1/11 in training, 20/144 in the surrogate array.
Check the sentinel counts, resubmit the holes, repeat.

### Determinism

`seed=42` is fixed in the training config, and `batch_size=124`,
`n_batches_in_buffer=128`, `normalize_activations=expected_average_only_in` are
fixed across the grid. Same seed on the same GPU generation reproduces a cell.
Across GPU generations it will not — hence the H100 pin. Stage 4's surrogate
fits are sklearn on CPU and reproduce exactly.

---

## 9. Per-script reference — stages 0–4b

The commands in §3 and §8 are the happy path. This section is the surface
underneath them: every flag with its default, and a `file:line` for each value
that has no flag. Line numbers are as of **2026-08-26**; grep the quoted token
if the file has moved on.

Selection and the biology chain are not here — they are `README.md` §10.

### 9.1 `archive_superseded_code/cache_activations.py` — stage 0

Wrapped by `00_cache_activations.sh`. The ONLY thing that can rebuild
`$ACT_CACHE`, and every later stage depends on it.

| flag | default | effect |
|---|---|---|
| `--model` | required | encoder checkpoint; the wrapper passes `$SAE_MODEL_PATH` |
| `--dataset` | required | `$SAE_DATASET` — sets row order, which the cache preserves |
| `--out` | required | `$ACT_CACHE` |
| `--batch-size` | `128` | H100 memory only; does not change the values |
| `--verify-invariance` | off | re-encodes a sample and checks the cache is exact, not approximate (§2) |
| `--overwrite` | off | refuses to clobber an existing cache without it |

| edit point | where | note |
|---|---|---|
| force a rebuild | `CACHE_OVERWRITE=1` env, read at `00_cache_activations.sh:38` | passes `--overwrite` through |
| walltime / memory | `00_cache_activations.sh:4`, `:6` | 1 h / 32 GB, 1×H100 |

Rebuilding the cache invalidates all 144 trained SAEs. It is a stage-0 action,
not a tuning knob.

### 9.2 `archive_superseded_code/make_hp_grid.py` — the sweep grids

Writes `hp_sweep/configs_stage<N>.tsv` and prints the cell count on stdout, so
the `sbatch --array=` bound is never hand-typed.

| flag | default | effect |
|---|---|---|
| `--stage` | required, `1\|2\|3` | which grid to emit |
| `--from-results` | `""` | **required for `--stage 2`** — anchors the shape knobs on the stage-1 winner |
| `--out` | derived from `--stage` | override the TSV path |

| edit point | where | note |
|---|---|---|
| the stage-3 axes | `make_hp_grid.py:80-85` (`STAGE3`) | 3 × 4 × 4 × 3 = 144. Change these and the array bound changes — re-read the printed count |
| stage-3 learning rate | `:86` (`STAGE3_LR = 1e-4`) | held fixed by design; the ladder behind that choice is unscripted (§1) |
| defaults for unswept axes | `:45-46` (`BASE`) | what every cell inherits |
| tag format | `:89-96` (`fmt`, `tag_of`) | tags are directory names and appear in every downstream table — changing this orphans the existing 144 |

Run it from `$SAE_DIR`, calling it by path. It writes relative to the working
directory, so `cd`-ing into the archive puts the TSV in the wrong `hp_sweep/`.

### 9.3 `archive_superseded_code/run_hp_sweep.sh` — the training array

One array task = one grid row = one SAE. Cells with an existing `metrics.json`
are skipped **before Python starts**, so a partial array is safe to resubmit
verbatim.

| env knob | default | effect |
|---|---|---|
| `GRID` | — | TSV to index into; pass `hp_sweep/configs_stage3.tsv` |
| `STAGE` | — | output subdirectory under `$HP_DIR` |
| `STEPS` | **`30000`** | training steps, read at `run_hp_sweep.sh:68` |

**`STEPS=300000` is required for stage 3 and easy to forget.** A stage-3 cell
trained for 30,000 steps is not comparable to the rest of the grid and nothing
downstream will notice. Verify after the fact:

```bash
python3 -c "import json;print(json.load(open('hp_sweep/stage3/ex8_l0c1e-04_lr1e-04_bw2_th0.2/metrics.json'))['config']['total_training_steps'])"
# 300000
```

| edit point | where | note |
|---|---|---|
| walltime / memory / GPU | `run_hp_sweep.sh:4`, `:6`, `:7` | 4 h / 48 GB / `h100:1`. **Keep the H100 pin** — §2 measured a ~0.031 test-R² swing from device alone |
| concurrency | the `%N` in `--array=1-144%6` | queue policy, not a property of the script |

This driver has **no filesystem-fault retry guard** — `run_stage3_surrogate.sh`
does (§5), and adding the same guard here is a known outstanding improvement.

### 9.4 `archive_superseded_code/sae_train_cached.py` — one SAE

Called per cell by the driver; run it directly only to reproduce an ad-hoc
decision such as the `lr`/steps ladder in §1.

| flag | default | effect |
|---|---|---|
| `--cache` | required | `$ACT_CACHE` |
| `--output-path` | required | `hp_sweep/<stage>/<tag>/` |
| `--results` | `<output-path>/metrics.json` | where the metrics land |
| `--expansion-factor` | `16` | `d_sae = d_in × this`; stage 3 sweeps 8/16/32 |
| `--l0-coefficient` | `5e-4` | sparsity penalty; the axis that actually moves the grid (§6) |
| `--lr` | `3e-4` | **stage 3 overrides to 1e-4** |
| `--jumprelu-bandwidth` | `2.0` | stage 3 sweeps 0.5/1/2/4 |
| `--jumprelu-init-threshold` | `0.05` | stage 3 sweeps 0.01/0.05/0.2 |
| `--total-training-steps` | `30000` | stage 3 uses 300000 |
| `--seed` | `42` | fixed across the grid — see Determinism below |
| `--tag` | `""` | recorded in `metrics.json` |

`batch_size=124`, `n_batches_in_buffer=128` and
`normalize_activations=expected_average_only_in` are fixed in the script and not
exposed. Changing any of them makes cells incomparable to the existing 144.

### 9.5 `make_surrogate_grid.py` — the stage-4 work list

| flag | default | effect |
|---|---|---|
| `--sweep` | `hp_sweep/hp_sweep_results_stage3.csv` | input grid |
| `--out` | `stage3_surrogate/configs.tsv` | work list, sorted by alive count ascending |
| `--split` | `10000` | alive-count boundary between the small and large arrays |

`--split` decides which cells need `--mem=340000` (§5). The script prints the
two ranges; **retype the `sbatch --array=` bounds to match** after changing it.

### 9.6 `run_stage3_surrogate.sh` — the 144-cell surrogate array

| env knob | default | effect |
|---|---|---|
| `GRID` | `stage3_surrogate/configs.tsv` (`:78`) | work list to index into |
| `MIN_FREE_GIB` | `250` (`:125`) | free-space floor; the cell aborts rather than half-writing |

| edit point | where | note |
|---|---|---|
| features fitted per cell | `:97` (`SAE_N_FEATURES=alive`) | `alive` is the point of the grid run; an integer caps the dump instead |
| keep intermediates | `:194` (`rm -rf "$FEATSEQ_DIR" "$ACT_DIR"`) | delete the line to keep them; costs **~1 TB** across the grid (§4). The delete is already gated on the sentinel, so a dead cell keeps its intermediates anyway |
| walltime / memory | `:4` (`12:00:00`), `:7` (`120000`) | or override per submission: `-t 24:00:00 --mem=340000` |
| start stagger | the task-id-keyed sleep near the top | keyed to task id, **not** `$RANDOM`, so a resubmitted cell lands in the same slot and two arrays cannot resonate |
| env retry | the re-source loop | up to 6 attempts with backoff, then exit 9 — the mitigation for §5 |

Run `--array=1` first (~3 min) before committing the grid.

### 9.7 `stage3_surrogate_report.py` — collate

| flag | default | effect |
|---|---|---|
| `--root` | `stage3_surrogate` | per-config `interp/` dirs |
| `--sweep` | the stage-3 grid CSV | joins in `d_sae`, L0, dead % |
| `--out` | `stage3_surrogate/results` | writes `.csv` and `.md` |
| `--sort` | `median_ens_active` | display order only — **selects nothing** |

Configs without `interp/median_correlation_by_mic_pcc_threshold.csv` are
excluded rather than counted partially, so this is safe to run mid-array. That
file is the only trustworthy completion sentinel; `run_summary.csv` appears
part-way through.

### 9.8 What is *not* tunable here

Three things read as parameters but are structural. Changing them invalidates
the existing grid rather than re-running it:

- **The activation cache.** Every SAE was trained against one `.npz` in one row
  order. Rebuild it and all 144 `metrics.json` describe a different problem.
- **`seed=42` plus the H100 pin.** Same seed on the same GPU generation
  reproduces a cell; across generations it does not. Stage 4's sklearn fits are
  CPU and reproduce exactly regardless.
- **The tag format.** Tags are directory names, TSV keys, and the join key of
  every downstream table, including `selected_from.json`.
