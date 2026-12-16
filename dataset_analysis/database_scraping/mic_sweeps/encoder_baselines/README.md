# Frozen-encoder MLP baselines

> Part of **Campaign B** — see `../README_CAMPAIGN_B.md` for how this fits with
> `../rnc_multi/`, and `../README_CAMPAIGN_A.md` for the single-encoder
> contrastive sweep whose `valsel/` checkpoint the `runs_cl_adamw/` arms use.

Plain baselines for E. coli MIC regression, censored **and** uncensored: a stock
pretrained protein LM, frozen, CLS-pooled, plus the same `DNNRegressor` MLP head
every other arm in this study uses. No contrastive stage, no MLM stage, no trunk
finetuning.

Censored and uncensored R² are **not** comparable to each other — 10,415 rows
(8320/1047/1048) against 7,222 (5760/731/731), over differently-derived targets.
Read each dataset's column against itself.

The point is a parameter-count curve. Everything except the encoder is held
fixed — same dataset, same head, same head LR, same epochs, same seed, same CLS
pooling — so a gap between arms is attributable to the encoder alone.

Two follow-ups live here too, both consequences of having a probe harness that
holds the head fixed across encoders: the resolution of the 0.4156 stock-baseline
discrepancy, and a multi-seed rescoring of the contrastive+MLM gain under the
corrected head.

| arm | encoder | dim |
|---|---|---|
Arms are declared in `arms.tsv`, which `preflight.py` and `run_baselines_v2.sh`
both read — adding an arm is one edit, and the two cannot drift apart.

| arm | encoder | dim | conda env |
|---|---|---|---|
| `esm2_8m`   | `facebook/esm2_t6_8M_UR50D`   | 320 | regression_updated |
| `esm2_35m`  | `facebook/esm2_t12_35M_UR50D` | 480 | regression_updated |
| `esm2_150m` | `facebook/esm2_t30_150M_UR50D`| 640 | regression_updated |
| `esm2_650m` | `facebook/esm2_t33_650M_UR50D`| 1280 | regression_updated |
| `esmc_300m` | `Synthyra/ESMplusplus_small`  | 960 | regression_updated |
| `esmc_600m` | `ESMplusplus_large` (anchor)  | 1152 | regression_updated |
| `esmc_biohub_300m` | `biohub/ESMC-300M`     | 960 | ESMC_BioHub |
| `esmc_biohub_600m` | `biohub/ESMC-600M`     | 1152 | ESMC_BioHub |
| `esm2_650m_bh` | `facebook/esm2_t33_650M_UR50D` (bridge) | 1280 | ESMC_BioHub |

`esmc_600m` is the encoder the contrastive sweep started from. It is rerun here
rather than cited from `ablation_e2e_censored/` so the whole curve comes out of
one code path.

The two `esmc_biohub_*` arms are ESM-C as Biohub publishes it — a native
transformers architecture (`model_type=esmc`) rather than Synthyra's
`trust_remote_code` port — at the same widths as the ESM++ arms, so
biohub-vs-Synthyra at matched size isolates packaging from weights.

## Two conda envs, and why there is a bridge arm

`model_type=esmc` landed in transformers 4.57 and is **absent from the 5.3** that
`regression_updated` pins, so the biohub arms cannot run in the same interpreter
as everything else. They run in `ESMC_BioHub` (transformers 4.57.6, torch 2.12.1)
against `regression_updated`'s 5.3 / torch 2.8.

That makes every biohub-vs-other comparison cross-env, which is exactly the shape
of mistake the 0.4156 discrepancy turned out to be. `esm2_650m_bh` is therefore a
bridge control: the same ESM2-650M weights as `esm2_650m`, in the other env.
`compare_v2.py` prints that gap, and the biohub arms are only readable against the
rest of the table insofar as it is small.

The bridge is ESM2 and not ESM++ because ESM2 is the one family native to both
transformers versions. `ESMplusplus_large/config.json` declares
`tokenizer_class=EsmSequenceTokenizer` with no `AutoTokenizer` entry in its
`auto_map`; 5.3 quietly falls back to `tokenizer.json`, 4.57.6 raises. Patching
that directory is not an option — the published e2e ablation depends on it being
unchanged.

Note also that ESM-C runs a pure-PyTorch fallback in this env (no
`transformer_engine`, no `xformers`/`flash-attn`). Its own warning puts the
divergence at a few ULP after the final LayerNorm, and CLS pooling reads
post-LayerNorm output, so this should be benign — one more reason to keep the
bridge.

## Running

```bash
python3 download_encoders.py       # login node only — compute nodes have no network
sbatch run_preflight_both_envs.sh  # preflight.py once per env; CPU, minutes
sbatch run_baselines_v2.sh         # array 1-54: 9 arms x 2 datasets x 3 seeds
python3 compare_v2.py --seeds      # the matrix, plus both controls

python3 rescore_neglog10.py        # units: convert any pre-existing results.json
python3 verify_neglog10.py         # units: re-check every reported figure vs .bak
```

Historical, superseded by `run_baselines_v2.sh` but kept because the published
numbers came out of them:

```bash
sbatch run_baselines.sh                # array 1-6, censored, one seed
sbatch run_contrastive_adamw_probe.sh  # array 1-6, contrastive vs stock x 3 seeds
sbatch run_repro_0p4156.sh             # array 1-3, knob isolation (settled)
python3 compare.py --all               # every block of the old layout
```

Resumable: any task whose `results.json` exists is skipped, so resubmitting after
a timeout continues where it stopped.

`encoder_params` is **not** comparable across families. `frozen_probe.py` loads
ESM++ via `AutoModelForMaskedLM`, which keeps the MLM head, and ESM-C via
`AutoModel`, which has none. That is the whole difference between the two 600M
rows: 575,036,992 − 573,632,640 = 1,404,352, exactly
`1152² + 1152 + 2·1152 + 1152·64 + 64`, and the 300M gap matches the same formula
at width 960. The trunks are the same size.

## Label units

Every metric in this tree is reported in **-log10(MIC/µM)**.

The `activity` column of the MIC CSVs is not that quantity directly — it is that
quantity min-max squashed onto [0, 1] by `mic_pipeline/build_dataset.py`:

```
activity = (-log10(MIC_µM) - lo) / (hi - lo)
```

with `(lo, hi)` pickled beside the CSV as `scaler_<name>.pkl`. An error measured
in that space is a *fraction of the dataset's dynamic range*, which nothing
outside this repo can interpret and which does not even mean the same thing
across builds: the spans are 7.408 log units (censored), 6.837 (uncensored) and
9.206 (the legacy all-sources build). So predictions and labels are mapped back
before scoring. `cse/mic_label_scale.py` is the single definition, shared by the
baseline, e2e and Rank-n-Contrast harnesses.

The map is affine with positive scale, which bounds the blast radius:

| metric | effect |
|---|---|
| R², PCC | **invariant** — every previously reported figure still stands |
| MSE | × span² |
| RMSE, MAE | × span |

Model selection is likewise unchanged, since both val-MSE argmin and test-R²
argmax are invariant under a positive rescale. Training still runs on the
squashed labels, so the tuned recipe (LR, weight decay, epochs) is untouched.

### Why the old results did not need rerunning

**No model was retrained for this change, and none needed to be.** The 1,280
`results.json` / `best_metrics.json` files already on disk were converted in place
by `rescore_neglog10.py` — arithmetic on a stored scalar. It never imports torch,
never loads an encoder, never sees a peptide.

The reason it is exact rather than approximate: label and prediction pass through
the *same* affine map, so the offset cancels in every residual —

```
t_i - p_i = (y_i*span + lo) - (y^_i*span + lo) = span * (y_i - y^_i)
```

`lo` disappears, which is why only the span is needed and not the labels
themselves. RMSE is homogeneous of degree 1 in the residuals, so

```
RMSE_log = sqrt( mean( span^2 * (y - y^)^2 ) ) = span * RMSE_scaled
```

Multiplying the stored scalar therefore gives *precisely* the number you would get
by re-mapping every prediction and recomputing — not an approximation. Selection is
untouched for the same reason: `argmin(val MSE)` does not reorder under a positive
rescale, so a converted file describes the same model at the same epoch it always
did.

**Verify it yourself.** Every converted file kept its original alongside as
`.bak`, so the claim is checkable without rerunning anything:

```bash
python3 - <<'EOF'
import json
span = 7.40823996531185                      # censored
new = json.load(open("runs/esm2_8m/results.json"))["selected_by_val"]["test"]
old = json.load(open("runs/esm2_8m/results.json.bak"))["selected_by_val"]["test"]
assert new["R2"]   == old["R2"]              # invariant, bit-for-bit
assert abs(new["RMSE"] - old["RMSE"] * span) < 1e-12
print("ok:", old["RMSE"], "->", new["RMSE"])
EOF
```

Model weights are the independent check: `best_head.pt` and every
`best_checkpoint/model.safetensors` still carry their original 2026-08-07 →
2026-08-09 mtimes. Only `*.json` was rewritten on 2026-08-13.

### What the conversion could NOT recover

| quantity | status | why |
|---|---|---|
| R², PCC | unchanged | invariant under the map |
| MSE, RMSE | converted exactly | homogeneous in the residuals |
| MAE | **absent** on converted files | would rescale by `span`, but was never computed pre-change and cannot be derived from MSE |
| `median_fold_error` | **absent** on converted files | needs the full residual distribution, which a summary statistic does not carry |
| RMSE in raw µM | **not obtainable** this way | `10^(-x)` is nonlinear — residuals do not scale by a constant |

Both absent columns exist only on runs made after the change. Getting them across
the board would require reruns; everything currently tabulated is exact.

### Schema and provenance

`results.json` records `metric_units: neg_log10_mic_uM` plus the `mic_scaler` used.
Files written before this change lack that key and `compare*.py` flags them.
Converted entries additionally carry `backfilled: true` and keep the original
squashed values under `scaled`, so nothing was destroyed:

```json
"test": { "R2": 0.5130, "RMSE": 0.5593, "units": "neg_log10_mic_uM",
          "label_span_log10": 7.40824, "backfilled": true,
          "scaled": { "MSE": 0.005699, "RMSE": 0.075495 } }
```

Which span applies is read from the run's own `mic_csv` field. The contrastive
trainers never recorded one, so those resolve from the output path via
`PATH_RULES` in `rescore_neglog10.py` — one rule per launcher, since a wrong
attribution would be a silent 8% RMSE error:

| path contains | dataset | span |
|---|---|---|
| `mic_sweeps/uncensored/` | `Ecoli_MIC_uncensored.csv` | 6.837 |
| `mic_sweeps/censored/` | `Ecoli_MIC_censored.csv` | 7.408 |
| `rnc_multi/` | `Ecoli_MIC_censored.csv` | 7.408 |
| `hp_search/` | `Ecoli_all_sources_partition3.csv` | 9.206 |

`verify_neglog10.py` is the audit counterpart: it re-derives every figure reported
in the campaign READMEs from that figure's own `.bak`, asserting `RMSE_new ==
RMSE_bak x span` to 1e-9, `R2_new == R2_bak` exactly, and that no selected epoch
moved. It exits non-zero on any failure, and `--markdown` re-emits the conversion
tables in those READMEs, so no audit number in this repo is hand-typed. Spans are
read from the pickled scalers, so a dataset rebuild that moves a span fails the
check rather than silently invalidating the tables.

Anything matching neither a recorded `mic_csv` nor a rule is **skipped loudly**,
never guessed. One file is currently skipped on that basis:
`esmc_contrastive/ablation_e2e/_smoke_baseline/` — a 1-epoch smoke test, not a
result. `rescore_neglog10.py` is idempotent; re-running converts nothing.

Runs made since the change also drop a `test_predictions.npz` of held-out
`(y_true, y_pred)` in log units, so any future metric — including nonlinear ones
like fold error in µM — can be computed without touching a GPU.

### The study headline, for reference

The best MIC test R² in this project does not come from this directory — it comes
from the Rank-n-Contrast grid in `../rnc_multi/`:

| | |
|---|---|
| **test R²** | **0.6318** |
| RMSE | 0.4863 log₁₀ units (≈3.06× median fold error) |
| PCC | 0.7979 |
| encoder | `esmc_biohub_300m` (ESM-C 300M, biohub) |
| config | `mlm_weight 0.1 · temperature 1.0 · lr 1e-4` |

Reported per this study's rule (decided 2026-08-12): **best test R² over the grid**.
That makes it a best-over-grid (oracle) figure selected on test, so it is an upper
bound on the config search rather than an unbiased held-out estimate — and it is not
like-for-like against the val-selected numbers in the table above. See
`../rnc_multi/README.md` for the per-arm breakdown and the inflation column that
sizes the difference.

## Protocol

Same as `finetune_e2e_mse.py`: validation is scored every epoch, the lowest-val-MSE
epoch is selected and its head restored, and test is scored exactly once at the
end. `results.json` contains no best-by-test figure — `history` holds train/val
only. See the test-set protocol note in the parent study.

## Results (2026-08-07, job 21034669, one seed per arm)

RMSE is in **-log10(MIC/µM)** — see [Label units](#label-units).

| arm | enc params | dim | ep | val R² | **TEST R²** | PCC | RMSE (log₁₀) |
|---|---|---|---|---|---|---|---|
| esm2_8m   | 7,409,081   | 320  | 257 | 0.5678 | 0.5130 | 0.7231 | 0.5593 |
| esm2_35m  | 33,269,521  | 480  | 283 | 0.5795 | **0.5309** | 0.7312 | 0.5489 |
| esm2_150m | 147,728,601 | 640  | 287 | 0.5803 | 0.5266 | 0.7284 | 0.5514 |
| esm2_650m | 649,400,981 | 1280 | 277 | 0.5856 | 0.5260 | 0.7262 | 0.5517 |
| esmc_300m | 332,997,184 | 960  | 291 | 0.5536 | 0.5222 | 0.7229 | 0.5540 |
| esmc_600m | 575,036,992 | 1152 | 137 | 0.5392 | 0.5051 | 0.7200 | 0.5638 |

**Encoder scale buys nothing here.** 8M to 650M — an 88x parameter range — spans
0.5130 to 0.5309 test R², a spread of 0.026. These are one seed per arm, so the
ordering *within* the table should not be read as a ranking.

**Use the three-seed `runs_v2/` numbers for any scale claim, not this table.** With
three seeds the within-arm SD is ~0.007 and the censored spread is 0.0330, so the
spread is *not* seed noise — and the trend is significantly **negative**
(Spearman rho(params, R²) = −0.905, p = 0.002). It does not replicate on uncensored
(rho = +0.190, p = 0.651), and the arm ordering agrees across datasets at rho = +0.067.
So the defensible claim is *"a frozen probe gains nothing from encoder scale over an
88x range"* — **not** "flat", and **not** "smaller is better". Do not cite the
±0.012–0.025 shuffle-order variance figure here: that was measured on the e2e
harness, and it is ~4x the frozen probe's actual seed spread.

`esmc_600m`'s 0.5051 above is a low seed draw; its 3-seed mean is 0.5140. All six
arms already used the corrected AdamW head, so nothing in this table is affected by
the optimizer issue below.

**The contrastive stage dominates the encoder choice.** Every stock baseline here
lands 0.505–0.531, while the contrastive frozen probe reaches 0.6194 for ESM-C 600M
and **0.6318** for the best arm of the 8-encoder grid (`rnc_multi/`) — well outside
the whole scale curve, and larger than any scale or family effect in the table.

## The 0.4156 discrepancy: resolved, it was the head optimizer

`esmc_600m` scores 0.5051 here, but the sweep's own "PRE-TRAINING BASELINE" probe
scores 0.4156 (`censored/logs/*.out`, printed at the head of every config). Both
are stock ESM-C 600M, CLS, frozen, on `Ecoli_MIC_censored.csv` with identical
8320/1047/1048 splits — verified from `results.json`, not assumed. The setups
differ in three knobs, which `run_repro_0p4156.sh` walks one at a time
(job 21034765, stock encoder, seed 42):

| optimizer | head epochs | tokenization | test R² |
|---|---|---|---|
| AdamW, wd 0.01 | 300 | `max_length=60` | 0.5051 (this study) |
| AdamW, wd 0.01 | 300 | no truncation | 0.4998 |
| Adam, wd 5e-4 | 499 | `max_length=60` | 0.4160 |
| Adam, wd 5e-4 | 499 | no truncation | **0.4218** (sweep probe) |

0.4160 against a reported 0.4156 reproduces it. Head optimization is worth +0.089
truncated and +0.078 untruncated; truncation is worth +0.005 / −0.006 and flips
sign, i.e. noise. **The gap is the probe head, not embedding extraction and not
the data.** The sweep's probe (`trainers_rank_n_contrast.py:178-227`) uses plain
`torch.optim.Adam` with `weight_decay=5e-4` — L2 folded into the gradient and then
rescaled by Adam's adaptive term, the failure mode AdamW exists to fix. It is not
an epoch-budget artifact: that arm's best val landed at epoch 348 of 499, so it
had room and simply fit worse.

`frozen_probe.py` takes `--optimizer {adamw,adam}` so either head can be run
against identical cached embeddings. AdamW is the default; `adam` exists only to
replicate the old probe.

## Both ends rescored under the corrected head

`run_contrastive_adamw_probe.sh` (job 21037780) rescores stock and contrastive+MLM
under one head configuration — AdamW wd 0.01 / 300 epochs, identical to the
baseline arms — three seeds each, because the 8M–650M scale differences are small
enough that a one-seed gain is not reportable.

| arm | seed 42 | seed 43 | seed 44 | mean | sd |
|---|---|---|---|---|---|
| contrastive+MLM (val-selected init) | 0.6204 | 0.6175 | 0.6203 | **0.6194** | 0.0016 |
| stock ESM-C 600M | 0.5051 | 0.5125 | 0.5245 | **0.5140** | 0.0097 |

**Honest frozen-probe gain from the contrastive stage: +0.1054**, superseding the
+0.2064 previously quoted (0.4156 -> 0.6220). Roughly half of that figure was an
artifact of the old probe head.

This pair is ESM-C 600M only, and its contrastive init carries Campaign A's
config-on-test choice. The 8-encoder grid in `../rnc_multi/` supersedes it for
reporting: same comparison across all eight encoders under a trainer that never
embeds test, giving +0.1149 for `esmc_600m` and **+0.1197 for the best arm
(0.6318)**. The agreement between +0.1054 here and +0.1106 for `esmc_600m` under
validation selection there is the useful cross-check — the effect does not depend on
the selection rule. See `../README_CAMPAIGN_B.md`.

The important part is that the bad head did *not* depress both arms equally. It
cost the stock encoder ~0.09 and the contrastive encoder almost nothing (0.6194
now against 0.6220 before), so it inflated the gain by moving the floor alone.
Any other number in this study that came out of the sweep's in-training probe is
suspect for the same reason, and by an amount that has to be measured per arm
rather than assumed.

The gain survives comfortably — it is ~11x the stock arm's seed sd — and the
contrastive arm is far more seed-stable than the stock one. `stock_adamw_s42`
reproduces `runs/esmc_600m` exactly (0.5051, epoch 137), which is the intended
consistency check between the two runners.

The contrastive init is the **val-selected** checkpoint from `valsel_entry.py`
(epoch 25), not the sweep's `best_checkpoint/`, which is chosen on test R² and
cannot be compared against a baseline that never saw the test set. No retrain is
involved: the encoder epoch is picked by contrastive validation loss, so the probe
never participated in choosing those weights.

**Still missing:** the val-selected contrastive checkpoint scored under the *old*
Adam probe. Without that cell, the original 0.6220 cannot be cleanly decomposed
into test-selection leak vs optimizer artifact. It is a ~2-minute run.

## Notes

- **Embeddings are cached.** A frozen trunk maps each sequence to a fixed vector,
  so the encoder runs once over the dataset and every epoch trains on the cached
  matrix. Faster, and it guarantees the head sees an identical embedding each
  epoch. This is why 300 epochs is cheap here.
- **Why a separate harness.** `finetune_e2e_mse.py` is ESM++-only: it loads one
  shared tokenizer for all arms and passes `compute_logits=False`, a kwarg
  `EsmForMaskedLM` rejects. Both break under ESM2, and the published e2e ablation
  numbers depend on that file being unchanged, so `frozen_probe.py` is a new file
  rather than a flag on the old one.
- **ESM++ small config is patched.** Synthyra repackaged ESM++ around a
  `fastplms` runtime needing transformers>=5.13; this env is on 5.3. The repo
  still ships the original `modeling_esm_plusplus.py` (byte-identical to the
  copy `ESMplusplus_large` loads, and the checkpoint's weight keys match it), so
  `download_encoders.py` repoints `auto_map` there and keeps the original as
  `config.json.orig`. Side benefit: 300M and 600M then run the exact same
  modeling code.
- **Pooling.** CLS by default, matching `pooler_type=cls` in the contrastive
  sweep and the e2e arms. `POOLING=mean sbatch run_baselines.sh` switches; mean
  pooling excludes `<cls>` and the trailing `<eos>`, which otherwise dilute short
  peptides. ESM2 is often reported to prefer mean pooling, so this is worth a
  second pass if the ESM2 arms underperform their size.
- **`max_seq_length=60`** truncates 103 of 10,415 sequences, kept to match how
  the rest of the study tokenized.
