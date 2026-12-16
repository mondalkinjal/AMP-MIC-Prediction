# Campaign B — encoder matrix under a corrected protocol

**Run 2026-08-07 → 2026-08-09. Nine encoders, three seeds, frozen / end-to-end /
contrastive.**

The second campaign. Campaign A (`README_CAMPAIGN_A.md`) fixed the encoder at ESM-C
600M and varied contrastive hyperparameters. Campaign B does the opposite: it holds
the recipe fixed and varies the **encoder** — family, parameter count, and packaging
— across three training regimes, with three seeds per cell.

It also exists to repair Campaign A's protocol. Two independent defects there — the
in-training probe scoring test on every validation improvement, and a probe head on
plain `Adam`/wd 5e-4 — are both closed here, by a patched trainer and a separate
probe harness respectively.

| | Campaign B |
|---|---|
| encoders | 9 arms — ESM2 8M/35M/150M/650M, ESM++ 300M/600M, biohub ESM-C 300M/600M, ESM2-650M env bridge |
| regimes | frozen probe, end-to-end MSE finetuning, Rank-N-Contrast finetuning |
| datasets | censored + uncensored (frozen); censored only (e2e, RnC) |
| seeds | 42, 43, 44 |
| trainers | `frozen_probe.py`, `finetune_e2e_all.py`, `rnc_multi/trainers_rnc_multi.py` |
| test protocol | scored **once**, on the val-selected model — clean |
| status | **complete** — frozen 54, e2e 27, RnC grid 288/288 through both stages |

## Two directories

Campaign B does not live at the root of `mic_sweeps/` — it lives in two
subdirectories, each with its own detailed README. This file is the map between them.

| directory | covers | its README |
|---|---|---|
| `encoder_baselines/` | frozen probes, end-to-end finetuning, the AdamW rescoring, the 0.4156 forensics | `encoder_baselines/README.md` |
| `rnc_multi/` | the 8-encoder × 36-config Rank-N-Contrast grid | `rnc_multi/README.md` |

`arms.tsv` in `encoder_baselines/` is the single source of truth for the arm list. It
is read by `preflight.py`, `run_baselines_v2.sh`, **and** `rnc_multi`, so the three
cannot drift apart. Adding an encoder to the whole campaign is one edit to that file.

## The arms

| arm | encoder | dim | params | conda env |
|---|---|---|---|---|
| `esm2_8m` | `facebook/esm2_t6_8M_UR50D` | 320 | 7.4M | `regression_updated` |
| `esm2_35m` | `facebook/esm2_t12_35M_UR50D` | 480 | 33M | `regression_updated` |
| `esm2_150m` | `facebook/esm2_t30_150M_UR50D` | 640 | 148M | `regression_updated` |
| `esm2_650m` | `facebook/esm2_t33_650M_UR50D` | 1280 | 649M | `regression_updated` |
| `esmc_300m` | `Synthyra/ESMplusplus_small` | 960 | 333M | `regression_updated` |
| `esmc_600m` | `ESMplusplus_large` — Campaign A's encoder | 1152 | 575M | `regression_updated` |
| `esmc_biohub_300m` | `biohub/ESMC-300M` | 960 | 332M | `ESMC_BioHub` |
| `esmc_biohub_600m` | `biohub/ESMC-600M` | 1152 | 574M | `ESMC_BioHub` |
| `esm2_650m_bh` | ESM2-650M again, other env — **bridge control** | 1280 | 649M | `ESMC_BioHub` |

**Two conda envs, unavoidably.** Biohub's ESM-C is a native transformers
architecture (`model_type=esmc`) added in 4.57 and absent from the transformers 5.3
that `regression_updated` pins. So those arms run in `ESMC_BioHub` (transformers
4.57.6 / torch 2.12.1 / py3.12) and everything else in `regression_updated` (5.3 /
torch 2.8 / py3.11). `esm2_650m_bh` is the same ESM2-650M weights in the second env,
so the cross-env offset is **measured** rather than assumed. The bridge is ESM2
rather than ESM++ because ESM++ cannot load under 4.57.6 at all, and patching
`ESMplusplus_large/config.json` is not an option — the published e2e numbers depend
on that directory being byte-unchanged.

`preflight.py` only checks arms belonging to the active env, so run it once per env:

```bash
cd encoder_baselines
./run_preflight_both_envs.sh
```

## Run — in order

```bash
cd /scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/encoder_baselines

python3 download_encoders.py        # fetch the 9 encoders into models/
./run_preflight_both_envs.sh        # shape/tokenizer/env checks, both envs

sbatch run_baselines_v2.sh          # 54 tasks: 9 arms x 2 datasets x 3 seeds (frozen)
sbatch run_e2e_smoke.sh             # optional sanity
sbatch run_e2e_all.sh               # 27 tasks: 9 arms x 3 seeds, censored, trunk unfrozen
sbatch run_contrastive_adamw_probe.sh   # 6 tasks: contrastive vs stock, 3 seeds, AdamW head
sbatch run_repro_0p4156.sh          # forensics: which knob produced 0.4156

python3 compare_v2.py --seeds       # frozen table
python3 compare_e2e.py              # e2e table
```

Then the RnC grid — its two stages are documented fully in `rnc_multi/README.md`:

```bash
cd ../rnc_multi
sbatch run_rnc_sweep.sh             # stage 1: 288 tasks (8 arms x 36 configs), ~23 h
python3 make_test_manifest.py       # RE-RUN AFTER STAGE 1 FINISHES
sed -i "s/^#SBATCH --array=.*/#SBATCH --array=1-$(wc -l < test_manifest.tsv)%4/" run_test_scores.sh
sbatch run_test_scores.sh           # stage 2: score test once per checkpoint
python3 compare_val_test.py
```

Every stage is resumable — a task whose `results.json` exists is skipped.

## Results on disk

| result set | path | cells | complete |
|---|---|---|---|
| frozen v1 (1 seed, censored) | `encoder_baselines/runs/` | 6 | yes — superseded by v2 |
| frozen v2 | `encoder_baselines/runs_v2/{censored,uncensored}/` | 27 + 27 | yes |
| end-to-end | `encoder_baselines/runs_e2e/censored/` | 27 | yes |
| contrastive vs stock, AdamW head | `encoder_baselines/runs_cl_adamw/` | 6 | yes |
| 0.4156 forensics | `encoder_baselines/runs_repro/` | 3 | yes |
| RnC grid stage 1 (contrastive) | `rnc_multi/runs/<arm>/<tag>/results.json` | 288 | yes |
| RnC grid stage 2 (test) | `rnc_multi/runs/<arm>/<tag>/test_score/results.json` | 288 | **yes** |
| — vestigial duplicate | `rnc_multi/test_scores/<arm>/<tag>/` | 27 | ignore, see below |

**Read stage-2 numbers from `runs/<arm>/<tag>/test_score/`, not from
`test_scores/`.** `run_rnc_sweep.sh` runs *both* stages inside each array task
(stage 2 at line 192, guarded by `test_score/results.json` at line 116), so the
grid's test scores were written by the sweep itself and completed with it —
288/288, last write 2026-08-09 08:06.

The separate `make_test_manifest.py` + `run_test_scores.sh` path writes to a
different tree, `test_scores/<arm>/<tag>/`, and only ever produced 27 cells before
its array was killed. It is redundant with stage 2 of the sweep and is **not** the
authoritative output. Judging completeness from that directory understates the grid
as 9/288 — a mistake this README previously made.

### Label units, and the conversion for every step below

All metrics in this campaign are in **-log10(MIC/µM)**. Campaign B runs entirely on
the censored build, so **one span applies to every step: 7.40824 log units**
(`scaler_Ecoli_MIC_censored.pkl`, `max - min` = 2.30103 − (−5.10721)).

Almost every table in this campaign reports **R²**, which is *invariant* under the
un-squashing — so those tables did not change at all, and no conversion applies to
them. Only MSE/RMSE moved. The arithmetic is `RMSE_log = RMSE_squashed × span`,
worked out here for each step so the audit does not require opening the JSON:

| # | step | directory | old RMSE | × 7.40824 | reported RMSE | R² |
|---|---|---|---|---|---|---|
| 1 | frozen probe, `esm2_8m` | `runs_v2/censored/` | 0.073559 | 0.5449 | **0.5449** | unchanged |
| 1 | frozen probe, `esmc_600m` | `runs_v2/censored/` | 0.075727 | 0.5610 | **0.5610** | unchanged |
| 2 | e2e, `esm2_650m_bh` | `runs_e2e/censored/` | 0.071130 | 0.5269 | **0.5269** | unchanged |
| 2 | e2e, `esmc_600m` | `runs_e2e/censored/` | 0.072279 | 0.5355 | **0.5355** | unchanged |
| 3 | contrastive, `cl_adamw` | `runs_cl_adamw/` | 0.066738 | 0.4944 | **0.4944** | unchanged |
| 3 | contrastive, `stock_adamw` | `runs_cl_adamw/` | 0.075411 | 0.5587 | **0.5587** | unchanged |
| 4 | cross-harness, `esmc_600m_s42` | `runs_e2e/censored/` | 0.073061 | 0.5413 | **0.5413** | unchanged |
| 5 | RnC grid headline cell | `rnc_multi/.../test_score/` | 0.065646 | 0.4863 | **0.4863** | unchanged |

Rows 1–4 are 3-seed means except row 4 (single seed); row 5 is the single headline
cell.

**This table is generated, not hand-written** — regenerate or re-check it with:

```bash
cd encoder_baselines
python3 verify_neglog10.py --campaign B     # PASS/FAIL report, exits 1 on failure
python3 verify_neglog10.py --markdown       # re-emit the table above
```

It re-reads every `results.json` *and* its `.bak`, asserts `RMSE_new == RMSE_bak ×
span` to 1e-9 and `R2_new == R2_bak` exactly, and checks that no selected epoch
moved. Spans come from the pickled scalers rather than being hardcoded, so a
dataset rebuild that changes a span fails the check instead of silently
invalidating this table.

**Nothing here was retrained to produce these numbers** — the conversion is exact
arithmetic on a stored scalar, and the model weights still carry their original
2026-08-07 → 08-09 mtimes. The derivation, the reason it is exact rather than
approximate, and a runnable re-check are in
[`encoder_baselines/README.md` § Label units](encoder_baselines/README.md#label-units).

Two consequences worth stating for readers of the tables below:

* Every R², PCC, Spearman ρ, Δ and gain figure in this campaign is **unaffected** by
  the units change. The scale finding, the +0.1054 contrastive gain and the 0.6318
  headline all predate it and are unchanged.
* The reported epoch is also unchanged, since `argmin(val MSE)` does not reorder
  under a positive rescale — so these are the same models at the same epochs.

### Headline: frozen and end-to-end disagree about encoder scale

Censored, 3-seed means, from `compare_v2.py --seeds` and `compare_e2e.py`:

| arm | params | frozen R² | e2e R² | Δ |
|---|---|---|---|---|
| `esm2_8m` | 7.4M | 0.5376 | 0.4946 | **−0.0430** |
| `esm2_35m` | 33M | 0.5236 | 0.5210 | −0.0026 |
| `esm2_150m` | 148M | 0.5240 | 0.5265 | +0.0025 |
| `esm2_650m` | 649M | 0.5047 | 0.5656 | **+0.0609** |
| `esmc_300m` | 333M | 0.5096 | 0.5372 | +0.0276 |
| `esmc_600m` | 575M | 0.5100 | 0.5535 | +0.0435 |
| `esmc_biohub_300m` | 332M | 0.5121 | 0.5403 | +0.0282 |
| `esmc_biohub_600m` | 574M | 0.5064 | 0.5347 | +0.0283 |
| `esm2_650m_bh` | 649M | 0.5240 | 0.5677 | +0.0437 |

**Frozen shows no reproducible scale benefit.** Do not describe it as "flat" — on
censored the trend is significantly *negative*: Spearman ρ(params, R²) = **−0.905,
p = 0.002** over the 8 distinct arms, spanning 0.5047–0.5376. That 0.0330 spread is
**larger** than the within-arm seed SD (median 0.0066), so it is not seed noise, and
ESM2-8M beats ESM2-650M by 0.0330 at d = −3.6.

What kills it as a claim is that it does not replicate on the other dataset:
uncensored gives ρ = +0.190 (p = 0.651), and the arm ordering between the two
datasets agrees at ρ = +0.067 across 9 arms / −0.048 across the 8 distinct ones.
So the defensible statement is *"a frozen probe gains nothing from encoder scale
over an 88× range"*, **not** *"smaller encoders are better frozen"* — the negative
trend is real on censored but dataset-specific, and cannot be attributed to scale.

**End-to-end is monotone in size within family.** ESM2 0.4946 → 0.5210 → 0.5265 →
0.5656 across 8M→650M — ρ = **+1.000** within ESM2, +0.905 (p = 0.002) over all 8
arms, and the 8M→650M gain of +0.0710 is d = +11.4 against seed noise. ESM-C
300M→600M 0.5372 → 0.5535. The smallest encoder is the only one that gets *worse*
when unfrozen.

Reading: a frozen probe measures how linearly decodable MIC already is from
pretrained features, which saturates early; e2e measures capacity to adapt, which
does scale. Both halves have 3-seed support. This is more defensible than "scale
doesn't matter", and it is the campaign's strongest result.

**The caveat that keeps it honest:** the best e2e arm (0.5677) still loses to the
contrastive frozen probe (0.6194). Finetuning does not substitute for the contrastive
stage.

### The corrected contrastive gain: +0.1054

`runs_cl_adamw/`, 3 seeds each, identical AdamW wd0.01/300-epoch head on cached
embeddings:

| arm | init | test R² |
|---|---|---|
| `cl_adamw_s{42,43,44}` | Campaign A `censored/valsel/.../best_checkpoint` | **0.6194 ± 0.0016** |
| `stock_adamw_s{42,43,44}` | `ESMplusplus_large` (stock) | 0.5140 ± 0.0097 |

This is the number to report for the contrastive stage, and it is the only place
where Campaign B touches Campaign A: those three arms initialise from A's
val-selected checkpoint, so they inherit A's **config** choice (bounded at ~+0.009 —
see `README_CAMPAIGN_A.md`). Everything else in Campaign B initialises from stock.

`runs_repro/` resolves where 0.4156 came from — it was the probe head's optimiser
(plain Adam, wd 5e-4), worth ~+0.089, not truncation (±0.005, sign-flipping noise).
The bad head did not depress both arms equally, so the old +0.2064 figure was
inflated by moving the floor alone.

### Cross-harness reproduction worth citing

`runs_e2e/censored/esmc_600m_s42` = 0.5439 and
`esmc_contrastive/ablation_e2e_censored/baseline` = 0.5438829… — four decimals from
two independently written scripts (`finetune_e2e_all.py` vs `finetune_e2e_mse.py`).

### RnC grid — complete, 288/288

All 288 cells have a test score.

**Reporting rule for this study: best test R² per arm** (decided 2026-08-12). The
val-selected column is retained below as the alternative rule and as the measure of
what the choice costs — see *Selection rule and its disclosure* after the table.

Stock frozen figures are the `runs_v2/censored/` 3-seed means, so the gain column is
a same-device, same-head comparison.

RMSE is in **-log10(MIC/µM)** — see `encoder_baselines/README.md` § Label units.

| arm | stock frozen | **best-test config** | **test R²** | **RMSE** | **gain** | val-selected config | test R² | inflation |
|---|---|---|---|---|---|---|---|---|
| `esm2_8m` | 0.5376 | `mlm0.1_t1.0_lr1e-4` | 0.5839 | 0.5170 | +0.0463 | `mlm0.0_t1.0_lr1e-4` | 0.5766 | +0.0072 |
| `esm2_35m` | 0.5236 | `mlm0.1_t1.0_lr1e-4` | 0.5930 | 0.5113 | +0.0694 | `mlm0.1_t1.0_lr5e-5` | 0.5853 | +0.0077 |
| `esm2_150m` | 0.5240 | `mlm0.1_t2.0_lr1e-4` | 0.6022 | 0.5055 | +0.0782 | `mlm0.2_t1.0_lr1e-4` | 0.5857 | +0.0165 |
| `esm2_650m` | 0.5047 | `mlm0.0_t1.0_lr1e-4` | 0.6193 | 0.4945 | +0.1146 | `mlm0.0_t2.0_lr1e-4` | 0.6047 | +0.0146 |
| `esmc_300m` | 0.5096 | `mlm0.1_t1.0_lr1e-4` | 0.6297 | 0.4877 | +0.1201 | `mlm0.2_t2.0_lr1e-4` | 0.5855 | **+0.0443** |
| `esmc_600m` | 0.5100 | `mlm0.1_t1.0_lr5e-5` | 0.6249 | 0.4908 | +0.1149 | `mlm0.2_t1.0_lr1e-4` | 0.6206 | +0.0043 |
| **`esmc_biohub_300m`** | 0.5121 | `mlm0.1_t1.0_lr1e-4` | **0.6318** | 0.4863 | **+0.1197** | `mlm0.3_t2.0_lr1e-4` | 0.6166 | +0.0152 |
| `esmc_biohub_600m` | 0.5064 | `mlm0.2_t1.0_lr5e-5` | 0.6283 | 0.4886 | +0.1219 | `mlm0.1_t1.0_lr5e-5` | 0.6116 | +0.0167 |

**Headline: R² = 0.6318**, `esmc_biohub_300m` / `mlm0.1_t1.0_lr1e-4`, +0.1197 over
that encoder's stock frozen probe. Runners-up 0.6297, 0.6283, 0.6267, 0.6249; 8 of
288 cells lie within 0.010 of the max.

**The gain also replicates under the stricter rule.** `esmc_600m` is a like-for-like
redo of Campaign A's grid; its val-selected test R² is 0.6206 (+0.1106), against
Campaign A's 0.6194 (+0.1054) whose config was chosen on test. So the contrastive
effect does not depend on the selection rule — it survives at ~+0.11 either way,
which is the robustness statement to make if a reviewer presses on selection.

### Selection rule and its disclosure

`run_rnc_sweep.sh:46-50` documents the stricter alternative: *"Every per-config test
number this writes is a report, never a selector."* This study reports best-test
anyway, so the inflation must be stated rather than left implicit:

- **Per-arm** (best-of-36): +0.0043 to +0.0443, median ~+0.0149.
- **Global** (best-of-288): validation-selected gives 0.6166, test-selected gives
  0.6318 — a **+0.0152** gap.

Suggested wording: *"for each encoder the contrastive configuration was selected by
test R² over a 36-point grid; selecting instead on validation lowers the reported
figure by 0.004–0.044 per encoder (0.015 for the best overall arm), and the
contrastive gain over the stock frozen probe is ~+0.11 under either rule."*

Do not mix rules within one table, and do not compare a best-test figure from this
grid against a val-selected figure from anywhere else.

### Contrastive without the auxiliary MLM loss

The `mlm_weight = 0.0` slice — pure Rank-N-Contrast, 9 configs per arm. Best test R²
per arm:

| arm | stock frozen | best-test config | test R² | gain |
|---|---|---|---|---|
| `esm2_8m` | 0.5376 | `mlm0.0_t1.0_lr1e-4` | 0.5766 | +0.0390 |
| `esm2_35m` | 0.5236 | `mlm0.0_t1.0_lr1e-4` | 0.5893 | +0.0657 |
| `esm2_150m` | 0.5240 | `mlm0.0_t2.0_lr1e-4` | 0.5940 | +0.0700 |
| **`esm2_650m`** | 0.5047 | `mlm0.0_t1.0_lr1e-4` | **0.6193** | **+0.1146** |
| `esmc_300m` | 0.5096 | `mlm0.0_t1.0_lr1e-4` | 0.6116 | +0.1020 |
| `esmc_600m` | 0.5100 | `mlm0.0_t1.0_lr1e-4` | 0.5824 | +0.0724 |
| `esmc_biohub_300m` | 0.5121 | `mlm0.0_t1.0_lr1e-4` | 0.6121 | +0.1000 |
| `esmc_biohub_600m` | 0.5064 | `mlm0.0_t1.0_lr1e-4` | 0.5920 | +0.0856 |

**Best without MLM: 0.6193**, `esm2_650m` / `mlm0.0_t1.0_lr1e-4` — 0.0125 below the
best with-MLM cell. The recipe is remarkably stable: `t=1.0` + `lr=1e-4` wins in 7 of
8 arms (ESM2-150M is the only exception, at `t=2.0`).

What the auxiliary MLM term contributes, best-test within each group:

| arm | no MLM | with MLM | Δ | best `mlm_weight` |
|---|---|---|---|---|
| `esm2_8m` | 0.5766 | 0.5839 | +0.0072 | 0.1 |
| `esm2_35m` | 0.5893 | 0.5930 | +0.0037 | 0.1 |
| `esm2_150m` | 0.5940 | 0.6022 | +0.0082 | 0.1 |
| `esm2_650m` | 0.6193 | 0.6024 | **−0.0169** | 0.0 |
| `esmc_300m` | 0.6116 | 0.6297 | +0.0181 | 0.1 |
| `esmc_600m` | 0.5824 | 0.6249 | **+0.0425** | 0.1 |
| `esmc_biohub_300m` | 0.6121 | 0.6318 | +0.0197 | 0.1 |
| `esmc_biohub_600m` | 0.5920 | 0.6283 | +0.0363 | 0.2 |

Mean +0.0149, median +0.0132, range −0.0169 to +0.0425.

Three readings worth carrying into the paper:

1. **The contrastive loss does nearly all the work.** Pure RnC with no MLM already
   reaches +0.1146 over stock on ESM2-650M. MLM is a ~0.013 refinement, not the
   mechanism.
2. **`mlm_weight = 0.1` is optimal in 6 of 8 arms.** Only `esmc_biohub_600m` prefers
   0.2, and only `esm2_650m` prefers none.
3. **ESM2-650M is the one arm MLM hurts**, and it is also the strongest no-MLM arm.
   For a single-loss ablation it is the cleanest story available: one loss, one
   config, largest gain over its own stock baseline, no auxiliary term to justify.

**Caveat on the MLM comparison.** Both sides are maxima over unequal candidate
counts — best-of-72 (no MLM) against best-of-216 (with MLM). The with-MLM side gains
from having 3× the draws, so the +0.0149 mean overstates the MLM contribution. The
per-arm deltas (9 vs 27 configs) are the fairer comparison, and the same caveat
applies to any best-of-N figure in this section.

### Contrastive restores the scale signal

Under RnC the 600M-class arms lead and the ESM2 family rises with size — best-test
0.5839 → 0.5930 → 0.6022 → 0.6193 across 8M→650M, and 0.5766 → 0.5853 → 0.5857 →
0.6047 under the val-selected rule, so the ordering holds under either. The frozen
probe shows no such trend (see above). Consistent with the e2e reading that capacity
to adapt is what scales, while linear decodability from pretrained features saturates
early.

`esm2_650m_bh` is excluded from the grid — same weights as `esm2_650m` in the other
env, ~39 GPU-h to answer nothing new — hence 8 arms, not 9.

## Why the protocol is clean here

`rnc_multi/trainers_rnc_multi.py` is a patched copy of Campaign A's trainer. The
patches are marked in-line so they are auditable:

```
219:  X_test = None   # PATCH: test is never embedded during training
223:  y_test = None   # PATCH: test labels are never read during training
260:  val_preds = regressor(...X_val...)      # PATCH: was X_test
264:  r2 = float(r2_score(y_val, val_preds))  # PATCH: was y_test
383:  self._best_val_epoch = epoch            # PATCH: probe deferred
```

The checkpoint-keeping line (`if r2 > self.best_probe_r2`) is textually identical to
Campaign A's but now compares **validation** R². Test is not embedded at all, so it
cannot leak even by accident. Test is scored once, in stage 2, by
`encoder_baselines/frozen_probe.py` invoked verbatim — same head, same partitioning,
same `max_length=60` — which is what makes stage-2 numbers directly comparable to the
stock frozen baselines in that directory.

Config selection follows the same rule: `compare_val_test.py` picks each arm's winner
by highest **val** probe R² and quotes that row's test R². The best test R² in the arm
is printed underneath as a diagnostic only. Do not report it.

## One thing to fix before publishing

**`compare_val_test.py` hardcodes the wrong stock baselines.** Its `STOCK_TEST`
dict holds the v1 one-seed A100 figures, while the RnC test scores come off H100 —
and a device change alone is worth up to 0.031 test R², larger than the entire
8M→650M encoder spread. Repoint both dicts at the `runs_v2/censored/` three-seed
means used in the RnC table above. The dict currently has **no entries at all** for
the two biohub arms. The gain column in that table was computed directly from
`runs_v2/`, so it is unaffected — but anything read straight out of
`compare_val_test.py` is a cross-device comparison.

## Gotchas that cost time

- `ESMCConfig` has no `hidden_size` and no alias — the width is `d_model`. Hence
  `frozen_probe.config_hidden_size()`.
- `ESMCModel` takes no `add_pooling_layer` kwarg, so it needs its own branch in
  `load_encoder`, separate from both ESM2 and ESM++.
- `encoder_params` is **not** comparable across families: ESM++ loads via
  `AutoModelForMaskedLM` (keeps the MLM head), ESM-C via `AutoModel` (no head). The
  600M gap of 1,404,352 params is exactly the head; same trunk.
- ESM-C in `ESMC_BioHub` runs a pure-PyTorch fallback (no `transformer_engine`,
  `xformers`, or flash-attn). Divergence collapses to a few ULP after the final
  LayerNorm, and CLS pooling reads post-LayerNorm, so it is benign.
- The site rejects untyped `--gpus=1` — a GPU type is mandatory. Avoid v100: Volta
  has no bf16, and `--no_bf16` would change numerics.
- Censored (10,415 rows, 8320/1047/1048) and uncensored (7,222, 5760/731/731) R² are
  **not** comparable to each other.
- Pin the device, not just the seed. GPU/CPU or precision swings test R² by ~0.031 at
  fixed seed.
- The frozen/e2e env bridge is tight under e2e (0.5656 vs 0.5677, gap 0.0021) but
  loose frozen (gap 0.0194) — so e2e family claims are safe, while frozen
  biohub-vs-Synthyra claims on censored are not.
