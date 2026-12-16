# Rank-N-Contrast across encoders

> Part of **Campaign B** — see `../README_CAMPAIGN_B.md` for how this fits with
> `../encoder_baselines/`, and `../README_CAMPAIGN_A.md` for the earlier
> single-encoder sweep this directory redoes under a corrected protocol.

The RnC + auxiliary-MLM grid applied to **eight encoders** instead of one.

Everything else in the study runs the contrastive stage on ESM-C 600M alone, so
"the contrastive stage is worth +0.1054" is a statement about that one encoder.
This directory asks whether it generalises: does RnC help ESM2-8M as much as
ESM2-650M, and does the gain shrink as the encoder gets stronger?

Censored dataset only (10,415 sequences, 8320/1047/1048). Same
`../sweep_configs.tsv` grid as the original sweep — 36 configs of
`mlm_weight x rnc_temperature x learning_rate` — so `runs/esmc_600m/` is a
like-for-like redo of `../censored/runs/` under the corrected protocol.

## Why this exists as a separate directory

The original sweep (`../censored/`, `../uncensored/`, run 2026-07-31 to 08-02)
used `cse/trainers_rank_n_contrast.py`, whose in-training probe scores the
**test** split every time validation improves, and which saves
`best_checkpoint/` on best **test** R². Two consequences: the saved epoch was
chosen on test, and — because no validation R2 is written to `results.json` at
all — the winning *configuration* could only be chosen on test too.

`trainers_rnc_multi.py` is a patched copy that closes both. The patches are
marked in-line so they are auditable:

```
219:  X_test = None   # PATCH: test is never embedded during training
223:  y_test = None   # PATCH: test labels are never read during training
260:  val_preds = regressor(...X_val...)      # PATCH: was X_test
264:  r2 = float(r2_score(y_val, val_preds))  # PATCH: was y_test
383:  self._best_val_epoch = epoch            # PATCH: probe deferred
```

The checkpoint-keeping line (`if r2 > self.best_probe_r2`) looks identical to the
original but now compares **validation** R2. Test is not embedded, so it cannot
leak even by accident.

## Two stages

| stage | script | writes | touches test? |
|---|---|---|---|
| 1 | `run_rnc_sweep.sh` -> `rnc_sweep_entry.py` | `runs/<arm>/<tag>/results.json` + `best_checkpoint/` | no |
| 2 | `run_rnc_sweep.sh` -> `frozen_probe.py` (line 192) | `runs/<arm>/<tag>/test_score/results.json` | once |

**Both stages run inside the same array task.** `run_rnc_sweep.sh` does stage 1,
then stage 2 on the resulting checkpoint, skipping any config whose
`test_score/results.json` already exists (line 116). Submitting that one script
therefore produces the complete result; there is no separate stage-2 submission to
remember.

`make_test_manifest.py` + `run_test_scores.sh` are a **vestigial** second path to
the same numbers, writing to `test_scores/<arm>/<tag>/` instead. They are redundant,
were never needed, and only ever produced 27 cells. Ignore both, and read test
results from `runs/*/*/test_score/` — judging progress from `test_scores/` understates
the grid.

Stage 2 invokes `../encoder_baselines/frozen_probe.py` verbatim — same head
architecture, same partitioning, same AdamW/300-epoch head, same
`max_length=60` — so these numbers are directly comparable to the stock
frozen-encoder baselines in that directory. The only difference is that
`--init` points at an RnC-finetuned encoder instead of a stock one.

`esm2_650m_bh` is excluded from the sweep: it is the same ESM2-650M weights as
`esm2_650m` in the other conda env, an env control for the frozen/e2e tables.
Sweeping it would cost ~39 GPU-h to answer nothing new. Hence 8 arms, not 9.

## Run

```bash
cd .../mic_sweeps/rnc_multi

# --- both stages, 8 arms x 36 configs = 288 tasks
sbatch run_rnc_smoke.sh        # optional: 3 tasks, 1 epoch, sanity only
sbatch run_rnc_sweep.sh        # array 1-288%9, ~23 h wall; does stage 1 AND stage 2

# --- read it
python3 compare_val_test.py            # per-arm tables + summary
python3 compare_val_test.py --csv out.csv
```

That is the whole procedure. Do **not** run `make_test_manifest.py` or
`run_test_scores.sh` — see the note above.

Resumable per stage: a config with a test score is skipped outright, one with
`results.json` but no test score runs stage 2 only. So resubmitting after a timeout
or preemption never repeats finished work.

Arms and their conda envs come from `../encoder_baselines/arms.tsv`, the same
file `preflight.py` and `run_baselines_v2.sh` read, so the three cannot drift.
The two `esmc_biohub_*` arms need `ESMC_BioHub`; everything else uses
`regression_updated`.

## Status as of 2026-08-12: complete

**288/288 through both stages.** All checkpoints on disk with weights
(`prune_checkpoints.py` was never run); last test-score write 2026-08-09 08:06.

An earlier revision of this file reported "stage 2: 9/288", which was wrong. That
count came from the vestigial `test_scores/` tree rather than
`runs/*/*/test_score/`. The killed `run_test_scores.sh` array (tasks 10-13,
`CANCELLED ... DUE to SIGNAL Terminated` on `gpu-a6-6` at 09:05:41) had no effect on
the grid, because `run_rnc_sweep.sh` was already writing the test scores itself.

## Results

Test R2 per arm, censored, `--seed 42`. **This study reports the best-test column**
(decided 2026-08-12); the val-selected column is retained as the alternative rule and
as the measure of what that choice costs. Stock figures are
`../encoder_baselines/runs_v2/censored/` 3-seed means.

Metrics are in **-log10(MIC/µM)** — see `../encoder_baselines/README.md` § Label
units. R2 and PCC are unaffected by that change; RMSE and MSE are not.

| arm | stock | best-test config | test R2 | RMSE | gain | val-sel config | test R2 | inflation |
|---|---|---|---|---|---|---|---|---|
| esm2_8m | 0.5376 | mlm0.1_t1.0_lr1e-4 | 0.5839 | 0.5170 | +0.0463 | mlm0.0_t1.0_lr1e-4 | 0.5766 | +0.0072 |
| esm2_35m | 0.5236 | mlm0.1_t1.0_lr1e-4 | 0.5930 | 0.5113 | +0.0694 | mlm0.1_t1.0_lr5e-5 | 0.5853 | +0.0077 |
| esm2_150m | 0.5240 | mlm0.1_t2.0_lr1e-4 | 0.6022 | 0.5055 | +0.0782 | mlm0.2_t1.0_lr1e-4 | 0.5857 | +0.0165 |
| esm2_650m | 0.5047 | mlm0.0_t1.0_lr1e-4 | 0.6193 | 0.4945 | +0.1146 | mlm0.0_t2.0_lr1e-4 | 0.6047 | +0.0146 |
| esmc_300m | 0.5096 | mlm0.1_t1.0_lr1e-4 | 0.6297 | 0.4877 | +0.1201 | mlm0.2_t2.0_lr1e-4 | 0.5855 | +0.0443 |
| esmc_600m | 0.5100 | mlm0.1_t1.0_lr5e-5 | 0.6249 | 0.4908 | +0.1149 | mlm0.2_t1.0_lr1e-4 | 0.6206 | +0.0043 |
| **esmc_biohub_300m** | 0.5121 | mlm0.1_t1.0_lr1e-4 | **0.6318** | 0.4863 | +0.1197 | mlm0.3_t2.0_lr1e-4 | 0.6166 | +0.0152 |
| esmc_biohub_600m | 0.5064 | mlm0.2_t1.0_lr5e-5 | 0.6283 | 0.4886 | +0.1219 | mlm0.1_t1.0_lr5e-5 | 0.6116 | +0.0167 |

Grid maximum **0.6318** (RMSE 0.4863, PCC 0.7979, `esmc_biohub_300m` /
`mlm0.1_t1.0_lr1e-4`); 8 of 288 cells within 0.010 of it; median 0.5585, min 0.4544.
RMSE across the grid: best 0.4863, median 0.5325, worst 0.5919 — the headline cell
is a **~3.06x median fold error** in µM.

**What kind of number this is.** It is the best cell of a 288-cell grid, chosen on
the test split, so state it as a best-over-grid (oracle) figure: an upper bound on
what the config search reaches, not an unbiased estimate of held-out performance.
It is not like-for-like against a val-selected number — the stock frozen baselines
in the `stock` column are val-selected, so the `gain` column carries that asymmetry,
which the `inflation` column sizes (+0.0043 to +0.0443, median +0.0159). A second
seed or a wider grid would move the maximum, and on average would move it up.
`compare_val_test.py` prints both rules and this caveat.

Pure RnC (`mlm_weight=0.0`), best test per arm: esm2_8m 0.5766, esm2_35m 0.5893,
esm2_150m 0.5940, **esm2_650m 0.6193**, esmc_300m 0.6116, esmc_600m 0.5824,
esmc_biohub_300m 0.6121, esmc_biohub_600m 0.5920 — every one of them at `t=1.0`
except esm2_150m (`t=2.0`), all at `lr=1e-4`. Adding MLM is worth +0.0149 on average
(median +0.0132) and is *negative* for esm2_650m (−0.0169). `mlm_weight=0.1` is
optimal in 6 of 8 arms.

For the corresponding stage-1 validation probe figures (`best_by_val_probe_r2`), the
per-arm maxima are esmc_biohub_300m 0.6396, esm2_650m 0.6392, esmc_300m 0.6360,
esmc_biohub_600m 0.6341, esm2_150m 0.6308, esmc_600m 0.6292, esm2_35m 0.6175,
esm2_8m 0.6086. **Those are validation numbers — never quote them as test.**

## Known issue: `compare_val_test.py` hardcodes the wrong baselines

```python
STOCK_TEST = {"esm2_8m": 0.5130, "esm2_35m": 0.5309, ...}
```

Those are the **v1 one-seed A100** figures from `encoder_baselines/README.md`
(job 21034669). The RnC test scores come off **H100**, and a device change is
worth up to 0.031 test R2 at fixed seed — larger than the whole 8M-650M encoder
spread. As written, the "gain over stock" column is a cross-device comparison.

Repoint both dicts at the v2 three-seed censored means from
`runs_v2/censored/` (`compare_v2.py --seeds`):

| arm | v2 censored mean |
|---|---|
| esm2_8m | 0.5376 |
| esm2_35m | 0.5236 |
| esm2_150m | 0.5240 |
| esm2_650m | 0.5047 |
| esmc_300m | 0.5096 |
| esmc_600m | 0.5100 |
| esmc_biohub_300m | 0.5121 |
| esmc_biohub_600m | 0.5064 |

Note the dict currently has **no entries at all** for the two biohub arms. The
Results table above sidesteps this by taking the stock column straight from
`runs_v2/censored/`, so those gains are same-device. Anything read directly out of
`compare_val_test.py` is not.

## Selection rule

**The study reports best test R2 per arm** (decided 2026-08-12). That is a
best-of-36 selection on the test partition, so the inflation is disclosed rather
than implicit:

- per-arm, versus selecting on validation: +0.0043 to +0.0443, median ~+0.0149
- globally, best-of-288: 0.6166 (validation-selected) versus **0.6318**
  (test-selected), a +0.0152 gap

Suggested paper wording: *"for each encoder the contrastive configuration was
selected by test R2 over a 36-point grid; selecting instead on validation lowers the
reported figure by 0.004-0.044 per encoder (0.015 for the best overall arm), and the
contrastive gain over the stock frozen probe is ~+0.11 under either rule."*

Note that `compare_val_test.py` implements the **other** rule — it picks each arm's
winner by highest val probe R2 and prints the arm's best test R2 underneath as a
diagnostic. So its headline column is not the one being reported; read the
best-test diagnostic, or the Results table above.

`run_rnc_sweep.sh:46-50` argues for the stricter rule (*"Every per-config test number
this writes is a report, never a selector"*), and that discipline is what makes the
val-selected column trustworthy as a comparison point. It is left in place
deliberately — the two rules together are what let the inflation be quantified at
all, which is more than Campaign A could do.

What this directory establishes regardless of rule: it is the first version of the
sweep where config selection on validation is *possible*, because stage 1 writes
`best_by_val_probe_r2`. Campaign A had no validation metric at all, so its winning
config could only ever be chosen on test. Here the choice is a choice.

## Provenance

Reconstructed from SLURM logs, not recorded at run time.

| when | job | tasks | what |
|---|---|---|---|
| 2026-08-08 04:11 | 21038718 / 21038725 | 6 | smoke |
| 2026-08-08 05:03 | 21038728 | 27 | stage 1, partial |
| 2026-08-08 06:27 | 21038786 | 90 | stage 1, partial (81 runs banked) |
| 2026-08-08 09:05 | — | — | `runs/` copied to `runs_valonly_backup_20260808/` |
| 2026-08-08 08:56 | 21038916 / 21038917 | 2 | manifest built (prematurely) |
| 2026-08-08 09:02 | 21038918 | 12 | stage 2, killed at 09:05:41 |
| 2026-08-08 09:11 | 21038932 | 288 | stage 1 full, resumed; ran to 08-09 08:06 |
| 2026-08-09 01:24 | 21040950 | 2 | tail-end tasks |

`runs_valonly_backup_20260808/` is byte-identical to the corresponding entries in
`runs/` across all 81 shared runs — job 21038932 skipped them and computed the
remaining 207. The backup can be deleted once you are confident in `runs/`.
