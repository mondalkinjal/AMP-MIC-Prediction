# SAE feature / MIC analyses

Post-hoc analyses of the two SAE arms (`censored_sae`, `baseline_sae`). Every
script reads the CSVs those chains already produced — none of them re-run the
SAE, so nothing here needs a GPU.

```
source ~/../miniforge3/etc/profile.d/conda.sh && conda activate regression_updated
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
```

The thread caps are not optional: numpy/OpenBLAS otherwise spawn ~1 thread per
core (128 here), which exceeds `RLIMIT_NPROC` (256) and fails at import.

| script | runtime | produces |
|---|---|---|
| `01_mic_dependence.py` | ~3 min | MIC↔feature dependence per partition; selection-stability check |
| `02_interpretability_by_mic.py` | ~45 min (~6 min with `--skip-insample`) | ensemble surrogate score under three fit/score splits, crossed with MIC thresholds |
| `03_activity_matched_control.py` | seconds | firing-rate confound control (needs 02 first) |
| `04_physicochemical_weights.py` | ~25 min | Ridge descriptor weights per feature, appended to the explanation file |

Scripts 01–03 write to `results/<arm>/`. Script 04 writes into each arm's
existing `sae_interpretability_outputs/`.

## Partition semantics

This governs how every number should be read:

| partition | split | n | role |
|---|---|---|---|
| 1 | train | 8,320 | RnC gradient updates ran on these — **in-sample** |
| 2 | val | 1,047 | val loss / checkpoint selection only |
| 3 | test | 1,048 | never seen by the RnC trainer |

Partition 1 MIC correlations are inflated by memorisation: 46 features exceed
\|r\|>0.70 there versus 3 on each of partitions 2 and 3, which are near-identical
in size. **Report partition 3; cite partition 2 as an independent replicate; do
not pool train+val for MIC correlations.**

## Known properties of the upstream pipeline

Documented because they affect interpretation, not because they are bugs:

- **Feature selection pools all three partitions.**
  `analyse_SAE.save_most_frequently_active_feature_files` ranks by firing count
  over partitions 1+2+3, so test participates in choosing which features are
  analysed. It is unsupervised — no MIC labels — and script 01 measures the
  impact: rank correlation against a train+val-only ranking is 0.9992
  (censored) / 0.9965 (baseline). Immaterial, but state the pooling in methods.
- **Selection is by firing frequency, not importance.** You keep the densest
  1,000 of 18,432 dictionary features. Rare, highly specific features — usually
  the interesting ones in SAE work — are excluded before analysis begins.
- **Activation files are dense.** The active-only filter in
  `save_most_frequently_active_feature_files` is commented out, so every
  sequence is written, including zeros. 92.2% of all activation values are
  exactly 0; the median feature is 98% zero. Pearson is a poor dependence
  measure on such a variable — see "not implemented" below.
- **`mic_to_sae_test_pcc` is Pearson, not a regression result.**
  `compute_mic_to_sae_pcc` fits a 1-D `LinearRegression` then correlates its
  prediction with truth; since the prediction is affine in MIC, this equals
  `sign(β) · corr(MIC, activation)`. The train/test split adds nothing. Describe
  it as a Pearson correlation in the paper.
- **MIC values are partly censored.** 25.2% derive from inequalities, 6.1% from
  ranges. All measures here treat them as exact. Rank statistics degrade more
  gracefully; consider reporting Spearman alongside Pearson (script 01 emits
  both).

## Not implemented

Discussed but not built — recorded so the gap is explicit:

- **General (non-linear) dependence measures.** Distance correlation, a
  firing/magnitude hurdle decomposition, and permutation-based FDR across the
  1,000 features. Pearson cannot see non-monotone dependence in a 98%-zero
  variable, so the ~90% of features currently reported as "no MIC relationship"
  are untested rather than negative. A pilot on 300 features found 43 with
  \|Pearson\|<0.10 but distance-correlation permutation z>3.
- **Permutation null and multiple-testing correction** for the headline
  correlations. The empirical null max across 1,000 features is \|r\|≈0.10–0.12,
  which is what makes the censored arm's 0.71 meaningful — but it is not
  currently computed inside these scripts.
