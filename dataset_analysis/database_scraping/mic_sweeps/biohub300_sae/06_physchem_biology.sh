#!/bin/bash
#SBATCH --job-name=bh300-sae-physchem-bio
#SBATCH --account=energybio-eng
#SBATCH -t 03:00:00
#SBATCH -n 1
#SBATCH --mem=96000
#SBATCH --output=/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/biohub300_sae/logs/06_physchem_biology_%j.out
#
# Stage 6/6 -- the physicochemical half of stage 5.
#
# Stage 5 asked what the MIC-correlated features read as SEQUENCE (k-mers, motif
# families, helical-face placement). Every one of those features also carries a
# Ridge over 37 bulk descriptors -- charge, hydropathy, both hydrophobic
# moments, length, residue-group fractions -- and stage 4 wrote those
# coefficients to disk without ever converting them into a statement about MIC.
#
# A raw coefficient says 'this property raises this feature's activation', which
# is a fact about the SAE. Composing it with the feature's signed potency
# direction turns it into d(log10 MIC)/d(SD of descriptor): a physicochemical
# SAR read entirely through the SAE. That pooled SAR is then checked against the
# univariate and multivariate descriptor -> log10 MIC fits computed directly
# from the dataset, which layer C never looks at, so agreement is a real test
# rather than a restatement.
#
# Trimmed on 2026-08-28, in three passes, to ONE output of THREE columns:
#   descriptor, mediated_dlog10_mic_per_sd, evidence_weight
# -- exactly what make_potency_rankings.py pools, and nothing else.
# feature_descriptor_weights_signed.csv -- the per-(feature, descriptor) votes
# that make_potency_rankings.py pools into physchem_potency_ranking.csv.
# Pass 1 removed the archetype clustering, decile response curves,
# chemical-niche landscape, measured-optimum curves, motif cross-tab,
# concordance JSON and markdown report. Pass 2 removed
# descriptor_potency_consensus.csv with layers C and D that fed it
# (pool_descriptor_consensus, direct_descriptor_sar) once the ranking stopped
# carrying descriptor_label and axis; 631 -> 517 lines. The
# --min-phys-fidelity flag went with them and is no longer accepted.
#
# --min-mic-pcc 0.30 keeps the same features stage 5 used -- 207 under the
# installed SAE -- so the two reports are about one population. --scaler-file
# converts activity deltas into log10(MIC uM). The fidelity gate that used to
# drop unfaithful features now lives nowhere: it only ever filtered the pooled
# consensus, which is gone, so every profiled feature votes in the ranking.
#
# Pass 3 (2026-08-28) rewrote build_feature_profiles down to the weight rows:
# gone are the per-feature `profiles` frame, the activation-decile dose-response,
# the chemical-niche Cohen's d block, and the entire length-residualised
# duplicate of the Ridge fit (a second fit, a second partial correlation, a
# second activity SD). With them went residualise, participation_ratio,
# partial_correlation, CANONICAL, DESCRIPTOR_LABEL, DESCRIPTOR_AXIS and the
# scipy spearmanr import. 631 -> 278 lines.
#
# RUNTIME: the removed layers were nearly all of the cost. A full run is now
# ~55 s and a few GB, not the 3 h / 96 G this header requests -- the SBATCH
# block above is left generous on purpose, but do not read it as an estimate.
# Verified 2026-08-28 by re-running the trimmed pipeline against the same
# inputs: 7,659 rows both before and after, and descriptor /
# mediated_dlog10_mic_per_sd / evidence_weight identical at max|diff| = 0.

# -u is deliberately off across the source: conda's activate/deactivate hooks
# are not nounset-clean (libxml2_deactivate.sh reads an unset
# xml_catalog_files_libxml2 and aborts the whole script under set -u), which
# killed job 21019287 four seconds in. Turned on again once the env is up, so
# the pipeline call itself still gets the check.
set -o pipefail
source /scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/biohub300_sae/env.sh regression
set -u

export MOTIF_DIR="${SAE_DIR}/motif_biology_outputs"
export PHYS_DIR="${SAE_DIR}/physchem_biology_outputs"
export MIC_SCALER="${PROJ}/AMP_Discovery/dataset_analysis/database_scraping/mic_pipeline/out/scaler_Ecoli_MIC_censored.pkl"

cd "$ESMC_DIR"
mkdir -p "$PHYS_DIR"

echo "=== stage 6: physicochemical biology  start $(date) ==="
python3 "${ESMC_DIR}/physchem_biology_pipeline.py" \
    --train-val-file "${ACT_DIR}/feature_activation_train_val_cont.csv" \
    --test-label-file "${ACT_DIR}/feature_activation_test_labels_cont.csv" \
    --mic-file "$SAE_DATASET" \
    --mic-correlated-file "${INTERP_DIR}/mic_correlated_features.csv" \
    --scaler-file "$MIC_SCALER" \
    --min-mic-pcc 0.30 \
    --ridge-alpha 1.0 \
    --output-dir "$PHYS_DIR"
rc=$?

echo "=== stage 6: physicochemical biology  done $(date) rc=${rc} ==="
exit $rc
