#!/bin/bash
#SBATCH --job-name=bh300-sae-surrogate
#SBATCH --account=energybio-eng
#SBATCH -t 10:00:00
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120000
#SBATCH --output=/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/biohub300_sae/logs/04_surrogate_%j.out
#
# Stage 4/4 -- fit the interpretability surrogates per SAE feature: k-mer motif
# models at k=3/4/5 plus a standardised Ridge on physicochemical descriptors,
# averaged into an ensemble, scored by Pearson r against held-out test
# activations. Also computes the MIC->SAE per-feature correlation.
#
# The explanation table carries the descriptor Ridge weights (top-6 by |weight|
# plus the single maximal one) instead of the old physicochemical_contrast text,
# and the MIC-to-SAE test PCC per feature. --mic-pcc-thresholds drives the
# median-surrogate-correlation table over features whose |MIC r| clears each
# cutoff; 0.30 / 0.40 / 0.50 are the ones of interest.
#
# min-count, ridge-alpha, plot-active-threshold and plot-top-n are all left at
# the defaults the original run used (5, 10.0, 20.0, 6) -- only the input paths
# and the MIC file change. --mic-file is the censored dataset the base model
# was fine-tuned on, not the original Ecoli_all_sources_partition3.csv.
#
# Memory is 64G against the original 50G: the censored train+val activation CSV
# is ~30% larger (10,415 sequences vs 7,943). CPU only.

set -uo pipefail
source /scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/biohub300_sae/env.sh regression

cd "$ESMC_DIR"
mkdir -p "$INTERP_DIR"

echo "=== stage 4: surrogate fitting  start $(date) ==="
python3 "${ESMC_DIR}/sae_interpretability_pipeline_cluster_sklearn.py" \
    --train-val-file "${ACT_DIR}/feature_activation_train_val_cont.csv" \
    --test-sequence-file "${ACT_DIR}/feature_activation_test_sequences_cont.csv" \
    --test-label-file "${ACT_DIR}/feature_activation_test_labels_cont.csv" \
    --mic-file "$SAE_DATASET" \
    --mic-pcc-thresholds 0.0 0.10 0.20 0.30 0.40 0.50 0.60 0.70 \
    --output-dir "$INTERP_DIR"
rc=$?

if [ $rc -eq 0 ] && [ -f "${INTERP_DIR}/model_correlation_summary.csv" ]; then
    echo "--- model_correlation_summary.csv ---"
    cat "${INTERP_DIR}/model_correlation_summary.csv"
fi

if [ $rc -eq 0 ] && [ -f "${INTERP_DIR}/median_correlation_by_mic_pcc_threshold.csv" ]; then
    echo "--- median_correlation_by_mic_pcc_threshold.csv ---"
    cat "${INTERP_DIR}/median_correlation_by_mic_pcc_threshold.csv"
fi

echo "=== stage 4: surrogate fitting  done $(date) rc=${rc} ==="
exit $rc
