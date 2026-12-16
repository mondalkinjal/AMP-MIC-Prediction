#!/bin/bash
#SBATCH --job-name=esm-axp-gdl-env
#SBATCH -t 01:00:00
#SBATCH -n 1
#SBATCH --mem=50000



source "/scratch/zt1/project/energybio/user/kinjal14/miniforge3/etc/profile.d/conda.sh"
conda activate regression_updated

python3 interpret_SAE.py \
    --train-val-file outputs/feature_activation_train_val.csv \
    --test-sequence-file outputs/feature_activation_test_sequences.csv \
    --test-label-file outputs/feature_activation_test_labels.csv \
    --prediction-file outputs/feature_activation_predictions.csv \
    --feature-correlation-file outputs/feature_correlations_file.csv \
    --histogram-file outputs/histogram_correlations.png \
    --explanation-file outputs/SAE_explanations.csv \
    --min-count 5 \
    --ridge 10
