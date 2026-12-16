#!/bin/bash
#SBATCH --job-name=esm-axp-gdl-env
#SBATCH -t 00:20:00
#SBATCH -n 1
#SBATCH --mem=50000

source "/scratch/zt1/project/energybio/user/kinjal14/miniforge3/etc/profile.d/conda.sh"
conda activate regression_updated

python3 sae_interpretability_pipeline_cluster_sklearn.py \
  --train-val-file outputs/feature_activation_train_val_cont.csv \
  --test-sequence-file outputs/feature_activation_test_sequences_cont.csv \
  --test-label-file outputs/feature_activation_test_labels_cont.csv \
  --mic-file Ecoli_all_sources_partition3.csv \
  --output-dir sae_interpretability_outputs
