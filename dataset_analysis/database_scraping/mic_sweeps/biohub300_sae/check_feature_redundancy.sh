#!/bin/bash
#SBATCH --job-name=bh300-redundancy
#SBATCH --account=energybio-eng
#SBATCH -t 00:30:00
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32000
#SBATCH --partition=standard
#SBATCH --output=/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/biohub300_sae/logs/check_feature_redundancy_%j.out
#
# Activation redundancy among the MIC-gated SAE features (Table 4 top 15 and
# all |r| >= 0.30 features). Reads saved test activations only.
source /scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/biohub300_sae/env.sh
cd "${SAE_DIR}"
python check_feature_redundancy.py
