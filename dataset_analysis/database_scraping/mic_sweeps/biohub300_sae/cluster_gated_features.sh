#!/bin/bash
#SBATCH --job-name=bh300-kmeans
#SBATCH --account=energybio-eng
#SBATCH -t 00:30:00
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32000
#SBATCH --partition=standard
#SBATCH --output=/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/biohub300_sae/logs/cluster_gated_features_%j.out
#
# k-means clustering of the 208 MIC-gated SAE features (silhouette over k = 15, 20, 30).
source /scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/biohub300_sae/env.sh regression
cd "${SAE_DIR}"
python cluster_gated_features.py "$@"
