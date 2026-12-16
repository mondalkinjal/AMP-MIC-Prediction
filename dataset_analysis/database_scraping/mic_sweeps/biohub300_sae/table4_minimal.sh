#!/bin/bash
#SBATCH --job-name=bh300-t4min
#SBATCH --account=energybio-eng
#SBATCH -t 00:30:00
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32000
#SBATCH --partition=standard
#SBATCH --output=/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/biohub300_sae/logs/table4_minimal_%j.out
#
# Minimal end-to-end reproduction of the grouped Table 4.
source /scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/biohub300_sae/env.sh regression
cd "${SAE_DIR}"
python table4_minimal.py
