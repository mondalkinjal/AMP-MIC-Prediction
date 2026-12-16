#!/bin/bash
#SBATCH --job-name=esm-axp-gdl-env
#SBATCH -t 03:00:00
#SBATCH -n 1
#SBATCH --mem=50000
#SBATCH --gpus=h100:1
#SBATCH --partition=gpu


source "/scratch/zt1/project/energybio/user/kinjal14/miniforge3/etc/profile.d/conda.sh"
conda activate regression_updated

python3 training_SAE.py
