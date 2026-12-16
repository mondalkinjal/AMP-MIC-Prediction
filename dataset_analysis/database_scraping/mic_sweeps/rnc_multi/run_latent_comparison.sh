#!/bin/bash
#SBATCH --job-name=mic-latent
#SBATCH --time=00:20:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32000
#SBATCH --gpus=h100:1
#SBATCH --partition=gpu-h100
#SBATCH --account=energybio-eng
#SBATCH --output=logs/latent-%j.out
set -euo pipefail
BASE=/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/rnc_multi
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg
cd "$BASE"
/scratch/zt1/project/energybio/user/kinjal14/miniforge3/envs/ESMC_BioHub/bin/python -u plot_latent_comparison.py
