#!/bin/bash
#SBATCH --job-name=mic-latent-cpu
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16000
#SBATCH --partition=standard
#SBATCH --account=energybio-eng
#SBATCH --output=logs/latent-cpu-%j.out
set -euo pipefail
BASE=/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/rnc_multi
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mic-latent-mpl-${SLURM_JOB_ID}"
cd "$BASE"
/scratch/zt1/project/energybio/user/kinjal14/miniforge3/envs/ESMC_BioHub/bin/python -u plot_latent_comparison.py --device cpu --batch-size 8
