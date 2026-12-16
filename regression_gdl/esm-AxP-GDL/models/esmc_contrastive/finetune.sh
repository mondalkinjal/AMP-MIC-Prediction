#!/bin/bash
#SBATCH --job-name=esm-axp-gdl-env
#SBATCH -t 24:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --mem=50000
#SBATCH --gpus=h100:1


source "/scratch/zt1/project/energybio/user/kinjal14/miniforge3/etc/profile.d/conda.sh"
conda activate regression_updated

#export GPUS_PER_NODE=4

NGPUS="${SLURM_GPUS_ON_NODE:-2}"
accelerate launch --num_processes $NGPUS finetune.py
