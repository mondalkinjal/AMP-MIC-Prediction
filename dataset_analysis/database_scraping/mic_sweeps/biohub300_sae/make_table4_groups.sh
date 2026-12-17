#!/bin/bash
#SBATCH --job-name=bh300-table4g
#SBATCH --account=energybio-eng
#SBATCH -t 00:30:00
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32000
#SBATCH --partition=standard
#SBATCH --output=logs/make_table4_groups_%j.out
#
# Grouped Table 4: top 4 distinct MIC-associated features per dense/sparse x direction group.
source "${SLURM_SUBMIT_DIR:-$PWD}/env.sh" regression
cd "${SAE_DIR}"
python make_table4_groups.py
