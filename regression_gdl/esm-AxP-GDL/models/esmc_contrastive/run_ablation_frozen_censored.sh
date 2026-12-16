#!/bin/bash
#SBATCH --job-name=frozen-cens-probe
#SBATCH -t 8:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64000
#SBATCH --gpus=h100:1
#SBATCH --partition=gpu
#SBATCH -A energybio-eng
#SBATCH --array=1-2
#SBATCH --output=ablation_e2e_censored/logs/frozen%a-%A.out

# FROZEN-encoder MSE probe on the censored dataset, run through the SAME harness
# and the SAME held-out protocol as the e2e arms so the cells are comparable.
#
# Encoder: the contrastive+MLM checkpoint saved at epoch 15 of the censored sweep
# — the one whose probe scored test R2 = 0.6291 (best_metrics.json). Identical
# --init to the rnc_mlm e2e arm; the only difference is --freeze_encoder.
#
#   task 1: 50 epochs  -> schedule matched to the e2e arms (the controlled cell)
#   task 2: 300 epochs -> convergence check. The sweep's own probe ran up to 499
#           epochs on cached embeddings, so a 50-epoch head could simply be
#           underfit; this separates "frozen is worse" from "head undertrained".

set -euo pipefail

source "/scratch/zt1/project/energybio/user/kinjal14/miniforge3/etc/profile.d/conda.sh"
conda activate regression_updated

cd /scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/regression_gdl/esm-AxP-GDL/models/esmc_contrastive

export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export NUMEXPR_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false

DB="/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping"
MIC_CSV="${DB}/mic_pipeline/out/Ecoli_MIC_censored.csv"
RNC_CKPT="${DB}/mic_sweeps/censored/runs/mlm0.3_t1.0_lr0.0001/best_checkpoint"

case "${SLURM_ARRAY_TASK_ID}" in
  1) ARM="rnc_mlm_frozen";      EPOCHS=50  ;;
  2) ARM="rnc_mlm_frozen_long"; EPOCHS=300 ;;
  *) echo "bad array id ${SLURM_ARRAY_TASK_ID}"; exit 1 ;;
esac

python3 finetune_e2e_mse.py \
	--arm "${ARM}" \
	--init "${RNC_CKPT}" \
	--freeze_encoder \
	--mic_csv "${MIC_CSV}" \
	--mic_logs_dir "ablation_e2e_censored/mic_data_logs" \
	--output_dir "ablation_e2e_censored/${ARM}" \
	--num_train_epochs "${EPOCHS}" \
	--per_device_train_batch_size 32 \
	--head_lr 1e-3 \
	--warmup_ratio 0.1 \
	--max_seq_length 60 \
	--seed 42
