#!/bin/bash
#SBATCH --job-name=e2e-cens-ablation
#SBATCH -t 8:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64000
#SBATCH --gpus=h100:1
#SBATCH --partition=gpu
#SBATCH -A energybio-eng
#SBATCH --array=1-2
#SBATCH --output=ablation_e2e_censored/logs/arm%a-%A.out

# End-to-end MSE finetuning ablation on the CENSORED dataset (10,415 sequences).
#   task 1: baseline  -> stock ESM++ large (ESMC-600M), no contrastive, no MLM
#   task 2: rnc_mlm   -> encoder after Rank-N-Contrast + auxiliary MLM
# Identical hyperparameters/seed/dataset for both; only --init differs.
#
# This is the censored counterpart of run_ablation_e2e_mse.sh, which runs the
# same two arms against the older Ecoli_all_sources_partition3.csv build.

set -euo pipefail

source "/scratch/zt1/project/energybio/user/kinjal14/miniforge3/etc/profile.d/conda.sh"
conda activate regression_updated

cd /scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/regression_gdl/esm-AxP-GDL/models/esmc_contrastive

# These libs otherwise spawn ~1 thread per core (~128 here), which blows past
# the per-user process limit (RLIMIT_NPROC=256) and makes forks fail.
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export NUMEXPR_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false

DB="/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping"
MIC_CSV="${DB}/mic_pipeline/out/Ecoli_MIC_censored.csv"

# Winner of the CENSORED contrastive sweep (mic_sweeps/censored/best_config.json):
# mlm_weight=0.3, rnc_temperature=1.0, lr=1e-4 -> checkpoint saved at epoch 15,
# frozen-probe test R2 = 0.6291 (val-selected epoch 25 gives 0.6220).
# NOTE: this is the checkpoint trained on the censored data — deliberately NOT
# hp_search/, which was fit on the older partition3 build.
RNC_CKPT="${DB}/mic_sweeps/censored/runs/mlm0.3_t1.0_lr0.0001/best_checkpoint"

case "${SLURM_ARRAY_TASK_ID}" in
  1) ARM="baseline"; INIT="ESMplusplus_large" ;;
  2) ARM="rnc_mlm";  INIT="${RNC_CKPT}" ;;
  *) echo "bad array id ${SLURM_ARRAY_TASK_ID}"; exit 1 ;;
esac

python3 finetune_e2e_mse.py \
	--arm "${ARM}" \
	--init "${INIT}" \
	--mic_csv "${MIC_CSV}" \
	--mic_logs_dir "ablation_e2e_censored/mic_data_logs" \
	--output_dir "ablation_e2e_censored/${ARM}" \
	--num_train_epochs 50 \
	--per_device_train_batch_size 32 \
	--encoder_lr 1e-5 \
	--head_lr 1e-3 \
	--warmup_ratio 0.1 \
	--max_seq_length 60 \
	--seed 42
