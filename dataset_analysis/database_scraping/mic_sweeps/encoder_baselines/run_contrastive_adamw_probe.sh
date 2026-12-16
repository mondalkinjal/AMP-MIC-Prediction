#!/bin/bash
#SBATCH --job-name=cl-adamw
#SBATCH -t 0:25:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64000
#SBATCH --gpus=a100:1
#SBATCH --partition=gpu
#SBATCH -A energybio-eng
#SBATCH --array=1-6
#SBATCH --output=logs/cladamw%a-%A.out
#
# Re-score the contrastive+MLM encoder with the CORRECTED probe head.
#
# The sweep's in-training probe optimises the head with plain Adam + L2 wd 5e-4
# for 499 epochs, which underfits: it reproduces test R2=0.4160 on the stock
# encoder against 0.5051 for the same embeddings under AdamW (runs_repro/
# repro_optim vs runs/esmc_600m). Every headline number in the study that came
# out of that probe -- including the 0.6220 contrastive figure -- is therefore
# depressed by an unknown amount, and the amount need not be equal across arms.
#
# This rescores both ends of the claimed gain under one head configuration:
# AdamW wd 0.01 / 300 epochs / val-selected, identical to the encoder_baselines
# arms. Three seeds each, because the 0.026 spread across the whole 8M-650M
# parameter curve sat inside run-to-run variance and a one-seed gain is not
# reportable.
#
#   contrastive : censored/valsel/.../best_checkpoint  (val-selected, epoch 25)
#   stock       : ESMplusplus_large                    (untrained anchor)
#
# The contrastive checkpoint is the VAL-selected one from valsel_entry.py, not
# the sweep's best_checkpoint/ -- the latter is chosen on test R2 and cannot be
# compared against a baseline that never saw the test set.
#
# No retrain is involved: valsel_entry.py picks the encoder epoch by contrastive
# validation loss, so the probe never participated in choosing these weights and
# retraining under a fixed probe would return the same checkpoint.

set -euo pipefail

BASE="/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/encoder_baselines"
SWEEPS="/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps"
DB="/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping"
MIC_CSV="${DB}/mic_pipeline/out/Ecoli_MIC_censored.csv"

CL_CKPT="${SWEEPS}/censored/valsel/mlm0.3_t1.0_lr0.0001/best_checkpoint"
STOCK="/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/regression_gdl/esm-AxP-GDL/models/esmc_contrastive/ESMplusplus_large"

cd "$BASE"

source "/scratch/zt1/project/energybio/user/kinjal14/miniforge3/etc/profile.d/conda.sh"
conda activate regression_updated

export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export NUMEXPR_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1

case "${SLURM_ARRAY_TASK_ID}" in
  1) INIT="$CL_CKPT"; SEED=42; ARM="cl_adamw_s42" ;;
  2) INIT="$CL_CKPT"; SEED=43; ARM="cl_adamw_s43" ;;
  3) INIT="$CL_CKPT"; SEED=44; ARM="cl_adamw_s44" ;;
  4) INIT="$STOCK";   SEED=42; ARM="stock_adamw_s42" ;;
  5) INIT="$STOCK";   SEED=43; ARM="stock_adamw_s43" ;;
  6) INIT="$STOCK";   SEED=44; ARM="stock_adamw_s44" ;;
  *) echo "bad array id ${SLURM_ARRAY_TASK_ID}"; exit 1 ;;
esac

OUT="${BASE}/runs_cl_adamw/${ARM}"
if [ -f "${OUT}/results.json" ]; then
    echo "[skip] ${ARM} already has results.json"
    exit 0
fi

echo "=== $(date) START ${ARM} | init=${INIT} seed=${SEED} ==="

python3 "${BASE}/frozen_probe.py" \
	--arm "${ARM}" \
	--init "${INIT}" \
	--mic_csv "${MIC_CSV}" \
	--mic_logs_dir "${BASE}/mic_data_logs" \
	--output_dir "${OUT}" \
	--num_train_epochs 300 \
	--per_device_train_batch_size 32 \
	--head_lr 1e-3 \
	--weight_decay 0.01 \
	--optimizer adamw \
	--max_seq_length 60 \
	--pooling cls \
	--seed "${SEED}"

echo "=== $(date) DONE ${ARM} ==="
