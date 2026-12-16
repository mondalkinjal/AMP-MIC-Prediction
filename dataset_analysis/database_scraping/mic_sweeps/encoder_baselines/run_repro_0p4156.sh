#!/bin/bash
#SBATCH --job-name=repro-4156
#SBATCH -t 0:20:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64000
#SBATCH --gpus=a100:1
#SBATCH --partition=gpu
#SBATCH -A energybio-eng
#SBATCH --array=1-3
#SBATCH --output=logs/repro%a-%A.out
#
# Why the stock ESM-C 600M frozen probe scores 0.5051 in this arm but 0.4156 as
# the sweep's own "PRE-TRAINING BASELINE".
#
# Same encoder, same censored dataset, same splits (8320/1047/1048), same
# DNNRegressor [256,64]/dropout 0.3, same CLS pooling, same val-selected head.
# The probe setups differ in exactly three knobs, so this walks from ours to
# theirs one knob at a time:
#
#   1 repro_optim   Adam + wd 5e-4 + 499 epochs   (their head optimization)
#   2 repro_notrunc our optimizer, no 60-token truncation (their tokenization)
#   3 repro_full    both — a full replication of cse/trainers_rank_n_contrast.py
#
# If arm 3 lands near 0.4156 the gap is explained by probe setup. If it stays
# near 0.5051 the difference is in their embedding extraction and 0.4156 should
# not be quoted as the stock-encoder baseline.
#
# max_seq_length 1024 stands in for "no truncation": their tokenizer call passes
# truncation=True with no max_length, and the longest censored sequence is far
# under 1024, so nothing is cut either way.

set -euo pipefail

BASE="/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/encoder_baselines"
DB="/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping"
MIC_CSV="${DB}/mic_pipeline/out/Ecoli_MIC_censored.csv"
ESMC_DIR="/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/regression_gdl/esm-AxP-GDL/models/esmc_contrastive"
INIT="${ESMC_DIR}/ESMplusplus_large"

cd "$BASE"

source "/scratch/zt1/project/energybio/user/kinjal14/miniforge3/etc/profile.d/conda.sh"
conda activate regression_updated

export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export NUMEXPR_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1

# Defaults = this arm's settings; each case overrides only what it is testing.
OPT="adamw"; WD="0.01"; EPOCHS="300"; MAXLEN="60"

case "${SLURM_ARRAY_TASK_ID}" in
  1) ARM="repro_optim";   OPT="adam"; WD="5e-4"; EPOCHS="499" ;;
  2) ARM="repro_notrunc"; MAXLEN="1024" ;;
  3) ARM="repro_full";    OPT="adam"; WD="5e-4"; EPOCHS="499"; MAXLEN="1024" ;;
  *) echo "bad array id ${SLURM_ARRAY_TASK_ID}"; exit 1 ;;
esac

OUT="${BASE}/runs_repro/${ARM}"
if [ -f "${OUT}/results.json" ]; then
    echo "[skip] ${ARM} already has results.json"
    exit 0
fi

echo "=== $(date) START ${ARM} | opt=${OPT} wd=${WD} epochs=${EPOCHS} maxlen=${MAXLEN} ==="

python3 "${BASE}/frozen_probe.py" \
	--arm "${ARM}" \
	--init "${INIT}" \
	--mic_csv "${MIC_CSV}" \
	--mic_logs_dir "${BASE}/mic_data_logs" \
	--output_dir "${OUT}" \
	--num_train_epochs "${EPOCHS}" \
	--per_device_train_batch_size 32 \
	--head_lr 1e-3 \
	--weight_decay "${WD}" \
	--optimizer "${OPT}" \
	--max_seq_length "${MAXLEN}" \
	--pooling cls \
	--seed 42

echo "=== $(date) DONE ${ARM} ==="
