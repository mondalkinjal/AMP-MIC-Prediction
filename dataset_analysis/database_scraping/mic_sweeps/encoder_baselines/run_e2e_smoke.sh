#!/bin/bash
#SBATCH --job-name=e2e-smoke
#SBATCH -t 0:40:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96000
#SBATCH --gpus=h100:1
#SBATCH --partition=gpu-h100
#SBATCH -A energybio-eng
#SBATCH --array=1-3
#SBATCH --output=logs/e2esmoke%a-%A.out
#
# 2 epochs of finetune_e2e_all.py on one arm per encoder FAMILY, one per conda
# env where relevant. Checks the things that only break with the trunk trainable:
# gradients actually reaching the encoder, the family dispatch surviving a
# backward pass, memory headroom at batch 32, and the ESM-C branch under 4.57.6.
#
#   1 esm2_650m        regression_updated   ESM2, largest
#   2 esmc_600m        regression_updated   ESM++ (trust_remote_code)
#   3 esmc_biohub_600m ESMC_BioHub          native transformers ESM-C
#
# Writes to runs_e2e_smoke/, never runs_e2e/, so a 2-epoch result can never be
# mistaken for a real cell or satisfy the real array's skip check.

set -uo pipefail

BASE="/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/encoder_baselines"
DB="/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping"
CONDA_SH="/scratch/zt1/project/energybio/user/kinjal14/miniforge3/etc/profile.d/conda.sh"
MIC_CSV="${DB}/mic_pipeline/out/Ecoli_MIC_censored.csv"

cd "$BASE"

case "${SLURM_ARRAY_TASK_ID}" in
  1) ARM="esm2_650m";        ENV_NAME="regression_updated"; INIT="${BASE}/models/esm2_t33_650M" ;;
  2) ARM="esmc_600m";        ENV_NAME="regression_updated"; INIT="/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/regression_gdl/esm-AxP-GDL/models/esmc_contrastive/ESMplusplus_large" ;;
  3) ARM="esmc_biohub_600m"; ENV_NAME="ESMC_BioHub";        INIT="${BASE}/models/esmc_biohub_600m" ;;
  *) echo "bad array id"; exit 1 ;;
esac

OUT="${BASE}/runs_e2e_smoke/${ARM}"

# shellcheck disable=SC1090
source "$CONDA_SH"
conda activate "$ENV_NAME"

export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1

echo "=== $(date) SMOKE ${ARM} (${ENV_NAME}) ==="

python3 "${BASE}/finetune_e2e_all.py" \
	--arm "${ARM}" \
	--init "${INIT}" \
	--mic_csv "${MIC_CSV}" \
	--mic_logs_dir "${OUT}/mic_data_logs" \
	--output_dir "${OUT}" \
	--num_train_epochs 2 \
	--per_device_train_batch_size 32 \
	--max_seq_length 60 \
	--pooling cls \
	--seed 42
status=$?

echo "=== $(date) SMOKE ${ARM} exit=${status} ==="
exit $status
