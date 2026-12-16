#!/bin/bash
#SBATCH --job-name=rnc-smoke
#SBATCH -t 0:50:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64000
#SBATCH --gpus=h100:1
#SBATCH --partition=gpu-h100
#SBATCH -A energybio-eng
#SBATCH --array=1-3
#SBATCH --output=logs/rncsmoke%a-%A.out
#
# 2 epochs of the generated RnC trainer, one arm per encoder family, covering
# both conda envs. Checks the things that can only fail at runtime:
#
#   * RNC_INIT actually redirects the encoder (both patched call sites)
#   * AutoModelForMaskedLM(labels=...) returns a usable .loss for each family —
#     the RnC objective adds an MLM term, and ESM-C is the doubtful one
#   * the pooler and RnC loss run on each family's hidden states
#   * the probe fires, scores VALIDATION, and writes best_checkpoint/
#
# Writes to runs_smoke/, never runs/, so a 2-epoch result cannot satisfy the real
# sweep's results.json skip check.

set -uo pipefail

SWEEP_DIR="/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps"
BASE="${SWEEP_DIR}/rnc_multi"
ENC="${SWEEP_DIR}/encoder_baselines"
DB="/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping"
CONDA_SH="/scratch/zt1/project/energybio/user/kinjal14/miniforge3/etc/profile.d/conda.sh"

cd "$BASE"
mkdir -p logs runs_smoke

case "${SLURM_ARRAY_TASK_ID}" in
  1) ARM="esm2_650m";        ENV_NAME="regression_updated"; INIT="${ENC}/models/esm2_t33_650M" ;;
  2) ARM="esmc_600m";        ENV_NAME="regression_updated"; INIT="/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/regression_gdl/esm-AxP-GDL/models/esmc_contrastive/ESMplusplus_large" ;;
  3) ARM="esmc_biohub_600m"; ENV_NAME="ESMC_BioHub";        INIT="${ENC}/models/esmc_biohub_600m" ;;
  *) echo "bad array id"; exit 1 ;;
esac

OUT_DIR="${BASE}/runs_smoke/${ARM}"

# shellcheck disable=SC1090
source "$CONDA_SH"
conda activate "$ENV_NAME"

export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export NUMEXPR_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1

export RNC_INIT="${INIT}"
export MIC_CSV="${DB}/mic_pipeline/out/Ecoli_MIC_censored.csv"
export MIC_LOGS_DIR="${OUT_DIR}/mic_data_logs"

echo "=== $(date) RNC SMOKE ${ARM} (${ENV_NAME}) ==="
echo "    encoder=${INIT}"

python3 "${BASE}/rnc_sweep_entry.py" \
	--output_dir "${OUT_DIR}" \
	--num_train_epochs 2 \
	--per_device_train_batch_size 64 \
	--learning_rate 1e-4 \
	--mlm_weight 0.3 \
	--rnc_temperature 1.0 \
	--max_seq_length 60 \
	--pooler_type cls \
	--do_train \
	--fp16 \
	< /dev/null
status=$?

echo "=== $(date) RNC SMOKE ${ARM} exit=${status} ==="
exit $status
