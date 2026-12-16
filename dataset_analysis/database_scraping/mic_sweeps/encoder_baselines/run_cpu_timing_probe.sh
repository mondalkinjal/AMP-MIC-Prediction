#!/bin/bash
#SBATCH --job-name=cputime
#SBATCH -t 2:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64000
#SBATCH --partition=standard
#SBATCH -A energybio-eng
#SBATCH --array=1-2
#SBATCH --output=logs/cputime%a-%A.out
#
# How long does one frozen-probe task take with no GPU?
#
# The GPU partitions are saturated (every a100/h100 allocated, ~179 pending vs 61
# running), while `standard` has hundreds of free CPU nodes. Embeddings are cached
# here, so the trunk runs over the dataset exactly once and the 300 head epochs
# train on a fixed matrix — which makes CPU far less hopeless than it sounds. This
# times the two heaviest arms to find out.
#
# Writes to runs_cputiming/, NOT runs_v2/, so it cannot satisfy the real array's
# results.json skip check and contaminate the matrix. These numbers are for
# timing only: with no CUDA, frozen_probe.py sets amp_dtype=None and runs the
# trunk in fp32 rather than bf16 autocast, so the scores are NOT interchangeable
# with the GPU arms.

set -euo pipefail

BASE="/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/encoder_baselines"
DB="/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping"
CONDA_SH="/scratch/zt1/project/energybio/user/kinjal14/miniforge3/etc/profile.d/conda.sh"
MIC_CSV="${DB}/mic_pipeline/out/Ecoli_MIC_censored.csv"

cd "$BASE"

case "${SLURM_ARRAY_TASK_ID}" in
  1) ARM="esm2_650m";        ENV_NAME="regression_updated"; INIT="${BASE}/models/esm2_t33_650M" ;;
  2) ARM="esmc_biohub_600m"; ENV_NAME="ESMC_BioHub";        INIT="${BASE}/models/esmc_biohub_600m" ;;
  *) echo "bad array id"; exit 1 ;;
esac

OUT="${BASE}/runs_cputiming/${ARM}"
[ -f "${OUT}/results.json" ] && { echo "[skip] ${ARM}"; exit 0; }

# shellcheck disable=SC1090
source "$CONDA_SH"
conda activate "$ENV_NAME"

export OMP_NUM_THREADS=16
export OPENBLAS_NUM_THREADS=16
export MKL_NUM_THREADS=16
export NUMEXPR_NUM_THREADS=16
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=""

echo "=== $(date) START cpu-timing ${ARM} (env=${ENV_NAME}) ==="

python3 "${BASE}/frozen_probe.py" \
	--arm "${ARM}" \
	--init "${INIT}" \
	--mic_csv "${MIC_CSV}" \
	--mic_logs_dir "${OUT}/mic_data_logs" \
	--output_dir "${OUT}" \
	--num_train_epochs 300 \
	--per_device_train_batch_size 32 \
	--head_lr 1e-3 \
	--weight_decay 0.01 \
	--optimizer adamw \
	--max_seq_length 60 \
	--pooling cls \
	--seed 42

echo "=== $(date) DONE cpu-timing ${ARM} ==="
