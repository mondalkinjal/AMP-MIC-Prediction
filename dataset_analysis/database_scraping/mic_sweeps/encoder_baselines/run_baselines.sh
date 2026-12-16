#!/bin/bash
#SBATCH --job-name=enc-baseline
#SBATCH -t 2:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64000
#SBATCH --gpus=a100:1
#SBATCH --partition=gpu
#SBATCH -A energybio-eng
#SBATCH --array=1-6
#SBATCH --output=logs/baseline%a-%A.out
#
# Frozen-encoder MLP baselines on the CENSORED MIC dataset.
#
# One array task per pretrained encoder. Every arm is stock weights + the same
# DNNRegressor head, same head LR, same epochs, same seed, same pooling — so the
# only variable across the sweep is the encoder (family and parameter count).
#
#   1-4  ESM2 at 8M / 35M / 150M / 650M
#   5    ESM-C 300M  (ESM++ small)
#   6    ESM-C 600M  (ESM++ large) — the anchor. Same encoder the contrastive
#        sweep started from, run through THIS harness so the whole curve is
#        produced by one code path rather than compared across scripts.
#
#   sbatch run_baselines.sh              # all arms
#   sbatch --array=4 run_baselines.sh    # just ESM2-650M
#
# Resumable: an arm whose runs/<arm>/results.json exists exits immediately.

set -euo pipefail

BASE="/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/encoder_baselines"
DB="/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping"
MIC_CSV="${DB}/mic_pipeline/out/Ecoli_MIC_censored.csv"
ESMC_DIR="/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/regression_gdl/esm-AxP-GDL/models/esmc_contrastive"

cd "$BASE"

source "/scratch/zt1/project/energybio/user/kinjal14/miniforge3/etc/profile.d/conda.sh"
conda activate regression_updated

# These libs otherwise spawn ~1 thread per core (~128 here), which blows past
# the per-user process limit and makes forks fail. Compute is on the GPU anyway.
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export NUMEXPR_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
# Compute nodes have no outbound network; every encoder was fetched to models/
# by download_encoders.py, so any hub lookup here is a bug, not a fallback.
export HF_HUB_OFFLINE=1

EPOCHS="${EPOCHS:-300}"
POOLING="${POOLING:-cls}"
SEED="${SEED:-42}"

case "${SLURM_ARRAY_TASK_ID}" in
  1) ARM="esm2_8m";    INIT="${BASE}/models/esm2_t6_8M"        ;;
  2) ARM="esm2_35m";   INIT="${BASE}/models/esm2_t12_35M"      ;;
  3) ARM="esm2_150m";  INIT="${BASE}/models/esm2_t30_150M"     ;;
  4) ARM="esm2_650m";  INIT="${BASE}/models/esm2_t33_650M"     ;;
  5) ARM="esmc_300m";  INIT="${BASE}/models/esmplusplus_small" ;;
  6) ARM="esmc_600m";  INIT="${ESMC_DIR}/ESMplusplus_large"    ;;
  *) echo "bad array id ${SLURM_ARRAY_TASK_ID}"; exit 1 ;;
esac

OUT="${BASE}/runs/${ARM}"
if [ -f "${OUT}/results.json" ]; then
    echo "[skip] ${ARM} already has results.json"
    exit 0
fi

echo "=== $(date) START ${ARM} (pooling=${POOLING}, ${EPOCHS} epochs) ==="

python3 "${BASE}/frozen_probe.py" \
	--arm "${ARM}" \
	--init "${INIT}" \
	--mic_csv "${MIC_CSV}" \
	--mic_logs_dir "${BASE}/mic_data_logs" \
	--output_dir "${OUT}" \
	--num_train_epochs "${EPOCHS}" \
	--per_device_train_batch_size 32 \
	--head_lr 1e-3 \
	--max_seq_length 60 \
	--pooling "${POOLING}" \
	--seed "${SEED}"

echo "=== $(date) DONE ${ARM} ==="
