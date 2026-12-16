#!/bin/bash
#SBATCH --job-name=sweep-uncens
#SBATCH --account=energybio-eng
#SBATCH -t 32:00:00
#SBATCH -n 1
#SBATCH --mem=50000
#SBATCH --gpus=h100:1
#SBATCH --partition=gpu
#SBATCH --output=uncensored/logs/sweep_%j.out
#
# SERIAL sweep over the UNCENSORED dataset (7,222 sequences).
# Every config runs one after another inside a single GPU allocation
# (no SLURM array). Submitted independently of the censored sweep -- the two
# jobs run in parallel on separate GPUs.
#
#   sbatch run_sweep_uncensored.sh
#
# Resumable: a config whose runs/<tag>/results.json exists is skipped, so
# re-submitting after a timeout continues where it stopped.

set -uo pipefail   # NOT -e: one failing config must not abort the sweep

SWEEP_DIR="/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps"
MIC_CSV="/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_pipeline/out/Ecoli_MIC_uncensored.csv"
OUT_ROOT="$SWEEP_DIR/uncensored"

cd "$SWEEP_DIR"
mkdir -p "$OUT_ROOT/runs" "$OUT_ROOT/logs"

CONFIG_FILE="$SWEEP_DIR/sweep_configs.tsv"
EPOCHS="${EPOCHS:-30}"
BATCH="${BATCH:-64}"

source "/scratch/zt1/project/energybio/user/kinjal14/miniforge3/etc/profile.d/conda.sh"
conda activate regression_updated

# These libs otherwise spawn ~1 thread per core (~128 here), which blows past
# the per-user process limit (RLIMIT_NPROC=256) and makes forks fail. Compute
# is on the GPU anyway.
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export NUMEXPR_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false

echo "=== UNCENSORED sweep start $(date) ==="
echo "    dataset : ${MIC_CSV}"
echo "    rows    : $(( $(wc -l < "$MIC_CSV") - 1 ))"
echo "    configs : $(( $(wc -l < "$CONFIG_FILE") - 1 ))"
echo "    epochs=${EPOCHS} batch=${BATCH}"

n_done=0; n_skip=0; n_fail=0
while IFS=$'\t' read -r MLM_WEIGHT RNC_TEMP LR; do
    [ -z "${MLM_WEIGHT:-}" ] && continue

    RUN_TAG="mlm${MLM_WEIGHT}_t${RNC_TEMP}_lr${LR}"
    OUT_DIR="$OUT_ROOT/runs/${RUN_TAG}"
    RUN_LOG="$OUT_ROOT/logs/${RUN_TAG}.out"

    if [ -f "${OUT_DIR}/results.json" ]; then
        echo "[skip] ${RUN_TAG}"
        n_skip=$((n_skip + 1)); continue
    fi

    echo "--- $(date) START uncensored/${RUN_TAG}"
    if MIC_CSV="$MIC_CSV" MIC_LOGS_DIR="$OUT_ROOT/mic_data_logs" \
       python3 "$SWEEP_DIR/sweep_entry.py" \
            --output_dir "${OUT_DIR}" \
            --num_train_epochs "${EPOCHS}" \
            --per_device_train_batch_size "${BATCH}" \
            --learning_rate "${LR}" \
            --mlm_weight "${MLM_WEIGHT}" \
            --rnc_temperature "${RNC_TEMP}" \
            --max_seq_length 60 \
            --pooler_type cls \
            --do_train \
            --fp16 \
            < /dev/null > "${RUN_LOG}" 2>&1; then
        echo "--- $(date) DONE   ${RUN_TAG}"
        n_done=$((n_done + 1))
    else
        echo "--- $(date) FAILED ${RUN_TAG} (see ${RUN_LOG})"
        n_fail=$((n_fail + 1))
    fi
done < <(tail -n +2 "$CONFIG_FILE")

echo "=== UNCENSORED sweep done $(date) | ran=${n_done} skipped=${n_skip} failed=${n_fail} ==="
