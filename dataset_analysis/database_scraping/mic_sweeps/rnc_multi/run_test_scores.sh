#!/bin/bash
#SBATCH --job-name=rnc-test
#SBATCH -t 1:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64000
#SBATCH --gpus=h100:1
#SBATCH --partition=gpu-h100
#SBATCH -A energybio-eng
#SBATCH --array=1-13%4
#SBATCH --output=logs_test/test_%a-%A.out

# Score the TEST partition for RnC sweep checkpoints, exactly once each.
#
# This reuses encoder_baselines/frozen_probe.py rather than re-implementing the
# probe, so these numbers are directly comparable to the stock frozen-encoder
# baseline table in that directory's README (esm2_8m 0.5130, esm2_35m 0.5309,
# esm2_150m 0.5266 on censored). Same head architecture, same partitioning, same
# AdamW/300-epoch head, same max_length=60 -- the ONLY difference is that --init
# points at an RnC-finetuned encoder instead of a stock one.
#
# Protocol (enforced by frozen_probe.py, not by this script): the head trains on
# train, the lowest-val-MSE epoch is restored, and test is scored once at the end.
# No best-by-test figure is written anywhere.
#
# The array size must match the manifest line count. Regenerate and resubmit:
#     python3 make_test_manifest.py
#     sed -i "s/^#SBATCH --array=.*/#SBATCH --array=1-$(wc -l < test_manifest.tsv)%4/" run_test_scores.sh
#     sbatch run_test_scores.sh

set -euo pipefail

BASE="/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps"
RNC="${BASE}/rnc_multi"
ENC="${BASE}/encoder_baselines"
DB="/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping"
MIC_CSV="${DB}/mic_pipeline/out/Ecoli_MIC_censored.csv"
CONDA_SH="/scratch/zt1/project/energybio/user/kinjal14/miniforge3/etc/profile.d/conda.sh"
MANIFEST="${RNC}/test_manifest.tsv"

mkdir -p "${RNC}/logs_test"

if [ ! -f "$MANIFEST" ]; then
    echo "[fail] no manifest: $MANIFEST (run make_test_manifest.py)"
    exit 1
fi

N_TOTAL=$(wc -l < "$MANIFEST")
if [ "${SLURM_ARRAY_TASK_ID}" -gt "${N_TOTAL}" ]; then
    echo "[fail] task ${SLURM_ARRAY_TASK_ID} > manifest lines ${N_TOTAL}"
    echo "the --array line is out of step with test_manifest.tsv; regenerate both"
    exit 1
fi

IFS=$'\t' read -r ARM TAG ENV_NAME CKPT VAL_R2 \
    < <(sed -n "${SLURM_ARRAY_TASK_ID}p" "$MANIFEST")

OUT_DIR="${RNC}/test_scores/${ARM}/${TAG}"
mkdir -p "$OUT_DIR"

echo "=== $(date) TEST ${ARM}/${TAG} (env=${ENV_NAME}) ==="
echo "    checkpoint : ${CKPT}"
echo "    val R2     : ${VAL_R2}   <- for reference only, not used for selection"

source "$CONDA_SH"
conda activate "$ENV_NAME"

python3 "${ENC}/frozen_probe.py" \
    --init "$CKPT" \
    --arm "rnc_${ARM}_${TAG}" \
    --output_dir "$OUT_DIR" \
    --mic_csv "$MIC_CSV" \
    --seed 42

echo "=== $(date) TEST DONE ${ARM}/${TAG} exit=$? ==="
