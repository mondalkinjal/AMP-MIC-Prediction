#!/bin/bash
#SBATCH --job-name=bh300-sae-hp
#SBATCH --account=energybio-eng
#SBATCH -t 04:00:00
#SBATCH -n 1
#SBATCH --mem=48000
#SBATCH --gpus=h100:1
#SBATCH --partition=gpu
#SBATCH --output=/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/biohub300_sae/logs/hp_%A_%a.out
#
# Stage 1a -- the SAE hyperparameter sweep, one array task per grid cell.
#
# Submit with the grid and its length:
#   n=$(python3 make_hp_grid.py --stage 1)
#   sbatch --array=1-${n}%6 --export=ALL,GRID=hp_sweep/configs_stage1.tsv,STAGE=stage1 run_hp_sweep.sh
#
# h100 is pinned, not merely requested: encoder_baselines/README.md measured a
# ~0.031 test-R2 swing from device alone at fixed seed, which is larger than
# most of the differences this grid is trying to resolve. Every cell must run
# on the same silicon or the comparison is between GPUs.
#
# Each task trains one SAE on the stage-0 activation cache -- no encoder, no
# tokenizer, no ESM forward passes -- and writes metrics.json next to the SAE
# weights. A cell whose metrics.json already exists is skipped, so a partially
# completed array can simply be resubmitted.

set -o pipefail
source /scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/biohub300_sae/env.sh regression
set -u

cd "$SAE_DIR"

: "${GRID:?set GRID=<configs tsv>}"
: "${STAGE:?set STAGE=<stage1|stage2>}"

line=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$GRID")
[ -z "$line" ] && { echo "no config at row ${SLURM_ARRAY_TASK_ID}"; exit 1; }
IFS=$'\t' read -r tag expansion l0c lr bw th <<< "$line"

out="${HP_DIR}/${STAGE}/${tag}"

# Skip before Python starts, not after. sae_train_cached.py also guards on
# metrics.json, but only once it is running -- and importing torch/transformers/
# sae_lens off this filesystem costs 2-5 minutes cold. On a resubmitted array
# (the retry path in 01_stage2_and_select.sh) almost every cell is already done,
# so paying that import just to print "skipping" wastes most of the array.
if [ -f "${HP_DIR}/${STAGE}/${tag}/metrics.json" ]; then
    echo "=== hp cell ${SLURM_ARRAY_TASK_ID}: ${tag} already complete -- skipping ==="
    exit 0
fi

echo "=== hp cell ${SLURM_ARRAY_TASK_ID}: ${tag}  start $(date) ==="
echo "    expansion=${expansion} l0_coefficient=${l0c} lr=${lr} bandwidth=${bw} init_threshold=${th} steps=${STEPS:-30000}"
echo "    cache=${ACT_CACHE}"
echo "    out=${out}"

# sae_train_cached.py moved into archive_superseded_code/ with this driver;
# that directory holds the ONLY copy, so resolve it beside this script rather
# than at $SAE_DIR (where it no longer is).
python3 "${SAE_DIR}/archive_superseded_code/sae_train_cached.py" \
    --cache "$ACT_CACHE" \
    --output-path "$out" \
    --expansion-factor "$expansion" \
    --l0-coefficient "$l0c" \
    --lr "$lr" \
    --jumprelu-bandwidth "$bw" \
    --jumprelu-init-threshold "$th" \
    --total-training-steps "${STEPS:-30000}" \
    --tag "$tag"
rc=$?

echo "=== hp cell ${SLURM_ARRAY_TASK_ID}: ${tag}  done $(date) rc=${rc} ==="
exit $rc
