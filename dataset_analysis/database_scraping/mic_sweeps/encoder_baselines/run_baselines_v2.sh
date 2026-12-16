#!/bin/bash
#SBATCH --job-name=enc-bl2
#SBATCH -t 0:30:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64000
#SBATCH --gpus=h100:1
#SBATCH --partition=gpu-h100
#SBATCH -A energybio-eng
#SBATCH --array=1-54%12
#SBATCH --output=logs/bl2_%a-%A.out
#
# Frozen CLS embedding + MLP head, every encoder x {censored, uncensored} x 3 seeds.
#
# Supersedes run_baselines.sh, which was one seed on censored only. Nothing here
# changes the head: it is the same AdamW wd 0.01 / 300 epochs / val-selected
# configuration those arms already used, so the censored seed-42 cells should
# reproduce runs/ exactly. That reproduction is the point — it is the control
# that says this runner and the old one agree.
#
# The matrix is built from arms.tsv rather than a case block, so preflight.py and
# this script read one list and cannot drift apart.
#
#   9 arms x 2 datasets x 3 seeds = 54 tasks, ~2.5 min each.
#
# Two envs, because native transformers ESM-C (model_type=esmc) exists in 4.57.6
# but not in the 5.3 that regression_updated pins. arms.tsv names the env per arm
# and this script activates it per task. esm2_650m_bh is the bridge control: the
# same ESM2-650M weights as esm2_650m, run in ESMC_BioHub instead. If the two
# agree, the biohub arms are comparable to the rest of the table; if they do not,
# the difference is the env and NOT the encoder, and must be reported that way.
#
# %12 caps concurrency so the array does not sit on the whole partition.
#
# ONE GPU type for all 54 tasks, and that type is h100. Three reasons, in order:
#
# 1. Device changes are not free. Measured on esm2_650m at fixed seed 42:
#    GPU bf16 (a100) test R2 0.5260 vs CPU fp32 0.4947, a 0.031 swing — 3x the
#    0.0097 seed sd and larger than the whole 8M-650M encoder spread (0.026).
#    a100-bf16 vs h100-bf16 is a far smaller change than that, but the lesson is
#    to hold the device fixed across the table rather than let tasks mix.
# 2. h100 is where capacity will actually appear. When this was submitted the gpu
#    partition had 22 of 29 nodes draining, and the draining set was almost all
#    a100: 5 non-draining h100 nodes against 1 a100. `--gpus=a100:1` restricted
#    the array to the single a100 node that would ever free up.
# 3. Not a bare `--gpus=1`: the site's submit filter rejects an untyped GPU
#    request outright, and the gpu partition also holds a v100 node — Volta has no
#    bf16, so a task landing there would fail or need --no_bf16, changing numerics.
#
# Consequence to report, not hide: these arms run on h100 while the older
# runs/ arms ran on a100, so the reproduction control is a near-match rather than
# bitwise. results.json records the GPU name, torch/transformers versions and
# conda env, and compare_v2.py grades that control accordingly.
#
# mic_logs_dir is per task, not shared: load_mic_data writes invalid_sequences.csv
# there, and 12 concurrent tasks pointed at one directory would interleave into a
# garbled file (and the two datasets would overwrite each other's). The returned
# dataframe is built in memory, so this is a log-hygiene fix, not a results fix.

set -euo pipefail

BASE="/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/encoder_baselines"
DB="/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping"
CONDA_SH="/scratch/zt1/project/energybio/user/kinjal14/miniforge3/etc/profile.d/conda.sh"

cd "$BASE"

SEEDS=(42 43 44)
DATASETS=(censored uncensored)

# arms.tsv, comments and blanks stripped, in file order.
mapfile -t ARM_ROWS < <(grep -vE '^\s*(#|$)' arms.tsv)

N_ARMS=${#ARM_ROWS[@]}
N_SEEDS=${#SEEDS[@]}
N_DATA=${#DATASETS[@]}
N_TOTAL=$((N_ARMS * N_DATA * N_SEEDS))

if [ "${SLURM_ARRAY_TASK_ID}" -lt 1 ] || [ "${SLURM_ARRAY_TASK_ID}" -gt "${N_TOTAL}" ]; then
    echo "array id ${SLURM_ARRAY_TASK_ID} outside 1-${N_TOTAL} (${N_ARMS} arms x ${N_DATA} datasets x ${N_SEEDS} seeds)"
    echo "the #SBATCH --array line is out of step with arms.tsv"
    exit 1
fi

# Decompose the task id: seed varies fastest, then dataset, then arm.
IDX=$((SLURM_ARRAY_TASK_ID - 1))
SEED=${SEEDS[$((IDX % N_SEEDS))]}
IDX=$((IDX / N_SEEDS))
DATASET=${DATASETS[$((IDX % N_DATA))]}
IDX=$((IDX / N_DATA))
read -r ARM ENV_NAME INIT <<<"${ARM_ROWS[$IDX]}"

# Relative init paths in arms.tsv resolve against this directory.
case "$INIT" in
    /*) ;;
    *) INIT="${BASE}/${INIT}" ;;
esac

MIC_CSV="${DB}/mic_pipeline/out/Ecoli_MIC_${DATASET}.csv"
OUT="${BASE}/runs_v2/${DATASET}/${ARM}_s${SEED}"

if [ -f "${OUT}/results.json" ]; then
    echo "[skip] ${DATASET}/${ARM}_s${SEED} already has results.json"
    exit 0
fi

if [ ! -d "$INIT" ]; then
    echo "[fail] init dir missing: ${INIT}"
    exit 1
fi
if [ ! -f "$MIC_CSV" ]; then
    echo "[fail] dataset missing: ${MIC_CSV}"
    exit 1
fi

# shellcheck disable=SC1090
source "$CONDA_SH"
conda activate "$ENV_NAME"

export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export NUMEXPR_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1

echo "=== $(date) START ${DATASET}/${ARM} seed=${SEED} ==="
echo "    env=${ENV_NAME} init=${INIT}"
python3 -c "import transformers, torch; print(f'    transformers={transformers.__version__} torch={torch.__version__}')"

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
	--seed "${SEED}"

echo "=== $(date) DONE ${DATASET}/${ARM} seed=${SEED} ==="
