#!/bin/bash
#SBATCH --job-name=e2e-all
#SBATCH -t 3:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96000
#SBATCH --gpus=h100:1
#SBATCH --partition=gpu-h100
#SBATCH -A energybio-eng
#SBATCH --array=1-27%9
#SBATCH --output=logs/e2e_%a-%A.out
#
# End-to-end finetuning, whole trunk unfrozen. Censored only, 50 epochs, 3 seeds.
#
#   9 arms (arms.tsv) x 1 dataset x 3 seeds = 27 tasks
#
# The frozen-probe counterpart is run_baselines_v2.sh; this is the same arms and
# the same head with requires_grad left on, so the pair answers "does letting the
# trunk move change the encoder ranking, or just lift everything".
#
# Hyperparameters are inherited from finetune_e2e_mse.py (encoder_lr 1e-5,
# head_lr 1e-3, AdamW wd 0.01, 10% linear warmup, grad clip 1.0, batch 32,
# max_len 60, bf16) so the ESM++ arms remain comparable to the published
# ablation. Nothing was retuned for this run.
#
# Same two-env split and same h100 pin as the frozen matrix, for the same
# reasons — see arms.tsv and run_baselines_v2.sh. esm2_650m_bh is again the
# env control.
#
# Resources vs the frozen run: e2e backprops through the trunk and keeps a CPU
# copy of the best-val state_dict (~2.6 GB for ESM2-650M), hence 96 GB and a 3 h
# walltime. %9 rather than %12 because each task now holds a GPU for tens of
# minutes instead of ~2.5.

set -euo pipefail

BASE="/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/encoder_baselines"
DB="/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping"
CONDA_SH="/scratch/zt1/project/energybio/user/kinjal14/miniforge3/etc/profile.d/conda.sh"
MIC_CSV="${DB}/mic_pipeline/out/Ecoli_MIC_censored.csv"

cd "$BASE"

SEEDS=(42 43 44)
mapfile -t ARM_ROWS < <(grep -vE '^\s*(#|$)' arms.tsv)
N_ARMS=${#ARM_ROWS[@]}
N_SEEDS=${#SEEDS[@]}
N_TOTAL=$((N_ARMS * N_SEEDS))

if [ "${SLURM_ARRAY_TASK_ID}" -lt 1 ] || [ "${SLURM_ARRAY_TASK_ID}" -gt "${N_TOTAL}" ]; then
    echo "array id ${SLURM_ARRAY_TASK_ID} outside 1-${N_TOTAL} (${N_ARMS} arms x ${N_SEEDS} seeds)"
    echo "the #SBATCH --array line is out of step with arms.tsv"
    exit 1
fi

IDX=$((SLURM_ARRAY_TASK_ID - 1))
SEED=${SEEDS[$((IDX % N_SEEDS))]}
IDX=$((IDX / N_SEEDS))
read -r ARM ENV_NAME INIT <<<"${ARM_ROWS[$IDX]}"

case "$INIT" in
    /*) ;;
    *) INIT="${BASE}/${INIT}" ;;
esac

OUT="${BASE}/runs_e2e/censored/${ARM}_s${SEED}"

if [ -f "${OUT}/results.json" ]; then
    echo "[skip] ${ARM}_s${SEED} already has results.json"
    exit 0
fi
if [ ! -d "$INIT" ]; then echo "[fail] init dir missing: ${INIT}"; exit 1; fi
if [ ! -f "$MIC_CSV" ]; then echo "[fail] dataset missing: ${MIC_CSV}"; exit 1; fi

# shellcheck disable=SC1090
source "$CONDA_SH"
conda activate "$ENV_NAME"

export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export NUMEXPR_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1

echo "=== $(date) START e2e ${ARM} seed=${SEED} env=${ENV_NAME} ==="
python3 -c "import transformers, torch; print(f'    transformers={transformers.__version__} torch={torch.__version__}')"

python3 "${BASE}/finetune_e2e_all.py" \
	--arm "${ARM}" \
	--init "${INIT}" \
	--mic_csv "${MIC_CSV}" \
	--mic_logs_dir "${OUT}/mic_data_logs" \
	--output_dir "${OUT}" \
	--num_train_epochs 50 \
	--per_device_train_batch_size 32 \
	--encoder_lr 1e-5 \
	--head_lr 1e-3 \
	--weight_decay 0.01 \
	--warmup_ratio 0.1 \
	--max_grad_norm 1.0 \
	--max_seq_length 60 \
	--pooling cls \
	--seed "${SEED}"

echo "=== $(date) DONE e2e ${ARM} seed=${SEED} ==="
