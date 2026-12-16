#!/bin/bash
# Two-stage chain closing the test-selection leak in the rnc_mlm e2e arm.
#
#   stage 1  re-run the winning contrastive config (mlm0.3/t1.0/lr1e-4) and keep
#            the VAL-selected encoder (expected epoch 25) instead of the
#            test-selected one (epoch 15) the sweep left on disk.
#   stage 2  full end-to-end MSE finetuning from that encoder -> arm
#            rnc_mlm_valsel, directly comparable to the existing baseline arm.
#
# Stage 2 runs only if stage 1 succeeds (afterok).
#
#   ./run_valsel_chain.sh

set -euo pipefail

DB="/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping"
ESMC="/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/regression_gdl/esm-AxP-GDL/models/esmc_contrastive"
SWEEP_DIR="${DB}/mic_sweeps"
MIC_CSV="${DB}/mic_pipeline/out/Ecoli_MIC_censored.csv"
OUT_DIR="${SWEEP_DIR}/censored/valsel/mlm0.3_t1.0_lr0.0001"

mkdir -p "${OUT_DIR}" "${SWEEP_DIR}/censored/valsel/logs" "${ESMC}/ablation_e2e_censored/logs"

# ---------------------------------------------------------------- stage 1 ----
STAGE1=$(sbatch --parsable <<EOF
#!/bin/bash
#SBATCH --job-name=valsel-ckpt
#SBATCH -A energybio-eng
#SBATCH -t 6:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64000
#SBATCH --gpus=h100:1
#SBATCH --partition=gpu
#SBATCH --output=${SWEEP_DIR}/censored/valsel/logs/stage1-%j.out
set -euo pipefail
source "/scratch/zt1/project/energybio/user/kinjal14/miniforge3/etc/profile.d/conda.sh"
conda activate regression_updated
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false

# Hyperparameters identical to the sweep run being reproduced
# (mic_sweeps/censored/best_config.json), so the training trajectory — and hence
# which epoch wins on validation — matches.
MIC_CSV="${MIC_CSV}" MIC_LOGS_DIR="${SWEEP_DIR}/censored/mic_data_logs" \
python3 "${SWEEP_DIR}/valsel_entry.py" \
    --output_dir "${OUT_DIR}" \
    --num_train_epochs 30 \
    --per_device_train_batch_size 64 \
    --learning_rate 1e-4 \
    --mlm_weight 0.3 \
    --rnc_temperature 1.0 \
    --max_seq_length 60 \
    --pooler_type cls \
    --do_train \
    --fp16
EOF
)
echo "stage 1 (val-selected checkpoint) : ${STAGE1}"

# ---------------------------------------------------------------- stage 2 ----
STAGE2=$(sbatch --parsable --dependency=afterok:${STAGE1} <<EOF
#!/bin/bash
#SBATCH --job-name=e2e-valsel
#SBATCH -A energybio-eng
#SBATCH -t 8:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64000
#SBATCH --gpus=h100:1
#SBATCH --partition=gpu
#SBATCH --output=${ESMC}/ablation_e2e_censored/logs/valsel-e2e-%j.out
set -euo pipefail
source "/scratch/zt1/project/energybio/user/kinjal14/miniforge3/etc/profile.d/conda.sh"
conda activate regression_updated
cd "${ESMC}"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false

echo "--- val-selected checkpoint that stage 1 kept ---"
cat "${OUT_DIR}/best_checkpoint/best_metrics.json"

# Identical to the rnc_mlm arm in run_ablation_e2e_censored.sh except --init.
python3 finetune_e2e_mse.py \
    --arm rnc_mlm_valsel \
    --init "${OUT_DIR}/best_checkpoint" \
    --mic_csv "${MIC_CSV}" \
    --mic_logs_dir "ablation_e2e_censored/mic_data_logs" \
    --output_dir "ablation_e2e_censored/rnc_mlm_valsel" \
    --num_train_epochs 50 \
    --per_device_train_batch_size 32 \
    --encoder_lr 1e-5 \
    --head_lr 1e-3 \
    --warmup_ratio 0.1 \
    --max_seq_length 60 \
    --seed 42
EOF
)
echo "stage 2 (e2e finetune, afterok)   : ${STAGE2}"
