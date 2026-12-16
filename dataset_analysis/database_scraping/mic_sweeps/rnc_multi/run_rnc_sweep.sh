#!/bin/bash
#SBATCH --job-name=rnc-sweep
#SBATCH -t 3:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64000
#SBATCH --gpus=h100:1
#SBATCH --partition=gpu-h100
#SBATCH -A energybio-eng
#SBATCH --array=1-288%9
#SBATCH --output=logs/rnc_%a-%A.out
#
# Rank-n-Contrast hyperparameter sweep across 8 encoders, censored MIC.
#
#   8 arms x 36 configs (mlm_weight x rnc_temperature x lr) = 288 tasks
#   one run per config, no seed repeats — the grid is the experiment
#
# esm2_650m_bh is excluded: it is the same ESM2-650M weights as esm2_650m in the
# other conda env, an env control for the frozen/e2e tables, and sweeping it
# would cost ~39 GPU-h to answer nothing new.
#
# ─────────────────────────────────────────────────────────────────────────────
# TWO STAGES PER CONFIG. Stage 1 trains; stage 2 scores test, exactly once.
#
#   stage 1  rnc_sweep_entry.py -> runs/<arm>/<tag>/results.json
#            Contrastive training. The in-training probe scores VALIDATION only;
#            the test split is never embedded here. best_checkpoint/ holds the
#            encoder restored to its best-val-loss epoch, and is written
#            unconditionally — including for configs that trained below the
#            stock pre-training baseline, which still need a test number.
#
#   stage 2  frozen_probe.py -> runs/<arm>/<tag>/test_score/results.json
#            Loads that checkpoint frozen, trains the DNN head on train,
#            restores the lowest-val-MSE epoch, and scores TEST once. Writes no
#            best-by-test figure.
#
# Stage 2 is encoder_baselines/frozen_probe.py invoked verbatim — the same
# script, head architecture, partitioning, AdamW/300-epoch head and
# max_length=60 that produced the stock frozen-encoder baseline table. The only
# difference is --init pointing at an RnC-finetuned encoder. So test R2 here is
# directly comparable to that table (esm2_8m 0.5130, esm2_35m 0.5309,
# esm2_150m 0.5266, esm2_650m 0.5260, esmc_300m 0.5222, esmc_600m 0.5051).
#
# SELECTION DISCIPLINE. Every per-config test number this writes is a report,
# never a selector. Choose the winning config per arm by VAL probe R2, then read
# that config's test score. Ranking the 288 by test R2 and taking the max is
# best-by-test selection and reintroduces exactly the inflation the deferred
# probe was patched to remove.
#
# NOT comparable to mic_sweeps/censored/: that sweep selected on test and used
# the old underfitting probe head (plain Adam, wd 5e-4, 499 epochs). This one
# uses AdamW wd 0.01 / 300 epochs. Both changes are deliberate.
#
# CHECKPOINTS ARE KEPT by default. Stage 2 needs the encoder, and once it has
# run the weights are only needed for downstream work (SAE / e2e probes). Full
# retention is ~380 GB dominated by the four 600m-class arms, against 517 TB
# free on /scratch/zt1 at last check. Set KEEP_CKPT=0 to delete each checkpoint
# after its test score is written, if that ever stops being true.
#
# Cost: ~176 GPU-h for stage 1, plus ~2-4 min per config for stage 2.
# Per-config stage-1 runtime scales with encoder size, ~8 min (esm2_8m) to
# ~65 min (esm2_650m); walltime is set for the worst case.
#
# RESUMABLE, per stage. A config whose test_score/results.json exists is skipped
# outright; one that has results.json but no test score runs stage 2 only. So a
# requeue after preemption never repeats finished work, and this can be
# resubmitted over a partially-complete runs/ tree.

set -uo pipefail

SWEEP_DIR="/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps"
BASE="${SWEEP_DIR}/rnc_multi"
ENC="${SWEEP_DIR}/encoder_baselines"
DB="/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping"
CONDA_SH="/scratch/zt1/project/energybio/user/kinjal14/miniforge3/etc/profile.d/conda.sh"
MIC_CSV="${DB}/mic_pipeline/out/Ecoli_MIC_censored.csv"
CONFIG_FILE="${SWEEP_DIR}/sweep_configs.tsv"

cd "$BASE"
mkdir -p logs runs

EPOCHS="${EPOCHS:-30}"
BATCH="${BATCH:-64}"
KEEP_CKPT="${KEEP_CKPT:-1}"

# Arms from the shared manifest, minus the env-control duplicate.
mapfile -t ARM_ROWS < <(grep -vE '^\s*(#|$)' "${ENC}/arms.tsv" | grep -v '^esm2_650m_bh')
mapfile -t CFG_ROWS < <(tail -n +2 "$CONFIG_FILE")

N_ARMS=${#ARM_ROWS[@]}
N_CFG=${#CFG_ROWS[@]}
N_TOTAL=$((N_ARMS * N_CFG))

if [ "${SLURM_ARRAY_TASK_ID}" -lt 1 ] || [ "${SLURM_ARRAY_TASK_ID}" -gt "${N_TOTAL}" ]; then
    echo "array id ${SLURM_ARRAY_TASK_ID} outside 1-${N_TOTAL} (${N_ARMS} arms x ${N_CFG} configs)"
    echo "the #SBATCH --array line is out of step with arms.tsv / sweep_configs.tsv"
    exit 1
fi

# config varies fastest, then arm
IDX=$((SLURM_ARRAY_TASK_ID - 1))
CFG_LINE="${CFG_ROWS[$((IDX % N_CFG))]}"
IDX=$((IDX / N_CFG))
read -r ARM ENV_NAME INIT <<<"${ARM_ROWS[$IDX]}"
IFS=$'\t' read -r MLM_WEIGHT RNC_TEMP LR <<<"${CFG_LINE}"

case "$INIT" in
    /*) ;;
    *) INIT="${ENC}/${INIT}" ;;
esac

RUN_TAG="mlm${MLM_WEIGHT}_t${RNC_TEMP}_lr${LR}"
OUT_DIR="${BASE}/runs/${ARM}/${RUN_TAG}"
CKPT="${OUT_DIR}/best_checkpoint"
TEST_DIR="${OUT_DIR}/test_score"

if [ -f "${TEST_DIR}/results.json" ]; then
    echo "[skip] ${ARM}/${RUN_TAG} already has a test score"
    exit 0
fi
if [ ! -d "$INIT" ]; then echo "[fail] init dir missing: ${INIT}"; exit 1; fi

# shellcheck disable=SC1090
source "$CONDA_SH"
conda activate "$ENV_NAME"

# These libs otherwise spawn ~1 thread per core (~128 here), blowing past
# RLIMIT_NPROC=256 and making forks fail. Compute is on the GPU anyway.
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export NUMEXPR_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1

export RNC_INIT="${INIT}"
export MIC_CSV="${MIC_CSV}"
export MIC_LOGS_DIR="${OUT_DIR}/mic_data_logs"

echo "=== $(date) START ${ARM}/${RUN_TAG} (env=${ENV_NAME}) ==="
echo "    encoder=${INIT}"
python3 -c "import transformers, torch; print(f'    transformers={transformers.__version__} torch={torch.__version__}')"

# ── stage 1: contrastive training (val-only probe) ───────────────────────────
#
# Retrain unless BOTH the metrics and the weights are present. results.json
# alone is not enough: an earlier prune_checkpoints.py run left 68 configs with
# val metrics but no encoder, and those cannot be test-scored as they stand.
# Requiring the checkpoint here makes the pipeline self-healing — a pruned
# config simply retrains on the next submit, overwriting its own results.json,
# so val and test always come from the same run rather than being stitched
# across two.
status=0
if [ -f "${OUT_DIR}/results.json" ] && [ -d "$CKPT" ]; then
    echo "--- stage 1 SKIPPED: results.json + checkpoint present ---"
else
    if [ -f "${OUT_DIR}/results.json" ] && [ ! -d "$CKPT" ]; then
        echo "--- stage 1: RETRAINING (metrics present but checkpoint pruned) ---"
    else
        echo "--- stage 1: RnC training ---"
    fi
    python3 "${BASE}/rnc_sweep_entry.py" \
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
        < /dev/null
    status=$?
    if [ $status -ne 0 ]; then
        echo "=== $(date) FAILED stage 1 ${ARM}/${RUN_TAG} exit=${status} ==="
        exit $status
    fi
fi

# ── stage 2: score TEST exactly once, on the best-val checkpoint ─────────────
if [ ! -d "$CKPT" ]; then
    # Unreachable in normal operation: stage 1 writes this unconditionally, and
    # the guard above retrains whenever it is missing. Reaching here means the
    # save itself failed, so fail loudly rather than skipping the test score.
    echo "[fail] no checkpoint at ${CKPT} after stage 1 — the save failed."
    exit 1
fi

echo "--- stage 2: frozen probe, scoring TEST once ---"
python3 "${ENC}/frozen_probe.py" \
    --init "$CKPT" \
    --arm "rnc_${ARM}_${RUN_TAG}" \
    --output_dir "$TEST_DIR" \
    --mic_csv "$MIC_CSV" \
    --seed 42 \
    < /dev/null
status=$?

if [ $status -eq 0 ] && [ "$KEEP_CKPT" = "0" ]; then
    echo "    KEEP_CKPT=0 — removing ${CKPT}"
    rm -rf "$CKPT"
fi

echo "=== $(date) DONE ${ARM}/${RUN_TAG} exit=${status} ==="
exit $status
