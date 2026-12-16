#!/bin/bash
#SBATCH --job-name=bh300-s3surr
#SBATCH --account=energybio-eng
#SBATCH -t 12:00:00
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120000
#SBATCH --partition=standard
#SBATCH --output=/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/biohub300_sae/logs/s3surr_%A_%a.out
#
# Stage 4 over the WHOLE stage-3 grid -- surrogate models fitted to every alive
# feature of all 144 configs, so the downstream fidelity numbers exist for the
# full factorial rather than for the 10-config stage-1/2 shortlist.
#
# Same chain as the archived run_shortlist_full.sh (analyse -> prepare -> surrogates) with
# three differences:
#
#   1. the SAE is looked up under hp_sweep/stage3 first, since that is where
#      this grid's weights live;
#   2. results go to stage3_surrogate/<tag>/ so shortlist_full/ stays intact
#      for the capped-vs-full comparison already drawn from it;
#   3. featseq/ and outputs/ are DELETED once the run completes.
#
# On (3): those two directories are pure intermediates and they dominate the
# footprint -- 5.8 GB of the 5.8 GB a 7,675-feature config writes, against
# 1.6 MB in interp/. Across 1.12M features the full grid would leave ~1 TB on a
# shared filesystem to preserve ~230 MB of numbers. Deleting them costs a
# recompute if a config must be revisited, which is the right trade at this
# ratio. The delete is gated on the completion sentinel, so a job that dies
# mid-run leaves its intermediates in place for inspection.
#
# Cost, from the documented ~17 min per 1000 features fitted:
#   1,121,122 features total  ->  ~318 CPU-hours
#   largest cell 29,835 features -> ~8.5 h, inside the 12 h limit
#
# configs.tsv is ordered by alive count ascending, so the array splits cleanly:
#
#   sbatch --array=1-104%8            run_stage3_surrogate.sh   # <10k alive
#   sbatch --array=105-144%4 --mem=360000 run_stage3_surrogate.sh   # >=10k alive
#
# Resumable: a cell whose interp/median_correlation_by_mic_pcc_threshold.csv
# already exists is skipped, so the array can be resubmitted as-is.

set -o pipefail

# Thundering-herd guard. With the array unthrottled, ~114 cells start within
# the same few seconds and every one of them reads conda.sh and then several
# hundred MB of site-packages off the same BeeGFS mount. Under that load the
# filesystem starts returning ENOENT for files that exist: conda.sh fails to
# source, `conda activate` never runs, and the cell falls through to the system
# python3 with no pandas -- dying in under 20 s with a misleading
# ModuleNotFoundError. Two mitigations, because either alone still leaks:
#
#   stagger  spread the starts over 2 minutes so the import storm is not
#            simultaneous. Keyed to the task id, not $RANDOM, so a resubmitted
#            cell lands in the same slot and two arrays cannot resonate.
#   verify   re-source and re-check rather than trust one attempt. The failure
#            is transient, so a second read a few seconds later usually works.
sleep $(( (SLURM_ARRAY_TASK_ID * 7) % 120 ))

ENV_SH=/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/biohub300_sae/env.sh
for attempt in 1 2 3 4 5 6; do
    source "$ENV_SH" regression
    if python3 -c "import pandas, numpy, sklearn" 2>/dev/null; then
        [ "$attempt" -gt 1 ] && echo "env ready after ${attempt} attempts"
        break
    fi
    if [ "$attempt" -eq 6 ]; then
        echo "FATAL: environment not usable after 6 attempts -- pandas/numpy/sklearn not importable"
        echo "       (transient shared-filesystem failure; this cell is safe to resubmit)"
        exit 9
    fi
    echo "env not ready (attempt ${attempt}): retrying in $(( attempt * 20 ))s"
    sleep $(( attempt * 20 ))
done
set -u

GRID="${GRID:-stage3_surrogate/configs.tsv}"
cd "$SAE_DIR"

line=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$GRID")
[ -z "$line" ] && { echo "no config at row ${SLURM_ARRAY_TASK_ID}"; exit 1; }
IFS=$'\t' read -r tag reason dsae vl0 dead alive nmic <<< "$line"

base="${SAE_DIR}/stage3_surrogate/${tag}"

export SAE_OUTPUT_PATH=""
for stage in stage3 stage2 stage1; do
    if [ -d "${HP_DIR}/${stage}/${tag}" ]; then
        export SAE_OUTPUT_PATH="${HP_DIR}/${stage}/${tag}"
        break
    fi
done
export FEATSEQ_DIR="${base}/featseq"
export ACT_DIR="${base}/outputs"
export INTERP_DIR="${base}/interp"

# The MIC threshold table is written LAST by stage 4, so it is the only safe
# completion sentinel -- run_summary.csv appears part-way through.
if [ -f "${INTERP_DIR}/median_correlation_by_mic_pcc_threshold.csv" ]; then
    echo "=== s3surr ${tag} already complete -- skipping ==="
    exit 0
fi
if [ -z "$SAE_OUTPUT_PATH" ]; then
    echo "missing SAE for ${tag}: not under ${HP_DIR}/{stage3,stage2,stage1}"; exit 1
fi

# Disk guard. The first attempt at this grid ran unthrottled and drove the
# SHARED zt-energybio quota past its 24.06 TiB hard limit. Every write then
# started returning EDQUOT: the running cells died mid-fit, and a file being
# rewritten at that moment (env.sh) was truncated to 0 bytes. Nothing in the
# chain noticed until the jobs were already dead.
#
# The throttles below (%8 / %4) keep peak disk near 150 GB, but a throttle
# only bounds *our* concurrency -- it cannot see the rest of the group filling
# the same pool. So each cell re-checks real headroom before it starts writing
# and bails out early if the pool is tight. Bailing is cheap: the array is
# resumable, so a skipped cell is picked up by the next resubmission, whereas
# hitting the wall mid-fit costs the whole cell and corrupts whatever else was
# being written at that instant.
#
# Threshold is 250 GiB: above the ~150 GB this array can add at full tilt, so
# a cell only stops when something outside this job has eaten the margin.
MIN_FREE_GIB="${MIN_FREE_GIB:-250}"
quota_line=$(beegfs-ctl --getquota --gid zt-energybio --mount=/scratch/zt1 2>/dev/null | grep zt-energybio)
if [ -n "$quota_line" ]; then
    # beegfs-ctl picks its own unit per field, so read the suffix rather than
    # assuming TiB -- a hard-coded factor silently returns a 1024x-wrong
    # headroom the moment the pool drops to GiB, which is exactly when the
    # guard has to be right.
    free_gib=$(awk -F'|' '
        function gib(s,   v,u) {
            v = s; u = s;
            gsub(/[^0-9.]/, "", v);
            if (v == "") return -1;
            u = toupper(u);
            if      (u ~ /PIB/) return v * 1024 * 1024;
            else if (u ~ /TIB/) return v * 1024;
            else if (u ~ /GIB/) return v;
            else if (u ~ /MIB/) return v / 1024;
            else return -1;
        }
        { u = gib($4); h = gib($5);
          if (u >= 0 && h >= 0) printf "%d", h - u; }' <<< "$quota_line")
    if [ -z "$free_gib" ]; then
        echo "    disk guard: WARNING quota line unparseable -- proceeding unguarded"
    elif [ "$free_gib" -lt "$MIN_FREE_GIB" ]; then
        echo "ABORT ${tag}: only ${free_gib} GiB free in the zt-energybio pool" \
             "(need ${MIN_FREE_GIB} GiB)."
        echo "      Not starting -- this cell writes several GB of intermediates and"
        echo "      would risk taking the pool over its hard limit. Resubmit the array"
        echo "      once space is reclaimed; completed cells skip automatically."
        exit 7
    fi
    echo "    disk guard: ${free_gib} GiB free in pool (threshold ${MIN_FREE_GIB})"
else
    echo "    disk guard: WARNING could not read group quota -- proceeding unguarded"
fi

mkdir -p "$FEATSEQ_DIR" "$ACT_DIR" "$INTERP_DIR"

echo "=== s3surr ${SLURM_ARRAY_TASK_ID}: ${tag}  start $(date) ==="
echo "    L0 ${vl0}  dead ${dead}  alive ${alive}  (fitting ALL alive features)"
echo "    sae: ${SAE_OUTPUT_PATH}"

echo "--- analyse (all alive features) ---"
python3 "${SAE_DIR}/sae_analyse_cached.py" || exit 2

echo "--- prepare features ---"
python3 "${ESMC_DIR}/prepare_feature_evaluation.py" "$FEATSEQ_DIR" \
    --output-dir "$ACT_DIR" || exit 3

echo "--- surrogates ---"
python3 "${ESMC_DIR}/sae_interpretability_pipeline_cluster_sklearn.py" \
    --train-val-file "${ACT_DIR}/feature_activation_train_val_cont.csv" \
    --test-sequence-file "${ACT_DIR}/feature_activation_test_sequences_cont.csv" \
    --test-label-file "${ACT_DIR}/feature_activation_test_labels_cont.csv" \
    --mic-file "$SAE_DATASET" \
    --mic-pcc-thresholds 0.0 0.10 0.20 0.30 0.40 0.50 0.60 0.70 \
    --output-dir "$INTERP_DIR" || exit 4
rc=$?

if [ -f "${INTERP_DIR}/model_correlation_summary.csv" ]; then
    echo "--- model_correlation_summary.csv ---"
    cat "${INTERP_DIR}/model_correlation_summary.csv"
fi
if [ -f "${INTERP_DIR}/median_correlation_by_mic_pcc_threshold.csv" ]; then
    echo "--- median_correlation_by_mic_pcc_threshold.csv ---"
    cat "${INTERP_DIR}/median_correlation_by_mic_pcc_threshold.csv"

    # Only now, with the sentinel on disk, discard the intermediates.
    before=$(du -sm "$base" 2>/dev/null | cut -f1)
    rm -rf "$FEATSEQ_DIR" "$ACT_DIR"
    after=$(du -sm "$base" 2>/dev/null | cut -f1)
    echo "--- cleanup: ${base} ${before} MB -> ${after} MB (interp/ kept) ---"
else
    echo "--- no sentinel written: leaving intermediates in place for inspection ---"
fi

echo "=== s3surr ${SLURM_ARRAY_TASK_ID}: ${tag}  done $(date) rc=${rc} ==="
exit $rc
