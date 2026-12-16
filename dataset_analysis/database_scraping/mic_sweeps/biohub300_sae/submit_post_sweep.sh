#!/bin/bash
# Submit the whole post-sweep chain in one shot, held behind the stage-3
# surrogate array by Slurm dependencies. Run from a login node.
#
#   08_post_sweep  afterany: every running/pending bh300-s3surr array
#   02 analyse     afterok:08      GPU, dumps every alive feature's files
#   03 prepare     afterok:02      feature CSVs
#   04 surrogate   afterok:03      surrogate fits + mic_correlated_features.csv
#   05 motif bio   afterok:04      \
#   06 physchem    afterok:05       > the biological interpretation
#   07 rankings    afterok:06      /   the ranked motifs + descriptors
#
# afterANY on the array, afterOK on everything after it. The array is expected
# to lose cells to transient filesystem faults (REPRODUCE_STAGE3.md 5) and
# Slurm would never satisfy afterok on a partly-failed array -- so the gate
# runs regardless and does its own sentinel count, which is the check that
# actually matters. From stage 08 onward each step is a hard prerequisite of
# the next, so afterok is right: a failure stops the chain instead of feeding
# the next stage a truncated file.
#
# Everything is submitted now rather than by the gate itself, so no compute
# node has to call sbatch and the full plan is visible in squeue immediately.
#
# Usage:
#   ./submit_post_sweep.sh                       # auto-detect the array jobs
#   ./submit_post_sweep.sh 21096657 21096699     # or name them
#   WINNER_TAG=ex8_... ./submit_post_sweep.sh    # pin the config, skip gates
#   DRY_RUN=1 ./submit_post_sweep.sh             # print the sbatch calls only

set -uo pipefail
cd "$(dirname "$0")" || exit 1
SAE_DIR=$(pwd)

# ------------------------------------------------------ what to wait on
if [ "$#" -gt 0 ]; then
    DEPS=("$@")
else
    # %F is the ARRAY job id (%A is the per-task id Slurm assigns each running
    # task, which would list 139/140/141 as three separate jobs). Depending on
    # the array id covers every task in it, running and pending alike.
    mapfile -t DEPS < <(squeue -u "$USER" -h -n bh300-s3surr -o "%F" | sort -u)
fi
if [ "${#DEPS[@]}" -eq 0 ]; then
    echo "no bh300-s3surr jobs in the queue -- the array has already drained."
    echo "submitting the chain with no upstream dependency."
    DEP_ARG=""
else
    printf -v joined ":%s" "${DEPS[@]}"
    DEP_ARG="--dependency=afterany${joined}"
    echo "waiting on: ${DEPS[*]}"
fi

EXPORT="ALL"
[ -n "${WINNER_TAG:-}" ] && EXPORT="ALL,WINNER_TAG=${WINNER_TAG}" \
    && echo "pinning winner: ${WINNER_TAG}"

submit() {   # submit <dep-arg> <script>  -> echoes the new job id
    local dep="$1" script="$2"
    if [ -n "${DRY_RUN:-}" ]; then
        echo "sbatch --parsable --export=${EXPORT} ${dep} ${script}" >&2
        echo "DRYRUN_$RANDOM"
        return 0
    fi
    sbatch --parsable --export="${EXPORT}" ${dep} "${SAE_DIR}/${script}"
}

jid08=$(submit "$DEP_ARG" 08_post_sweep.sh)          || exit 1
[ -z "$jid08" ] && { echo "submit failed: 08"; exit 1; }
echo "  08 post-sweep gate      ${jid08}"

prev="$jid08"
for step in 02_analyse_sae.sh 03_prepare_features.sh 04_surrogate.sh \
            05_motif_biology.sh 06_physchem_biology.sh 07_rankings.sh; do
    jid=$(submit "--dependency=afterok:${prev}" "$step")  || exit 1
    [ -z "$jid" ] && { echo "submit failed: ${step}"; exit 1; }
    printf "  %-24s %s\n" "${step%.sh}" "$jid"
    prev="$jid"
done

echo
echo "chain submitted. watch it with:"
echo "  squeue -u $USER -o '%.12i %.22j %.2t %.11M %.20E'"
echo "cancel the post-sweep half without touching the array:"
echo "  scancel --name=bh300-post-sweep,bh300-sae-analyse,bh300-sae-prep,bh300-sae-surrogate,bh300-sae-motif-bio,bh300-sae-physchem-bio,bh300-sae-rankings"
