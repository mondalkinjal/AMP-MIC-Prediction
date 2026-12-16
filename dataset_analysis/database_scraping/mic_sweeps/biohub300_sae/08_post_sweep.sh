#!/bin/bash
#SBATCH --job-name=bh300-post-sweep
#SBATCH --account=energybio-eng
#SBATCH -t 00:30:00
#SBATCH -n 1
#SBATCH --mem=8000
#SBATCH --partition=standard
#SBATCH --output=/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/biohub300_sae/logs/08_post_sweep_%j.out
#
# Stage 8 -- the gate between the 144-cell stage-3 surrogate grid and the
# biology chain (stages 2-7). Runs once, after the whole array has drained.
#
# It does four things and submits nothing: the 02-07 chain is submitted up
# front by submit_post_sweep.sh with --dependency=afterok on this job, so a
# compute node never has to call sbatch and a failure here leaves the whole
# chain unsatisfiable rather than half-run.
#
#   1. verify   144 completion sentinels, or stop. The array's exit status is
#               not trustworthy on its own -- REPRODUCE_STAGE3.md 5 documents
#               20/144 cells lost to transient BeeGFS faults on one run, and
#               the surviving cells still exit 0. Partial grids must not pick
#               a winner: the config that would have won can be one of the
#               holes.
#   2. collate  stage3_surrogate_report.py over all 144.
#   3. select   select_stage3_winner.py --install, which also archives the
#               currently-installed SAE rather than overwriting it.
#   4. archive  move the ex8 stage 2-7 outputs aside so the chain writes into
#               empty directories.
#
# On (4): stages 2-7 write to fixed paths from env.sh (FEATSEQ_DIR, ACT_DIR,
# INTERP_DIR, MOTIF_DIR, PHYS_DIR, COMBINED_DIR), and those directories
# currently hold the ex8 run behind motif_potency_ranking.csv and
# physchem_potency_ranking.csv -- KEEP_MANIFEST.md tier 1. Letting stage 2 dump
# a new dictionary on top of the old one would also mix feature ids from two
# different SAEs in the same directory, which no downstream stage checks for.
# Everything is moved, nothing is deleted; the two top-level ranking CSVs are
# copied into the archive as well so it reads as a complete record, and the
# originals are left in place because no stage in this chain rewrites them.

set -o pipefail
SAE_DIR_SELF=/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/biohub300_sae
source "${SAE_DIR_SELF}/env.sh" regression
set -u

cd "$SAE_DIR" || exit 1
STAMP=$(date +%Y%m%dT%H%M%S)
echo "=== stage 8: post-sweep gate  start $(date) ==="

# ---------------------------------------------------------------- 1. verify
EXPECTED=144
have=$(ls stage3_surrogate/*/interp/median_correlation_by_mic_pcc_threshold.csv 2>/dev/null | wc -l)
echo "    sentinels: ${have}/${EXPECTED}"
if [ "$have" -ne "$EXPECTED" ]; then
    echo "ABORT: ${EXPECTED} completion sentinels required, found ${have}."
    echo "       Missing cells (row numbers are the --array indices):"
    awk -F'\t' 'NR>1 {print NR-1"\t"$1}' stage3_surrogate/configs.tsv | while IFS=$'\t' read -r idx tag; do
        [ -f "stage3_surrogate/${tag}/interp/median_correlation_by_mic_pcc_threshold.csv" ] \
            || echo "         ${idx}  ${tag}"
    done
    echo "       Resubmit the holes (completed cells skip themselves), then"
    echo "       resubmit this gate and the 02-07 chain with submit_post_sweep.sh."
    exit 1
fi

# ---------------------------------------------------------------- 2. collate
echo "--- collate: stage3_surrogate_report.py ---"
python3 stage3_surrogate_report.py --out stage3_surrogate/results || exit 2

# ---------------------------------------------------------------- 3. select
echo "--- select: select_stage3_winner.py ---"
# WINNER_TAG pins a config and skips the gates, for when the table has been
# read by a human and the call is theirs:
#   sbatch --export=ALL,WINNER_TAG=ex8_l0c1e-04_lr1e-04_bw2_th0.01 08_post_sweep.sh
PIN=""
[ -n "${WINNER_TAG:-}" ] && PIN="--tag ${WINNER_TAG}"
python3 select_stage3_winner.py --install $PIN || exit 3
tag=$(python3 -c "import json;print(json.load(open('${SAE_OUTPUT_PATH}/selected_from.json'))['tag'])") || exit 3
echo "    installed SAE: ${tag}"

# ---------------------------------------------------------------- 4. archive
ARCH="${SAE_DIR}/archive_pre_stage3_${STAMP}"
echo "--- archive: ex8 stage 2-7 outputs -> ${ARCH} ---"
mkdir -p "$ARCH" || exit 4
for d in "$FEATSEQ_DIR" "$ACT_DIR" "$INTERP_DIR" "$MOTIF_DIR" "$PHYS_DIR" "$COMBINED_DIR"; do
    if [ -d "$d" ] && [ -n "$(ls -A "$d" 2>/dev/null)" ]; then
        mv "$d" "${ARCH}/$(basename "$d")" || exit 4
        echo "    moved  $(basename "$d")"
    fi
    mkdir -p "$d"
done
for f in motif_potency_ranking.csv physchem_potency_ranking.csv comparison_vs_censored.md; do
    [ -f "$f" ] && cp -p "$f" "$ARCH/" && echo "    copied $f"
done
cat > "${ARCH}/README_ARCHIVE.md" <<ARCHEOF
# Pre-stage-3-selection outputs, archived ${STAMP}

Stages 2-7 as run against the SAE selected from the 10-config stage-1/2
shortlist (\`ex8_l0c1e-04_lr1e-04_bw2_th0.05\`). Moved aside by
08_post_sweep.sh so the same paths could be rewritten against the winner of
the full 144-cell stage-3 grid (\`${tag}\`).

These are the outputs KEEP_MANIFEST.md calls tier 1 and tier 2. The two
top-level ranking CSVs are copies -- the originals are still in \$SAE_DIR,
untouched, because no stage in the 02-07 chain rewrites them.

The ex8 weights themselves are under
\`sae_output/esm_jumprelu_sae_biohub300_selected__archived_*\`.
ARCHEOF

echo "=== stage 8: post-sweep gate  done $(date) rc=0 ==="
echo "    winner ${tag} installed; 02-07 chain is clear to run."
exit 0
