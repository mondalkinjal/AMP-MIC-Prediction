#!/bin/bash
#SBATCH --job-name=bh300-sae-analyse
#SBATCH --account=energybio-eng
#SBATCH -t 08:00:00
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64000
#SBATCH --partition=standard
#SBATCH --output=/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/biohub300_sae/logs/02_analyse_sae_%j.out
#
# Stage 2/7 -- encode every sequence through the selected SAE, print activation
# statistics, and dump every alive feature as per-feature txt files split
# train/val/test (partition 1/2/3).
#
# Same script and same call sequence as censored_sae's stage 2; the ESM forward
# passes come from the stage-0 cache instead of a live encoder, so the only GPU
# work left here was SAE encodes. This used to request an h100 anyway on the
# grounds that the request was cheap -- it is not: gpu-h100 backs up behind
# multi-day array jobs and Slurm quoted a five-day start for a job whose real
# cost is a couple of CPU-hours. The stage-3 grid ran this exact analyse step
# for all 7,585 alive features of this config on `standard` with 8 cores
# (21076764_95), and the encode falls back to CPU on its own, so standard it
# is.
#
# Activation statistics go to this log only; the script writes no summary file
# of its own -- which is why the L0 / dead-feature numbers quoted downstream
# are grepped out of here.

set -o pipefail
source /scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/biohub300_sae/env.sh regression
set -u

mkdir -p "$FEATSEQ_DIR"

echo "=== stage 2: SAE analysis  start $(date) ==="
echo "    sae   : ${SAE_OUTPUT_PATH}"
echo "    cache : ${ACT_CACHE}"
python3 "${SAE_DIR}/sae_analyse_cached.py"
rc=$?

if [ $rc -eq 0 ]; then
    for split in train val test; do
        echo "    ${split}: $(ls "${FEATSEQ_DIR}/${split}"/*.txt 2>/dev/null | wc -l) feature files"
    done
fi

echo "=== stage 2: SAE analysis  done $(date) rc=${rc} ==="
exit $rc
