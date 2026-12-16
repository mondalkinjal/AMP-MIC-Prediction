#!/bin/bash
#SBATCH --job-name=bh300-sae-prep
#SBATCH --account=energybio-eng
#SBATCH -t 04:00:00
#SBATCH -n 1
#SBATCH --mem=96000
#SBATCH --output=/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/biohub300_sae/logs/03_prepare_features_%j.out
#
# Stage 3/4 -- fold the per-feature txt files into the three CSVs the surrogate
# pipeline consumes, min-max normalising each feature's activations against its
# own train+val range.
#
# prepare_feature_evaluation.py takes its arguments already, so it is called
# directly rather than through a wrapper. CPU only.

set -uo pipefail
source /scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/biohub300_sae/env.sh regression

cd "$ESMC_DIR"
mkdir -p "$ACT_DIR"

echo "=== stage 3: prepare features  start $(date) ==="
python3 "${ESMC_DIR}/prepare_feature_evaluation.py" \
    "$FEATSEQ_DIR" \
    --output-dir "$ACT_DIR"
rc=$?

echo "=== stage 3: prepare features  done $(date) rc=${rc} ==="
exit $rc
