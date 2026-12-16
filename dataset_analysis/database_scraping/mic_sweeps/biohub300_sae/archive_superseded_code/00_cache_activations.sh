#!/bin/bash
#SBATCH --job-name=bh300-sae-cache
#SBATCH --account=energybio-eng
#SBATCH -t 01:00:00
#SBATCH -n 1
#SBATCH --mem=32000
#SBATCH --gpus=h100:1
#SBATCH --partition=gpu
#SBATCH --output=/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/biohub300_sae/logs/00_cache_%j.out
#
# Stage 0/7 -- cache CLS activations from the esmc_biohub_300m RnC winner.
#
# The only stage that runs under ESMC_BioHub, and the only one that loads the
# encoder. 10,415 forward passes at batch 128 is a couple of minutes on an
# H100; the hour is slack for the cold-cache model load off beegfs.
#
# --verify-invariance is on deliberately: it is cheap and it is the check that
# licenses the whole caching approach. See cache_activations.py.

set -o pipefail
source /scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/biohub300_sae/env.sh biohub
set -u

echo "=== stage 0: cache activations  start $(date) ==="
echo "    env        : $CONDA_DEFAULT_ENV"
echo "    base model : ${SAE_MODEL_PATH}"
echo "    dataset    : ${SAE_DATASET}"
echo "    cache      : ${ACT_CACHE}"

# cache_activations.py moved into archive_superseded_code/ with this script;
# that directory holds the ONLY copy.
python3 "${SAE_DIR}/archive_superseded_code/cache_activations.py" \
    --model "$SAE_MODEL_PATH" \
    --dataset "$SAE_DATASET" \
    --out "$ACT_CACHE" \
    --batch-size 128 \
    --verify-invariance \
    ${CACHE_OVERWRITE:+--overwrite}
rc=$?

echo "=== stage 0: cache activations  done $(date) rc=${rc} ==="
exit $rc
