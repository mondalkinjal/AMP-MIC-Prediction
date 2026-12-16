#!/bin/bash
#SBATCH --job-name=preflight2
#SBATCH -t 0:25:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48000
#SBATCH --partition=standard
#SBATCH -A energybio-eng
#SBATCH --output=logs/preflight2-%A.out
#
# preflight.py once per conda env, because no single interpreter can load every
# arm: native transformers ESM-C is in 4.57.6 (ESMC_BioHub) and absent from 5.3
# (regression_updated).
#
# CPU partition on purpose — every check here is a load + one forward pass, and
# the point of preflight is to be cheap enough to run before burning GPU hours.
#
# Also answers the question the bridge control depends on: whether
# cse.trainers_rank_n_contrast, which reaches into transformers' Trainer
# internals, imports under 4.57.6 at all. If it does not, esmc_600m_bh cannot run
# and the biohub arms stay formally incomparable to the rest of the table.

set -uo pipefail

BASE="/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/encoder_baselines"
CONDA_SH="/scratch/zt1/project/energybio/user/kinjal14/miniforge3/etc/profile.d/conda.sh"

cd "$BASE"

export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1

# shellcheck disable=SC1090
source "$CONDA_SH"

rc=0
for env_name in regression_updated ESMC_BioHub; do
    echo ""
    echo "############################################################"
    echo "### preflight under ${env_name}"
    echo "############################################################"
    conda activate "$env_name"
    python3 "${BASE}/preflight.py"
    status=$?
    echo "### ${env_name} exit=${status}"
    [ $status -ne 0 ] && rc=1
    conda deactivate
done

echo ""
echo "=== overall exit=${rc} ==="
exit $rc
