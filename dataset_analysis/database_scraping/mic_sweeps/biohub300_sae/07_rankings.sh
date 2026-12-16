#!/bin/bash
#SBATCH --job-name=bh300-sae-rankings
#SBATCH --account=energybio-eng
#SBATCH -t 00:20:00
#SBATCH -n 1
#SBATCH --mem=8000
#SBATCH --partition=standard
#SBATCH --output=/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/biohub300_sae/logs/07_rankings_%j.out
#
# Stage 7/7 -- the only deliverable this chain exists to produce.
#
#   1. motif_potency_ranking.csv     every motif, ranked on the pooled vote
#                                    enrichment_z * direction_r (the feature's
#                                    correlation to MIC), split lowers/raises.
#   2. physchem_potency_ranking.csv  every descriptor, signed total weight.
#                                    sae_dlog10_mic_per_sd is POSITIVE when the
#                                    descriptor raises MIC, negative when it
#                                    lowers it.
#   3. motif_physchem_comparison.csv Cohen's d on each physicochemical
#                                    descriptor between MIC-lowering and
#                                    MIC-raising motifs. Effect size only --
#                                    no p-values, no significance flags.
#
# Votes are pooled by UNWEIGHTED mean (Kinjal, 2026-08-20): surrogate fidelity
# already sits inside the enrichment term, so weighting by it again
# double-counts the same quantity. --aggregate weighted reproduces the old
# pooling if you want the self-check.
#
# Reads the stage-5 and stage-6 CSVs only -- no activation matrix, no model.
# Runs in seconds and is fine on a login node directly.

set -o pipefail
SAE_DIR_SELF=/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/biohub300_sae
source "${SAE_DIR_SELF}/env.sh" regression
set -u

cd "$SAE_DIR" || exit 1
echo "=== stage 7: rankings + comparison  start $(date) ==="

python3 make_potency_rankings.py --root . || exit 1
python3 compare_motif_physchem.py --root . || exit 2

echo "=== stage 7: rankings + comparison  done $(date) rc=0 ==="
