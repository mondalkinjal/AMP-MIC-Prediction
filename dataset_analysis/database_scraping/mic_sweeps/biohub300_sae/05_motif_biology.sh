#!/bin/bash
#SBATCH --job-name=bh300-sae-motif-bio
#SBATCH --account=energybio-eng
#SBATCH -t 03:00:00
#SBATCH -n 1
#SBATCH --mem=96000
#SBATCH --output=/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/biohub300_sae/logs/05_motif_biology_%j.out
#
# Stage 5/5 -- turn stage 4's k-mer strings into biology.
#
# Stage 4 says feature 7533 is driven up by RNE/DEE/NED. Stage 5 says what that
# means: which of those motifs raise or lower MIC (the signed votes that become
# the ranking), and what each motif is chemically -- net and per-residue charge,
# Eisenberg and Kyte-Doolittle hydrophobicity, Boman index, Ikai aliphatic index,
# cationic / anionic / aromatic / aliphatic fractions and the P/G/C flags.
#
# This header used to also promise adjusted effects, a membrane-mechanism class,
# positional context, helical-face sharing and BLOSUM62 families. Those layers
# went on 2026-08-28 (see the trim note below); the header caught up 2026-08-29.
#
# One correction it applies to stage 4: mic_to_sae_test_pcc is a CONSISTENCY
# score, not a direction -- corr(a*x+b, y) = sign(a)*corr(x,y), and the slope
# already carries the sign, which is why 384 of its 386 values are positive.
# Stage 5 recomputes the plain signed Pearson r between activation and activity
# so 'raises MIC' and 'lowers MIC' actually mean something.
#
# --min-mic-pcc 0.30 keeps the features in the >0.30 bands -- 207 of them under
# the installed ex8_l0c1e-04_lr1e-04_bw0.5_th0.05 SAE. That count is a property
# of the SAE, not a constant: it was 83 under ex8_l0c5e-04, which this chain ran
# on before 2026-08-26, and 124 before 2026-08-20; it changes again on any
# reselection (README.md section 6). --min-motif-corr 0.20
# drops features whose own k-mer surrogate does not track held-out activation,
# so an unfaithful model does not get a vote. Everything else matches stage 4's
# defaults (min-count 5) so the motif enrichments are the same numbers.
# (--scaler-file went with empirical_association and is no longer accepted.)
#
# Trimmed on 2026-08-28, in two passes, to TWO outputs:
#   motif_feature_evidence.csv  the signed (motif, feature) votes that
#                               make_potency_rankings.py pools into the ranking
#   motif_biology_atlas.csv     motif, k and the chemical descriptors, read
#                               only by compare_motif_physchem.py
# Pass 1 removed the concordance JSON, the markdown report and the
# feature_potency_directions / motif_family_summary / motif_family_pwms
# byproducts. Pass 2 removed the whole BLOSUM62 family layer
# (motif_family_membership.csv, blosum_matrix, cluster_families,
# family_consensus, summarise_families, --max-family-motifs,
# --family-distance), the rule-based mechanistic_class, and the pooled-effect
# columns of the atlas -- make_potency_rankings.py recomputes the effect from
# the evidence file. 650 -> 431 lines.
#
# Trimmed again on 2026-08-29, at Kinjal's request: the atlas lost its seven
# structural descriptors (hydrophobic_moment, amphipathicity_ratio, the three
# Chou-Fasman helix/sheet/turn propensities, longest_hydrophobic_run,
# hydrophobic_periodicity) and now carries 13 composition/charge columns. A
# k = 3-5 window has no secondary structure of its own, so those columns were
# reading k-mer composition through a structural vocabulary. The (motif, k) key
# and every surviving descriptor are unchanged, so motif_potency_ranking.csv --
# which is built from motif_feature_evidence.csv and never touched the atlas --
# is byte-identical, and motif_physchem_comparison.csv is the old file minus
# exactly those seven rows.
#
# CONSEQUENCE: nothing collapses overlapping windows of one site any more.
# GYCF/YCFT/FTAC/ACYL over GYCFTACYLR each get their own near-identical score
# and sit as separate rows near the top of the ranking.
#
# 96G against stage 4's 64G: the motif x peptide presence matrix is held in
# memory. (The per-peptide helical wheels that shared that budget went with the
# structural descriptors on 2026-08-29 -- the headroom is no longer needed, but
# the request is left as is rather than retuned blind.) CPU only.

set -uo pipefail
source /scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping/mic_sweeps/biohub300_sae/env.sh regression

export MOTIF_DIR="${SAE_DIR}/motif_biology_outputs"

cd "$ESMC_DIR"
mkdir -p "$MOTIF_DIR"

echo "=== stage 5: motif biology  start $(date) ==="
python3 "${ESMC_DIR}/motif_biology_pipeline.py" \
    --train-val-file "${ACT_DIR}/feature_activation_train_val_cont.csv" \
    --test-label-file "${ACT_DIR}/feature_activation_test_labels_cont.csv" \
    --mic-file "$SAE_DATASET" \
    --mic-correlated-file "${INTERP_DIR}/mic_correlated_features.csv" \
    --min-mic-pcc 0.30 \
    --min-motif-corr 0.20 \
    --min-count 5 \
    --top-motifs-per-feature 25 \
    --output-dir "$MOTIF_DIR"
rc=$?

echo "=== stage 5: motif biology  done $(date) rc=${rc} ==="
exit $rc
