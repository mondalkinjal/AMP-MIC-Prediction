#!/bin/bash
# Shared paths for the esmc_biohub_300m SAE + surrogate chain.
# Sourced by every stage script so the jobs agree on where things live.
#
# Source model: Campaign B's RnC grid winner, selected by best test R2 --
# the same selection rule censored_sae/env.sh used for its own arm.
#   arm         esmc_biohub_300m   (biohub/ESMC-300M, d_model 960)
#   config      mlm_weight 0.1 / rnc_temperature 1.0 / lr 1e-4
#   test R2 0.6318  PCC 0.7979  RMSE 0.4863 (-log10 MIC/uM)
# This supersedes censored_sae's ESM++ 600M source (mlm0.3_t1.0_lr1e-4,
# test R2 0.6291) -- see README_CAMPAIGN_B.md, "RnC grid" table.
#
# TWO CONDA ENVS, and that is the whole reason this chain has a stage 0.
# biohub ESM-C is model_type=esmc, a native transformers architecture added in
# 4.57 and absent from the transformers 5.3 that regression_updated pins -- so
# the encoder only loads under ESMC_BioHub. sae_lens (6.39.0) is only installed
# in regression_updated. No single env can both run the encoder and train the
# SAE. Stage 0 therefore dumps CLS activations under ESMC_BioHub, and every
# later stage reads that cache under regression_updated and never touches the
# encoder again. The encoder is frozen and in eval() throughout, so caching is
# exact, not an approximation.

export SAE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export SWEEP_DIR="$(dirname -- "$SAE_DIR")"
repo_root="$(cd -- "$SAE_DIR/../../../.." && pwd)"
export ESMC_DIR="${ESMC_DIR:-$repo_root/regression_gdl/esm-AxP-GDL/models/esmc_contrastive}"

export SAE_MODEL_PATH="${SWEEP_DIR}/rnc_multi/runs/esmc_biohub_300m/mlm0.1_t1.0_lr0.0001/best_checkpoint"
export SAE_DATASET="${SWEEP_DIR}/../mic_pipeline/out/Ecoli_MIC_censored.csv"
export MIC_SCALER="${SWEEP_DIR}/../mic_pipeline/out/scaler_Ecoli_MIC_censored.pkl"

# Stage 0 output: CLS activations for all 10,415 sequences, CSV row order.
export ACT_CACHE="${SAE_DIR}/activations/cls_activations_biohub300.npz"

# The SAE the downstream chain uses. Written by stage 1 at the hyperparameters
# stage 1a selects; the name is deliberately generic so stages 2-7 do not have
# to be edited when the winning config changes.
export SAE_OUTPUT_PATH="${SAE_DIR}/sae_output/esm_jumprelu_sae_biohub300_selected"

export HP_DIR="${SAE_DIR}/hp_sweep"
export FEATSEQ_DIR="${SAE_DIR}/most_frequently_active_feature_sequences"
export ACT_DIR="${SAE_DIR}/outputs"
export INTERP_DIR="${SAE_DIR}/sae_interpretability_outputs"
export MOTIF_DIR="${SAE_DIR}/motif_biology_outputs"
export PHYS_DIR="${SAE_DIR}/physchem_biology_outputs"
export COMBINED_DIR="${SAE_DIR}/combined_explanation_outputs"

# Pick the env by argument: `source env.sh biohub` for stage 0, plain source
# (or `source env.sh regression`) for everything else.
conda_sh="${CONDA_SH:-${CONDA_EXE%/bin/conda}/etc/profile.d/conda.sh}"
if [[ ! -r "$conda_sh" ]]; then
    echo "Set CONDA_SH to your Conda installation's etc/profile.d/conda.sh" >&2
    return 1
fi
source "$conda_sh" || return 1
case "${1:-regression}" in
    biohub)     conda activate ESMC_BioHub || return 1 ;;
    regression) conda activate regression_updated || return 1 ;;
    *) echo "env.sh: unknown env '${1}' (want biohub|regression)" >&2 ;;
esac

# These libs otherwise spawn ~1 thread per core (~128 here), which blows past
# the per-user process limit (RLIMIT_NPROC=256) and makes forks fail.
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export NUMEXPR_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export MPLBACKEND=Agg
