#!/bin/bash
#SBATCH --job-name=e2e-cens-smoke
#SBATCH -t 0:40:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64000
#SBATCH --gpus=h100:1
#SBATCH --partition=gpu
#SBATCH -A energybio-eng
#SBATCH --output=ablation_e2e_censored/logs/smoke-%j.out
set -euo pipefail
source "/scratch/zt1/project/energybio/user/kinjal14/miniforge3/etc/profile.d/conda.sh"
conda activate regression_updated
cd /scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/regression_gdl/esm-AxP-GDL/models/esmc_contrastive

export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export NUMEXPR_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false

DB="/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/database_scraping"
MIC_CSV="${DB}/mic_pipeline/out/Ecoli_MIC_censored.csv"
RNC_CKPT="${DB}/mic_sweeps/censored/runs/mlm0.3_t1.0_lr0.0001/best_checkpoint"

nvidia-smi --query-gpu=name,memory.total --format=csv
python3 -c "import torch,transformers;print('torch',torch.__version__,'tf',transformers.__version__)"

echo "--- SMOKE: censored baseline, 1 epoch ---"
python3 finetune_e2e_mse.py --arm smoke_baseline --init ESMplusplus_large \
  --mic_csv "${MIC_CSV}" --mic_logs_dir ablation_e2e_censored/mic_data_logs \
  --output_dir ablation_e2e_censored/_smoke_baseline --num_train_epochs 1 --seed 42

echo "--- SMOKE: censored rnc_mlm, 1 epoch ---"
python3 finetune_e2e_mse.py --arm smoke_rnc --init "${RNC_CKPT}" \
  --mic_csv "${MIC_CSV}" --mic_logs_dir ablation_e2e_censored/mic_data_logs \
  --output_dir ablation_e2e_censored/_smoke_rnc --num_train_epochs 1 --seed 42

echo "--- SMOKE DONE ---"
