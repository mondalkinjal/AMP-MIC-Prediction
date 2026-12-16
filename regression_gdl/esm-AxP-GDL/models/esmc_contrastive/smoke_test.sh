#!/bin/bash
#SBATCH --job-name=e2e-smoke
#SBATCH -t 0:40:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64000
#SBATCH --gpus=h100:1
#SBATCH --partition=gpu
#SBATCH -A energybio-eng
#SBATCH --output=ablation_e2e/logs/smoke-%j.out
set -euo pipefail
source "/scratch/zt1/project/energybio/user/kinjal14/miniforge3/etc/profile.d/conda.sh"
conda activate regression_updated
cd /scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/regression_gdl/esm-AxP-GDL/models/esmc_contrastive
nvidia-smi --query-gpu=name,memory.total --format=csv
python3 -c "import torch,transformers;print('torch',torch.__version__,'tf',transformers.__version__)"
echo "--- SMOKE: baseline, 1 epoch ---"
python3 finetune_e2e_mse.py --arm smoke_baseline --init ESMplusplus_large \
  --output_dir ablation_e2e/_smoke_baseline --num_train_epochs 1 --seed 42
echo "--- SMOKE: rnc_mlm, 1 epoch ---"
python3 finetune_e2e_mse.py --arm smoke_rnc --init hp_search/runs/mlm0.3_t1.0_lr0.0001/best_checkpoint \
  --output_dir ablation_e2e/_smoke_rnc --num_train_epochs 1 --seed 42
echo "--- SMOKE DONE ---"
