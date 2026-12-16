#!/bin/bash
#SBATCH --job-name=esm-axp-gdl-env
#SBATCH -t 3:00:00
#SBATCH -n 1
#SBATCH --mem=50000
#SBATCH --gpus=h100:1
#SBATCH --partition=gpu


source "/scratch/zt1/project/energybio/user/kinjal14/miniforge3/etc/profile.d/conda.sh"
conda activate regression_updated

python3 train_rank_n_contrast.py \
	--output_dir output/esm_600M_contrastive \
	--num_train_epochs 100 \
	--per_device_train_batch_size 64 \
	--learning_rate 5e-5 \
	--max_seq_length 60 \
	--pooler_type cls \
	--temp 0.05 \
	--do_train \
	--fp16
