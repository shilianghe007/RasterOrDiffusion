#!/bin/bash
#SBATCH --job-name=fid_matrix
#SBATCH --nodes=1
#SBATCH --time=03:00:00
#SBATCH --mem=40GB
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --array=0-15%4
#SBATCH --output=logs/%x_%A_%a.out
# 4x4 FID matrix of Table 1 (training order x inference order): 50k images, EMA
# weights of the best checkpoint, cfg 1.0, temperature 1.0. Appends
# "[best] <order>: FID" to fid_results.txt in the run directory of the model.
set -euo pipefail
# load your cluster's CUDA modules here if the environment does not provide them
eval "$(conda shell.bash hook)"
conda activate mar
cd "${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"

ORDERS=(mar raster reverse fixed_random)
i=$SLURM_ARRAY_TASK_ID
TRAIN=${ORDERS[$((i / 4))]}
INFER=${ORDERS[$((i % 4))]}
RUN=logs/cifar10_causal_${TRAIN}_basemodel

torchrun --nproc_per_node=1 --master_port=$((29700 + i)) main_mar.py \
    --dataset cifar10 --attn_mode causal --model mar_base \
    --batch_size 256 --eval_bsz 1024 --num_images 50000 \
    --data_path ./data/cifar10 --train_order "$TRAIN" --fixed_order_seed 42 \
    --resume "$RUN" --output_dir "$RUN" --resume_ckpt best \
    --evaluate --eval_order "$INFER"
echo "FID_CELL_DONE $TRAIN $INFER"
