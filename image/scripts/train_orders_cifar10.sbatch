#!/bin/bash
#SBATCH --job-name=cifar10_orders
#SBATCH --nodes=1
#SBATCH --time=50:00:00
#SBATCH --mem=40GB
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --array=0-3
#SBATCH --output=logs/%x_%A_%a.out
# Causal MAR on CIFAR-10 in pixel space, one model per token order:
#   array task 0..3 -> mar (random) / raster (AR) / reverse / fixed_random
# 4x4 patches (64 tokens), batch 256, blr 2e-4, 800 epochs, 20-epoch warmup then
# constant learning rate, EMA 0.9999, label dropout 0.1.
#   sbatch scripts/train_orders_cifar10.sbatch
#   MODEL=mar_tiny sbatch --array=0,1 scripts/train_orders_cifar10.sbatch   # n = 50k of Fig. 3(a,d)
set -euo pipefail
# load your cluster's CUDA modules here if the environment does not provide them
eval "$(conda shell.bash hook)"
conda activate mar
cd "${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"

MODEL="${MODEL:-mar_base}"
ORDERS=(mar raster reverse fixed_random)
ORDER=${ORDERS[$SLURM_ARRAY_TASK_ID]}
OUT=logs/cifar10_causal_${ORDER}_${MODEL#mar_}model

torchrun --nproc_per_node=1 --master_port=$((29550 + SLURM_ARRAY_TASK_ID)) main_mar.py \
    --dataset cifar10 --attn_mode causal --model "$MODEL" \
    --epochs 800 --batch_size 256 --blr 2e-4 \
    --train_order "$ORDER" --fixed_order_seed 42 \
    --online_eval --eval_freq 100 --eval_bsz 1024 --num_images 10000 \
    --grid_eval_freq 50 --data_path ./data/cifar10 \
    --resume "$OUT" --output_dir "$OUT"
