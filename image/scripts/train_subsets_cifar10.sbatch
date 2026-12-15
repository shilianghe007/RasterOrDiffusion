#!/bin/bash
#SBATCH --job-name=cifar10_subsets
#SBATCH --nodes=1
#SBATCH --time=10:00:00
#SBATCH --mem=40GB
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --array=0-15
#SBATCH --output=logs/%x_%A_%a.out
# Training-set-size sweep of Fig. 3(a,d): MAR-Tiny on class-balanced, nested
# subsets of CIFAR-10 (256 .. 32768 images), random and AR order. The subset is
# tiled back to 50,000 images per epoch, so every run takes the same 156,000
# updates as the full-data models of train_orders_cifar10.sbatch.
set -euo pipefail
# load your cluster's CUDA modules here if the environment does not provide them
eval "$(conda shell.bash hook)"
conda activate mar
cd "${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"

MODEL="${MODEL:-mar_tiny}"
SIZES=(256 512 1024 2048 4096 8192 16384 32768)
ORDERS=(mar raster)
SIZE=${SIZES[$((SLURM_ARRAY_TASK_ID / 2))]}
ORDER=${ORDERS[$((SLURM_ARRAY_TASK_ID % 2))]}
OUT=logs/cifar10_causal_${ORDER}_n${SIZE}_${MODEL#mar_}

torchrun --nproc_per_node=1 --master_port=$((29400 + SLURM_ARRAY_TASK_ID)) main_mar.py \
    --dataset cifar10 --attn_mode causal --model "$MODEL" \
    --epochs 800 --batch_size 256 --blr 2e-4 \
    --train_order "$ORDER" \
    --train_subset_size "$SIZE" --train_subset_seed 0 \
    --online_eval --eval_freq 100 --eval_bsz 1024 --num_images 10000 \
    --grid_eval_freq 50 --data_path ./data/cifar10 \
    --resume "$OUT" --output_dir "$OUT"
