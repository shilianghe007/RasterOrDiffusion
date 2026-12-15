#!/bin/bash
#SBATCH --job-name=mse_vs_size
#SBATCH --nodes=1
#SBATCH --time=02:00:00
#SBATCH --mem=48GB
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/%x_%j.out
# Fig. 3(a,d): teacher-forcing MSE on training and test images for every run of
# the training-set-size sweep.
set -euo pipefail
# load your cluster's CUDA modules here if the environment does not provide them
eval "$(conda shell.bash hook)"
conda activate mar
cd "${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"

MODEL="${MODEL:-mar_tiny}"
python analysis/mse_vs_size.py --model "$MODEL"
python analysis/plot_mse_vs_size.py --model "$MODEL"
