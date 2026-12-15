#!/bin/bash
#SBATCH --job-name=closed_loop
#SBATCH --nodes=1
#SBATCH --time=04:00:00
#SBATCH --mem=48GB
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/%x_%j.out
# Shift accumulation of Table 3: closed-loop injection on the random model under
# the four inference orders.
set -euo pipefail
# load your cluster's CUDA modules here if the environment does not provide them
eval "$(conda shell.bash hook)"
conda activate mar
cd "${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"

python analysis/closed_loop_inject.py --model mar
python analysis/plot_closed_loop.py --model mar
