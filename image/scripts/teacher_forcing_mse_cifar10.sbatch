#!/bin/bash
#SBATCH --job-name=tf_mse
#SBATCH --nodes=1
#SBATCH --time=01:00:00
#SBATCH --mem=48GB
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --array=0-3
#SBATCH --output=logs/%x_%A_%a.out
# Teacher-forcing MSE of Table 2, one array task per training order: the four
# inference orders on test images, then the model's own order on training images.
set -euo pipefail
# load your cluster's CUDA modules here if the environment does not provide them
eval "$(conda shell.bash hook)"
conda activate mar
cd "${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"

ORDERS=(mar raster reverse fixed_random)
M=${ORDERS[$SLURM_ARRAY_TASK_ID]}
python analysis/teacher_forcing_mse.py --models "$M"
python analysis/teacher_forcing_mse.py --models "$M" --orders "$M" --train
