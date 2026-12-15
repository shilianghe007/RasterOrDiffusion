#!/bin/bash
#SBATCH --job-name=anyorder_train
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=72:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x_%A_%a.out
# The four models of Tables 1 and 2, one array task per training order.
ORDERS=(ar reverse fixed_random random)
cd "${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ORDER=${ORDERS[$SLURM_ARRAY_TASK_ID]} bash runs/train_anyorder.sh
