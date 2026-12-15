#!/bin/bash
#SBATCH --job-name=anyorder_bpb
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x_%A_%a.out
# Table 2: validation and training-set bpb, one array task per training order.
# Afterwards: python eval/bpb.py --print
set -euo pipefail
ORDERS=(ar reverse fixed_random random)
cd "${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source .venv/bin/activate
python eval/bpb.py --models "${ORDERS[$SLURM_ARRAY_TASK_ID]}"
