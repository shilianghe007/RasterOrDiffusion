#!/bin/bash
#SBATCH --job-name=anyorder_samples
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --array=0-16
#SBATCH --output=logs/%x_%A_%a.out
# Table 1: samples of the 16 (training order, inference order) cells; task 16
# writes the real reference sets. Afterwards: python eval/mauve_matrix.py
set -euo pipefail
ORDERS=(ar reverse fixed_random random)
cd "${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source .venv/bin/activate
i=$SLURM_ARRAY_TASK_ID
if [ "$i" -eq 16 ]; then
    python eval/sample.py --real
else
    python eval/sample.py --model "${ORDERS[$((i / 4))]}" --order "${ORDERS[$((i % 4))]}"
fi
