#!/bin/bash
# Train one any-order GPT. nanochat derives the rest of the recipe from the depth:
# at depth 24, width 1536, 8,352 steps of 1,048,576 tokens (8.8B tokens).
#   ORDER=random bash runs/train_anyorder.sh        # ar | reverse | fixed_random | random
# One order took about 40 h on two A100-80GB. RESUME_FROM_STEP=<step> continues
# from a saved checkpoint. Checkpoint: $NANOCHAT_BASE_DIR/base_checkpoints/anyorder_<order>_d24
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source .venv/bin/activate
ORDER="${ORDER:?set ORDER to ar, reverse, fixed_random or random}"
DEPTH="${DEPTH:-24}"
export OMP_NUM_THREADS=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-2}" -m scripts.base_train -- \
    --depth="$DEPTH" \
    --train-order="$ORDER" --fixed-order-seed=42 \
    --model-tag="anyorder_${ORDER}_d${DEPTH}" --run="${WANDB_RUN:-dummy}" \
    --device-batch-size="${DEVICE_BATCH_SIZE:-16}" \
    --save-every=2500 --resume-from-step="${RESUME_FROM_STEP:--1}" \
    --core-metric-every=-1 --sample-every=-1
