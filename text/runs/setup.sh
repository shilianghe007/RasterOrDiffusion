#!/bin/bash
# Data and tokenizer, once per machine: 210 ClimbMix training shards (the 24-layer
# runs read about 190 of them in a single pass) plus the validation shard, about
# 22 GB, and a 32,768-token BPE tokenizer trained on the first 2B characters.
#   bash runs/setup.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source .venv/bin/activate
python -m nanochat.dataset -n "${NUM_SHARDS:-210}"
python -m scripts.tok_train --max-chars=2000000000 --vocab-size=32768
