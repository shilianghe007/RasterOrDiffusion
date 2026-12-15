# Text experiments: any-order GPT on ClimbMix

A 24-layer GPT of width 1536 whose token order is an input (`nanochat/gpt_anyorder.py`). Every training sequence is
permuted into the chosen order, and two learned embeddings tell the model the position of each input token and of the
token to predict, so a trained model can be evaluated and sampled under any order. The code is built on
[nanochat](https://github.com/karpathy/nanochat).

Orders: `ar`, `reverse`, `fixed_random` (one permutation shared by all sequences, `--fixed-order-seed=42`) and `random`
(a new permutation per sequence). The first token (BOS) stays first in every order, so bits per byte are comparable.

## Setup

```bash
cd text
uv sync --extra gpu
mkdir -p logs
bash runs/setup.sh          # ClimbMix shards (about 22 GB) and the tokenizer
```

Data, tokenizer and checkpoints go to `$NANOCHAT_BASE_DIR` (default `~/.cache/nanochat`). MAUVE needs its own
environment, because it does not share the dependencies of nanochat:

```bash
uv venv .venv-mauve --python 3.10
uv pip install -p .venv-mauve/bin/python mauve-text "transformers==4.45.2"
```

## Commands

```bash
sbatch runs/train_anyorder.sbatch                        # 4 runs of 8.8B tokens, about 40 h each on two A100-80GB
sbatch runs/eval_bpb.sbatch                              # Table 2: bits per byte, 4 x 4, and training-set bpb
.venv/bin/python eval/bpb.py --print                     #   print the matrix
sbatch runs/eval_samples.sbatch                          # Table 1: 128 samples of 256 tokens per cell, and real text
.venv-mauve/bin/python eval/mauve_matrix.py              #   MAUVE, 4 x 4
```

Without Slurm, `ORDER=random bash runs/train_anyorder.sh` trains one model, and the two `eval/` scripts take the
training and inference order as arguments. Results are written to `eval/results/`.

## Changes to nanochat

- `nanochat/gpt_anyorder.py` (new): the any-order model and its KV-cached sampler `generate_anyorder`.
- `scripts/base_train.py`: `--train-order` and `--fixed-order-seed`; `scripts/base_eval.py`: `--inference-order`.
- `nanochat/checkpoint_manager.py`, `nanochat/dataloader.py`, `nanochat/loss_eval.py`: support for the above.
- `scripts/sample_anyorder.py` (new): print samples for a prompt under any order.
  `scripts/verify_anyorder_kvcache.py` (new): the cached sampler gives the same tokens as the plain one.
- `eval/`, `runs/` (new): the evaluations and launchers listed above.
