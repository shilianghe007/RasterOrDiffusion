"""Teacher-forcing bits per byte (Table 2): validation bpb of every model under
every inference order, and training-set bpb under the model's own order.

The batch is permuted into the inference order by the model itself
(`model.config.train_order`), exactly as in training, so slot s predicts the
(s+1)-th token of the order from the first s+1 tokens. Every cell is evaluated on
the same 21M tokens (40 x 524,288) with BOS-aligned best-fit packing.

Training-set bpb uses 64 row groups drawn uniformly (seed 0) from the training
shards that all four models consumed completely. Those are shards 0..188 for the
8,352 steps x 1,048,576 tokens of runs/train_anyorder.sh; set --train-shard-hi if
you trained on fewer shards.

  python eval/bpb.py --models ar          # one row per job, then
  python eval/bpb.py --print              # the matrix from eval/results/bpb_*.csv
"""
import argparse
import csv
import glob
import math
import os
import random

from common import MODEL_TAG, ORDERS, RESULTS, print_matrix

import pyarrow.parquet as pq
import torch

import nanochat.dataloader as dl
from nanochat.checkpoint_manager import load_model
from nanochat.common import autodetect_device_type, compute_init
from nanochat.dataset import list_parquet_files
from nanochat.tokenizer import get_token_bytes


@torch.inference_mode()
def eval_bpb(model, batches, token_bytes, seed=1234):
    """Summed cross-entropy over summed byte length of the targets; special
    tokens (byte length 0) are excluded, as in nanochat.loss_eval.evaluate_bpb."""
    torch.manual_seed(seed)                 # the "random" order draws its permutations from the global RNG
    nats, nbytes = 0.0, 0
    for x, y in batches:
        loss, target = model(x, y, loss_reduction="none")                  # (B, T), (B, T)
        keep = target >= 0
        b = torch.where(keep, token_bytes[torch.where(keep, target, 0)], 0)
        nats += (loss.float() * (b > 0)).sum(dim=1).cpu().double().sum().item()
        nbytes += b.sum().item()
    return nats / (math.log(2) * nbytes)


def sampled_document_batches(shard_hi, num_rowgroups, seed):
    """Replacement for nanochat.dataloader._document_batches that reads a uniform
    sample of row groups from training shards 0..shard_hi."""
    paths = list_parquet_files()[:-1]                                      # the last shard is the validation split
    assert shard_hi < len(paths), f"only {len(paths)} training shards on disk, see --train-shard-hi"
    pool = [(i, rg) for i in range(shard_hi + 1)
            for rg in range(pq.ParquetFile(paths[i]).metadata.num_row_groups)]
    picked = sorted(random.Random(seed).sample(pool, min(num_rowgroups, len(pool))))
    print(f"sampled {len(picked)} of {len(pool)} training row groups", flush=True)

    def _document_batches(split, resume_state_dict, tokenizer_batch_size, **_ignored):
        epoch = 1
        while True:
            for i, rg in picked:
                batch = pq.ParquetFile(paths[i]).read_row_group(rg).column("text").to_pylist()
                for s in range(0, len(batch), tokenizer_batch_size):
                    yield batch[s:s + tokenizer_batch_size], (i, rg, epoch)
            epoch += 1
    return _document_batches


def load_batches(tokenizer, batch_size, seq_len, split, steps, device):
    loader = dl.tokenizing_distributed_data_loader_bos_bestfit(tokenizer, batch_size, seq_len, split, device=device)
    return [tuple(t.clone() for t in next(loader)) for _ in range(steps)]


def print_table():
    val, train = {}, {}
    for path in sorted(glob.glob(os.path.join(RESULTS, "bpb_*.csv"))):
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                val[(r["train_order"], r["inference_order"])] = float(r["val_bpb"])
                if r["train_bpb"]:
                    train[r["train_order"]] = float(r["train_bpb"])
    print_matrix("validation bpb", val)
    print("\ntraining-set bpb under the training order: " + ", ".join(f"{m} {v:.3f}" for m, v in train.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=ORDERS, choices=ORDERS, help="training orders to evaluate")
    ap.add_argument("--model-tag", default=MODEL_TAG, help="checkpoint tag; {order} is the training order")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--eval-tokens", type=int, default=40 * 524288)
    ap.add_argument("--train-shard-hi", type=int, default=188, help="last completely consumed training shard")
    ap.add_argument("--num-rowgroups", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0, help="seed of the row-group sample")
    ap.add_argument("--print", action="store_true", help="print the matrix of the finished models and exit")
    args = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    if args.print:
        print_table()
        return

    _, _, _, world_size, device = compute_init(autodetect_device_type())
    assert world_size == 1, "single-device script"
    token_bytes = get_token_bytes(device=device)
    val_batches = train_batches = None
    for m in args.models:
        model, tokenizer, meta = load_model("base", device, phase="eval", model_tag=args.model_tag.format(order=m))
        if val_batches is None:                                            # shared by all models and orders
            T = meta["model_config"]["sequence_len"]
            steps = args.eval_tokens // (args.batch_size * T)
            val_batches = load_batches(tokenizer, args.batch_size, T, "val", steps, device)
            original = dl._document_batches
            dl._document_batches = sampled_document_batches(args.train_shard_hi, args.num_rowgroups, args.seed)
            train_batches = load_batches(tokenizer, args.batch_size, T, "train", steps, device)
            dl._document_batches = original
        rows = []
        for o in ORDERS:
            model.config.train_order = o
            val = eval_bpb(model, val_batches, token_bytes)
            train = eval_bpb(model, train_batches, token_bytes) if o == m else None
            print(f"[{m} model | {o} order] val bpb {val:.4f}" + (f"  train bpb {train:.4f}" if o == m else ""), flush=True)
            rows.append([m, o, f"{val:.6f}", f"{train:.6f}" if o == m else ""])
        with open(os.path.join(RESULTS, f"bpb_{m}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["train_order", "inference_order", "val_bpb", "train_bpb"])
            w.writerows(rows)
        del model
    print_table()


if __name__ == "__main__":
    main()
