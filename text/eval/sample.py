"""Samples for the MAUVE matrix (Table 1): 128 texts of 256 tokens per (training
order, inference order) cell, ancestral sampling at temperature 1, no top-k/top-p.

  python eval/sample.py --model random --order ar     # one cell
  python eval/sample.py --real                        # real text: the reference set and two
                                                      # further disjoint sets (the ceiling)

Writes eval/results/samples/<name>.json, a list of decoded texts in reading order.
"""
import argparse
import json
import os
import time

from common import MODEL_TAG, ORDERS, RESULTS

import torch

from nanochat.checkpoint_manager import load_model
from nanochat.common import autodetect_device_type, compute_init
from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit
from nanochat.tokenizer import get_tokenizer


def sample_cell(model, order, num_samples, gen_len, seed, bos_id):
    """Token ids in natural order, [num_samples][gen_len]."""
    rows, t0 = [], time.time()
    for i in range(num_samples):
        row = [None] * gen_len
        for offset, token in model.generate_anyorder([bos_id], gen_len, order_mode=order, temperature=1.0,
                                                     seed=seed + i, order_seed=seed + i, bos_token_id=bos_id):
            row[offset] = token
        assert None not in row, "the order did not cover every position"
        rows.append(row)
        if (i + 1) % 32 == 0:
            print(f"  {i + 1}/{num_samples} samples, {time.time() - t0:.0f}s", flush=True)
    return rows


def real_sets(tokenizer, num_samples, gen_len, device):
    """Three disjoint sets of consecutive chunks of the validation split."""
    assert num_samples % 16 == 0
    loader = tokenizing_distributed_data_loader_bos_bestfit(tokenizer, 16, gen_len, "val", device=device)
    # the loader reuses its buffers, so every batch has to be copied out
    rows = torch.cat([next(loader)[0].clone() for _ in range(3 * num_samples // 16)]).tolist()
    return {name: rows[k * num_samples:(k + 1) * num_samples] for k, name in enumerate(["real", "real_b", "real_c"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=ORDERS, help="training order")
    ap.add_argument("--order", choices=ORDERS, help="inference order")
    ap.add_argument("--real", action="store_true", help="write the real reference sets instead")
    ap.add_argument("--model-tag", default=MODEL_TAG, help="checkpoint tag; {order} is the training order")
    ap.add_argument("--num-samples", type=int, default=128)
    ap.add_argument("--gen-len", type=int, default=256)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    out = os.path.join(RESULTS, "samples")
    os.makedirs(out, exist_ok=True)
    tokenizer = get_tokenizer()

    if args.real:
        sets = real_sets(tokenizer, args.num_samples, args.gen_len, "cpu")
    else:
        if not (args.model and args.order):
            ap.error("give --model and --order, or --real")
        _, _, _, _, device = compute_init(autodetect_device_type())
        model, _, _ = load_model("base", device, phase="eval", model_tag=args.model_tag.format(order=args.model))
        sets = {f"{args.model}__{args.order}": sample_cell(
            model, args.order, args.num_samples, args.gen_len, args.seed, tokenizer.get_bos_token_id())}
    for name, rows in sets.items():
        path = os.path.join(out, f"{name}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump([tokenizer.decode(r) for r in rows], f)
        print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
