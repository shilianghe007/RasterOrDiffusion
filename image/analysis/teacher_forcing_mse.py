"""Teacher-forcing diffusion MSE, 4 x 4 matrix (training order x inference order)
on CIFAR-10 (Table 2).

Every position is predicted from its ground-truth prefix under the inference
order. 512 images x K = 32 stratified (t, eps) draws per token, one noise bank
shared by all cells, so every cell is paired.

  python analysis/teacher_forcing_mse.py            # test images
  python analysis/teacher_forcing_mse.py --train    # training images (column "Train loss")
"""
import argparse
import os
import sys

import numpy as np
import torch

_THIS = os.path.dirname(os.path.abspath(__file__))
if _THIS not in sys.path:
    sys.path.insert(0, _THIS)

from common import (build_eval_args, build_mar_ema, compute_z, data_tokens,  # noqa: E402
                    make_noise_bank, step_losses)

ORDERS = ["mar", "raster", "reverse", "fixed_random"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=ORDERS, choices=ORDERS,
                    help="rows: training orders")
    ap.add_argument("--orders", nargs="+", default=ORDERS, choices=ORDERS,
                    help="columns: inference orders")
    ap.add_argument("--train", action="store_true", help="score training images instead of test images")
    ap.add_argument("--run_dir", default="logs/cifar10_causal_{order}_basemodel",
                    help="run directory of each model; {order} is its training order")
    ap.add_argument("--data_path", default="./data/cifar10")
    ap.add_argument("--num_images", type=int, default=512)
    ap.add_argument("--K", type=int, default=32, help="noise draws per token")
    ap.add_argument("--out_dir", default=os.path.join(_THIS, "results"))
    args = ap.parse_args()
    device = torch.device("cuda")
    os.makedirs(args.out_dir, exist_ok=True)
    split = "train" if args.train else "test"

    toks = None
    for train_order in args.models:
        model = build_mar_ema(build_eval_args(args.run_dir.format(order=train_order), train_order), device)
        if toks is None:                      # data and noise bank, shared by all cells
            toks, labs = data_tokens(model, args.data_path, args.num_images, device, train=args.train)
            toks, labs = toks.to(device), labs.to(device)
            T = model.diffloss.train_diffusion.num_timesteps
            bank_t, bank_e = make_noise_bank(toks.shape[0], toks.shape[1], toks.shape[2],
                                             args.K, T, device, seed=0)
        row = {}
        for order in args.orders:
            torch.manual_seed(0)
            np.random.seed(0)
            reveal = model._reveal_from_orders(model.sample_orders_by_mode(toks.shape[0], mode=order))
            z = compute_z(model, toks, labs, reveal)
            out = step_losses(model, z, toks, reveal, bank_t, bank_e)
            row[f"{order}_mse"] = out["mse"].float().mean(0).cpu().numpy()     # per generation step
            row[f"{order}_vlb"] = out["vb"].float().mean(0).cpu().numpy()
            print(f"[{split}] {train_order} model x {order} order: MSE {row[f'{order}_mse'].mean():.4f}",
                  flush=True)
        np.savez(os.path.join(args.out_dir, f"tf_mse_{split}_{train_order}.npz"), **row)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
