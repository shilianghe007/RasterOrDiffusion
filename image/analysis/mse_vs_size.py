"""Teacher-forcing diffusion MSE vs training-set size, split by masked fraction
(Figure 3a,d).

For every run of the training-set-size sweep (AR and random order, n = 256 ..
32768, plus the full-data n = 50000 models) every token is scored under the
model's OWN order distribution (raster prefix for AR, a fresh random order for
random) with the real tokens as context. A token predicted at generation step k
sees k tokens, i.e. a masked fraction f = 1 - k/N. Train MSE uses images the run
was trained on (the first 512 indices of its nested subset; all 256 for n=256),
test MSE uses the first 512 CIFAR-10 test images. One shared (t, eps) noise bank
makes every comparison paired.

Output: analysis/results/mse_vs_size_<capacity>.npz with keys
{order}_n{n}_{train,test}_{mse,vb}: means per generation step, shape [N].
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

SIZES = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 50000]
ORDERS = ["raster", "mar"]
NEVAL, K = 512, 32


def run_dir(logs, order, n, cap):
    """Run directory written by scripts/train_{orders,subsets}_cifar10.sbatch."""
    if n == 50000:
        return os.path.join(logs, f"cifar10_causal_{order}_{cap}model")
    return os.path.join(logs, f"cifar10_causal_{order}_n{n}_{cap}")


@torch.no_grad()
def per_step_losses(model, order, toks, labs, bank_t, bank_e, bsz=256):
    out_mse, out_vb = [], []
    for s in range(0, toks.shape[0], bsz):
        tok, lab = toks[s:s + bsz].cuda(), labs[s:s + bsz].cuda()
        torch.manual_seed(1000 + s)
        reveal = model._reveal_from_orders(model.sample_orders_by_mode(tok.shape[0], mode=order))
        z = compute_z(model, tok, lab, reveal)
        o = step_losses(model, z, tok, reveal, bank_t[s:s + bsz], bank_e[s:s + bsz])
        out_mse.append(o["mse"].float().cpu())
        out_vb.append(o["vb"].float().cpu())
    return torch.cat(out_mse).mean(0).numpy(), torch.cat(out_vb).mean(0).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orders", nargs="+", default=ORDERS, choices=ORDERS,
                    help="which trained models to score (by training order)")
    ap.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    ap.add_argument("--model", default="mar_tiny", choices=["mar_tiny", "mar_base"])
    ap.add_argument("--logs", default="logs", help="folder of the run directories")
    ap.add_argument("--data_path", default="./data/cifar10")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    device = torch.device("cuda")
    cap = args.model[len("mar_"):]                      # mar_tiny -> tiny
    out_path = args.out or os.path.join(_THIS, "results", f"mse_vs_size_{cap}.npz")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    res = dict(np.load(out_path)) if os.path.exists(out_path) else {}
    train_tok = None
    for order in args.orders:
        for n in args.sizes:
            key = f"{order}_n{n}"
            if f"{key}_test_mse" in res:
                print(f"[skip] {key} already done", flush=True)
                continue
            rdir = run_dir(args.logs, order, n, cap)
            model = build_mar_ema(build_eval_args(rdir, order, args.model), device)
            if train_tok is None:                       # data and noise bank, shared by all runs
                train_tok, train_lab = data_tokens(model, args.data_path, 50000, device, train=True)
                test_tok, test_lab = data_tokens(model, args.data_path, NEVAL, device, train=False)
                T = model.diffloss.train_diffusion.num_timesteps
                bank_t, bank_e = make_noise_bank(NEVAL, train_tok.shape[1], train_tok.shape[2],
                                                 K, T, device, seed=0)
            # the full-data models have no subset file; score them on the images of the largest subset
            sub_dir = run_dir(args.logs, order, 32768, cap) if n == 50000 else rdir
            idx = np.load(os.path.join(sub_dir, "subset_indices.npy"))[:NEVAL]
            m_tr, v_tr = per_step_losses(model, order, train_tok[idx], train_lab[idx], bank_t, bank_e)
            m_te, v_te = per_step_losses(model, order, test_tok, test_lab, bank_t, bank_e)
            res[f"{key}_train_mse"], res[f"{key}_train_vb"] = m_tr, v_tr
            res[f"{key}_test_mse"], res[f"{key}_test_vb"] = m_te, v_te
            np.savez(out_path, **res)
            print(f"[{key:14s}] train MSE {m_tr.mean():.4f} | test MSE {m_te.mean():.4f} "
                  f"| {len(idx)} training images", flush=True)
            del model
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
