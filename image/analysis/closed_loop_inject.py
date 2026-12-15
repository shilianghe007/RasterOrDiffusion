"""Closed-loop error injection: the model-free measurement of propagation.

Two rollouts share EVERYTHING -- the generation order and the per-step diffusion
noise -- except that at generation step j the perturbed run adds a small
isotropic kick to the sampled token: x'_j = x_j + delta * std(pos_j) * eps.
A small kick measures the LINEAR response (the Jacobian gain of the rollout),
which is what the propagation coefficient actually is; a large kick would fold
in the nonlinear regime. Every later difference between the two trajectories is
therefore caused by that one perturbation, and it includes the full compounding
a real rollout suffers (error -> context -> next token -> ...). Sweeping delta
checks linearity: R(dstep) must be delta-independent while the response is
linear. delta=0 is run as a control and must give exactly zero divergence.

Common random numbers make this cheap: without shared noise the two rollouts
would differ everywhere from independent sampling and the signal would drown.
Implemented by wrapping diffloss.sample so call #t is seeded with base+t (the
loop draws randomness nowhere else), so the two runs are bit-identical up to
step j and diverge only through the context.

Outputs per (model, order):
  * kick    -- size of the injected error itself (data-std units)
  * R(dstep) -- downstream divergence / kick, vs steps since injection
                (decaying = self-correcting, flat = persistent, rising = amplifying)
  * A       -- sum of R over downstream steps, one value per injection step
  * Rbar    -- mean of R over downstream steps, one value per injection step;
               its average over injection steps is the R-bar of Table 3
  * rel_map -- divergence in RELATIVE grid coordinates (drow, dcol) around the
               injected cell: WHERE the error travels, valid for scatter orders
               too (absolute maps are meaningless when every sample has its own
               permutation)
"""
import argparse
import os
import sys

import numpy as np
import torch

_THIS = os.path.dirname(os.path.abspath(__file__))
if _THIS not in sys.path:
    sys.path.insert(0, _THIS)

from common import build_eval_args, build_mar_ema, data_tokens  # noqa: E402

ORDERS = ["mar", "raster", "reverse", "fixed_random"]
GRID = 8


class SeededSample:
    """Wrap diffloss.sample: call #t is seeded base+t so two rollouts share all
    diffusion noise; at inject_step the drawn token gets a small additive kick."""

    def __init__(self, orig, base, inject_step=None, kick=None):
        self.orig, self.base = orig, base
        self.inject_step, self.kick = inject_step, kick
        self.t = 0

    def __call__(self, z, temperature=1.0, cfg=1.0):
        s = self.base + self.t
        torch.manual_seed(s)
        torch.cuda.manual_seed_all(s)
        out = self.orig(z, temperature, cfg)
        if self.inject_step is not None and self.t == self.inject_step:
            out = out + self.kick                      # [B, token_dim]
        self.t += 1
        return out


@torch.no_grad()
def rollout(model, orig_sample, orders, labels, base, inject_step=None,
            kick=None):
    model.diffloss.sample = SeededSample(orig_sample, base, inject_step, kick)
    with torch.cuda.amp.autocast():
        imgs = model.sample_tokens(bsz=orders.size(0), num_iter=64, cfg=1.0,
                                   labels=labels, temperature=1.0,
                                   orders=orders)
    model.diffloss.sample = orig_sample
    return model.patchify(imgs).float()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mar", choices=ORDERS,
                   help="training order of the model (the paper uses the random-order model, mar)")
    p.add_argument("--run_dir", default="logs/cifar10_causal_{order}_basemodel",
                   help="run directory of the model; {order} is its training order")
    p.add_argument("--data_path", default="./data/cifar10")
    p.add_argument("--bsz", type=int, default=128)
    p.add_argument("--batches", type=int, default=2)
    p.add_argument("--inject-steps", type=int, nargs="+",
                   default=[0, 8, 16, 24, 32, 40, 48, 56])
    p.add_argument("--deltas", type=float, nargs="+", default=[0.05, 0.2],
                   help="kick size in per-position data-std units")
    p.add_argument("--suffix", default="", help="npz name suffix")
    p.add_argument("--out-dir", default=os.path.join(_THIS, "results"))
    p.add_argument("--orders", nargs="+", default=ORDERS, choices=ORDERS,
                   help="generation orders to run (default: all)")
    args = p.parse_args()
    device = torch.device("cuda")

    eargs = build_eval_args(args.run_dir.format(order=args.model), args.model)
    model = build_mar_ema(eargs, device)
    n_cls = eargs.class_num
    orig_sample = model.diffloss.sample
    data, _ = data_tokens(model, args.data_path, 10000, device, train=False)
    sd = data.std(0).to(device)                                  # [64, 48]
    N = data.shape[1]

    for order in args.orders:
        acc = {(d, j): [] for d in args.deltas for j in args.inject_steps}
        rel = {d: np.zeros((2 * GRID - 1, 2 * GRID - 1)) for d in args.deltas}
        relw = {d: np.zeros((2 * GRID - 1, 2 * GRID - 1)) for d in args.deltas}
        ctrl = []
        for b in range(args.batches):
            torch.manual_seed(4000 + b)
            labels = (torch.arange(args.bsz) % n_cls).long().to(device)
            # ONE order draw per batch, reused by the baseline and every
            # perturbed run: within a pair the order is identical, across
            # pairs (and batches) random orders differ.
            orders = model.sample_orders_by_mode(args.bsz, mode=order)
            reveal = torch.flip(orders, dims=[-1]).long()        # [B, N]
            base = 10_000_000 + b * 100_000
            ref = rollout(model, orig_sample, orders, labels, base)
            # delta=0 control: must reproduce the baseline exactly.
            zero = rollout(model, orig_sample, orders, labels, base,
                           inject_step=args.inject_steps[0],
                           kick=torch.zeros(args.bsz, ref.shape[-1],
                                            device=device))
            ctrl.append(float((zero - ref).abs().max()))
            gen = torch.Generator(device="cpu").manual_seed(900 + b)
            for j in args.inject_steps:
                pos_j = reveal[:, j]                              # [B]
                eps = torch.randn(args.bsz, ref.shape[-1], generator=gen)
                eps = eps.to(device)
                for d in args.deltas:
                    kick = d * sd[pos_j] * eps                    # [B, tok_dim]
                    alt = rollout(model, orig_sample, orders, labels, base,
                                  inject_step=j, kick=kick)
                    # per-position divergence in data-std units, then indexed
                    # by generation step
                    diff = ((alt - ref) / sd).pow(2).mean(-1).sqrt()
                    dstep = torch.gather(diff, 1, reveal)         # [B, N]
                    acc[(d, j)].append(dstep.cpu())
                    w = (dstep[:, j + 1:] / d).cpu()
                    pk = reveal[:, j + 1:]
                    dr = (pk // GRID - (pos_j // GRID).unsqueeze(1)
                          + GRID - 1).cpu()
                    dc = (pk % GRID - (pos_j % GRID).unsqueeze(1)
                          + GRID - 1).cpu()
                    np.add.at(rel[d], (dr.numpy().ravel(), dc.numpy().ravel()),
                              w.numpy().ravel())
                    np.add.at(relw[d], (dr.numpy().ravel(), dc.numpy().ravel()),
                              np.ones(w.numel()))
                print(f"  [{args.model} x {order}] j={j} "
                      + " ".join(
                          f"d{d}: R1 {torch.cat(acc[(d, j)])[:, j + 1].mean() / d:.3f}"
                          f" Rend {torch.cat(acc[(d, j)])[:, -1].mean() / d:.3f}"
                          for d in args.deltas), flush=True)

        res = {"ctrl_max_abs": np.array(ctrl)}
        for d in args.deltas:
            A, Rbar = [], []
            for j in args.inject_steps:
                c = torch.cat(acc[(d, j)]).mean(0).numpy()        # [N] by step
                R = c[j + 1:] / d                                  # kick = d
                res[f"R_d{d}_j{j}"] = R
                if len(R):
                    A.append(R.sum())
                    Rbar.append(R.mean())
            res[f"A_d{d}"] = np.array(A)
            res[f"Rbar_d{d}"] = np.array(Rbar)
            res[f"relmap_d{d}"] = np.divide(rel[d], np.maximum(relw[d], 1))
            first = np.mean([res[f"R_d{d}_j{j}"][:8].mean()
                             for j in args.inject_steps
                             if len(res[f"R_d{d}_j{j}"]) >= 8])
            last = np.mean([res[f"R_d{d}_j{j}"][-8:].mean()
                            for j in args.inject_steps
                            if len(res[f"R_d{d}_j{j}"]) >= 8])
            print(f"[{args.model} x {order}] delta {d}: R(first8) {first:.3f} "
                  f"R(last8) {last:.3f} A {np.mean(A):.2f} Rbar {np.mean(Rbar):.2f} "
                  f"| ctrl max|diff| {max(ctrl):.2e}", flush=True)
        os.makedirs(args.out_dir, exist_ok=True)
        np.savez(os.path.join(args.out_dir,
                              f"cli{args.suffix}_{args.model}_x_{order}.npz"),
                 inject_steps=np.array(args.inject_steps),
                 deltas=np.array(args.deltas), **res)
    print("CLI_MODEL_DONE", flush=True)


if __name__ == "__main__":
    main()
