"""Samples of the random CIFAR-10 model under several inference orders (Figure 1 and
the sample figure in the appendix).

Same class label (one per class) and the same sampling seed in each column, so
rows differ only in the order. EMA weights of checkpoint-best, cfg 1.0,
temperature 1.0, 64 generation steps, 100 diffusion steps: the settings of the
50k-sample FID evaluation.

  python analysis/gen_samples.py                         # rows: AR, random
  python analysis/gen_samples.py --orders mar raster reverse fixed_random

Output: analysis/results/samples_order.{pdf,png,npz}. Runs on a GPU if there is
one; otherwise the hard-coded .cuda() calls of the sampler are routed to the CPU
(slow, but fine for 10 images per order).
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

_THIS = os.path.dirname(os.path.abspath(__file__))
if _THIS not in sys.path:
    sys.path.insert(0, _THIS)

from common import build_eval_args, build_mar_ema  # noqa: E402

LABEL = {"raster": "AR", "mar": "random", "reverse": "reverse", "fixed_random": "fixed-random"}


def patch_cuda_to_cpu():
    """Route every hard-coded CUDA placement in the sampler to CPU."""
    torch.Tensor.cuda = lambda self, *a, **k: self
    _to = torch.Tensor.to

    def _to_cpu(self, *a, **k):
        a = tuple("cpu" if (isinstance(x, str) and x.startswith("cuda")) else x for x in a)
        if isinstance(k.get("device"), str) and k["device"].startswith("cuda"):
            k["device"] = "cpu"
        return _to(self, *a, **k)
    torch.Tensor.to = _to_cpu
    for name in ("arange", "randn", "rand", "tensor", "zeros", "ones", "full", "empty", "randint"):
        f = getattr(torch, name)

        def wrap(f=f):
            def g(*a, **k):
                if isinstance(k.get("device"), (str, torch.device)) and str(k["device"]).startswith("cuda"):
                    k["device"] = "cpu"
                return f(*a, **k)
            return g
        setattr(torch, name, wrap())
    torch.cuda.synchronize = lambda *a, **k: None
    torch.cuda.empty_cache = lambda *a, **k: None


def plot(images, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(next(iter(images.values())))
    fig, axes = plt.subplots(len(images), n, figsize=(0.62 * n + 0.8, 0.62 * len(images)), squeeze=False)
    for row, (order, imgs) in zip(axes, images.items()):
        for ax, img in zip(row, imgs):
            ax.imshow(img.transpose(1, 2, 0), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
        row[0].set_ylabel(LABEL[order], rotation=0, ha="right", va="center", fontsize=9)
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=200, bbox_inches="tight", pad_inches=0.02)
    print("saved", out + ".pdf", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", default="logs/cifar10_causal_mar_basemodel")
    p.add_argument("--orders", nargs="+", default=["raster", "mar"], choices=list(LABEL))
    p.add_argument("--n", type=int, default=10, help="images per order (one per class)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=os.path.join(_THIS, "results", "samples_order"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    device = torch.device(a.device)
    if device.type == "cpu":
        patch_cuda_to_cpu()
        torch.set_num_threads(os.cpu_count() or 1)
    args = build_eval_args(a.run_dir, "mar")
    model = build_mar_ema(args, device)
    labels = (torch.arange(a.n) % args.class_num).long().to(device)

    images = {}
    for order in a.orders:
        torch.manual_seed(a.seed)
        np.random.seed(a.seed)
        orders = model.sample_orders_by_mode(a.n, mode=order)
        t0 = time.time()
        with torch.no_grad():
            imgs = model.sample_tokens(bsz=a.n, num_iter=args.num_iter, cfg=1.0,
                                       labels=labels, temperature=1.0, orders=orders)
        imgs = ((imgs.float().cpu() / args.latent_scale + 1) / 2).clamp(0, 1)
        images[order] = (imgs.numpy() * 255).round().astype(np.uint8)       # [n, 3, 32, 32]
        print(f"[{order}] {a.n} images in {time.time() - t0:.0f}s", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out + ".npz", labels=labels.cpu().numpy(), **images)
    plot(images, a.out)


if __name__ == "__main__":
    main()
