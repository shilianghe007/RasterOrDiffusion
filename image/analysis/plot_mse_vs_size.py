"""Figure 3(a,d): teacher-forcing MSE vs training-set size, for the AR model (left)
and the random model (right). Reads the output of analysis/mse_vs_size.py.

  python analysis/plot_mse_vs_size.py                     # MAR-Tiny
  python analysis/plot_mse_vs_size.py --model mar_base    # MAR-Base (appendix)
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

_THIS = os.path.dirname(os.path.abspath(__file__))
SIZES = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 50000]
TICKS = ["256", "512", "1k", "2k", "4k", "8k", "16k", "32k", "50k"]
# masked fraction f -> generation steps averaged for it, light to dark
GROUPS = [(0.05, range(59, 64)), (0.25, range(46, 51)), (0.50, range(30, 35)),
          (0.75, range(14, 19)), (0.95, range(2, 5))]
RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
CAPACITY = {"mar_tiny": "MAR-Tiny 36M", "mar_base": "MAR-Base 206M"}


def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#c9c8c3")
    ax.tick_params(colors=MUTED, length=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(SIZES)
    ax.set_xticklabels(TICKS, color=INK, fontsize=8.5)
    ax.minorticks_off()
    ax.set_ylim(0.0008, 1.2)
    yticks = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1]
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{y:g}" for y in yticks], fontsize=8.5, color=INK)
    ax.set_xlabel("# training images (log)", color=MUTED, fontsize=9.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mar_tiny", choices=list(CAPACITY))
    ap.add_argument("--results_dir", default=os.path.join(_THIS, "results"))
    args = ap.parse_args()
    cap = args.model[len("mar_"):]
    z = np.load(os.path.join(args.results_dir, f"mse_vs_size_{cap}.npz"))

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7))
    for ax, order, name in zip(axes, ("raster", "mar"), ("AR model", "random model")):
        style(ax)
        for (f, steps), col in zip(GROUPS, RAMP):
            tr = [z[f"{order}_n{n}_train_mse"][list(steps)].mean() for n in SIZES]
            te = [z[f"{order}_n{n}_test_mse"][list(steps)].mean() for n in SIZES]
            ax.plot(SIZES, tr, "-", color=col, lw=1.8, marker="o", ms=4)
            ax.plot(SIZES, te, "--", color=col, lw=1.8, marker="o", ms=4, mfc="white", mew=1.2)
        ax.set_title(f"{name}, {CAPACITY[args.model]}", loc="left", color=INK, fontsize=10)
    axes[0].set_ylabel("teacher-forcing diffusion MSE", color=MUTED, fontsize=9.5)
    handles = [Line2D([], [], color=MUTED, lw=1.8, marker="o", ms=4),
               Line2D([], [], color=MUTED, lw=1.8, ls="--", marker="o", ms=4, mfc="white")]
    handles += [Line2D([], [], color=c, lw=3) for c in RAMP]
    fig.legend(handles, ["training images", "test images"] + [f"$f$ = {f:.2f}" for f, _ in GROUPS],
               ncol=7, frameon=False, fontsize=8.5, loc="upper center",
               bbox_to_anchor=(0.5, 0.995), columnspacing=1.3, handlelength=2)
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    out = os.path.join(args.results_dir, f"fig_mse_vs_size_{cap}")
    fig.savefig(out + ".pdf")
    fig.savefig(out + ".png", dpi=150)
    print("saved", out + ".pdf")


if __name__ == "__main__":
    main()
