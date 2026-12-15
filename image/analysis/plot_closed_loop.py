"""Response curves of the closed-loop injection experiment and the R-bar of
Table 3. Reads the output of analysis/closed_loop_inject.py.

Left: response R vs generation steps after the injection. Maps: R vs grid offset
from the injected cell (blank cells: offsets that no injection covers).
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_THIS = os.path.dirname(os.path.abspath(__file__))
ORDERS = ["mar", "fixed_random", "reverse", "raster"]
LABEL = {"mar": "random", "fixed_random": "fixed-random", "reverse": "reverse", "raster": "AR"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mar", help="training order of the model")
    ap.add_argument("--delta", default="0.05", help="kick size (the paper reports 0.05)")
    ap.add_argument("--results_dir", default=os.path.join(_THIS, "results"))
    a = ap.parse_args()
    data = {o: np.load(os.path.join(a.results_dir, f"cli_{a.model}_x_{o}.npz")) for o in ORDERS}

    print(f"{'order':<14}{'A':>8}{'Rbar':>8}")
    for o, z in data.items():
        R = [z[f"R_d{a.delta}_j{j}"] for j in z["inject_steps"]]
        print(f"{LABEL[o]:<14}{np.mean([r.sum() for r in R]):>8.1f}{np.mean([r.mean() for r in R]):>8.2f}")

    fig, axes = plt.subplots(1, 5, figsize=(19, 3.6), gridspec_kw={"width_ratios": [1.5, 1, 1, 1, 1]})
    for o, z in data.items():
        R = [z[f"R_d{a.delta}_j{j}"] for j in z["inject_steps"]]
        curve = np.full((len(R), max(map(len, R))), np.nan)
        for i, r in enumerate(R):
            curve[i, :len(r)] = r
        axes[0].plot(np.arange(1, curve.shape[1] + 1), np.nanmean(curve, 0), label=LABEL[o], lw=2)
    axes[0].axhline(1.0, color="k", ls=":", lw=1)
    axes[0].set_xlabel("generation steps after injection")
    axes[0].set_ylabel(r"response $R$ (units of the kick)")
    axes[0].legend(fontsize=8)

    vmax = max(z[f"relmap_d{a.delta}"].max() for z in data.values())
    for ax, (o, z) in zip(axes[1:], data.items()):
        m = z[f"relmap_d{a.delta}"]
        im = ax.imshow(np.ma.masked_where(m == 0, m), cmap="magma", vmin=0, vmax=vmax,
                       extent=[-7.5, 7.5, 7.5, -7.5])
        ax.plot(0, 0, "c+", ms=12, mew=2)
        ax.set_title(LABEL[o], fontsize=10)
        ax.set_xlabel(r"$\Delta$col")
        ax.set_ylabel(r"$\Delta$row")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    out = os.path.join(a.results_dir, f"fig_closed_loop_{a.model}")
    fig.savefig(out + ".pdf")
    fig.savefig(out + ".png", dpi=140)
    print("saved", out + ".pdf")


if __name__ == "__main__":
    main()
