"""Names shared by the evaluation scripts."""
import os
import sys

_THIS = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_THIS)
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

ORDERS = ["random", "ar", "reverse", "fixed_random"]          # row / column order of the tables
NAME = {"random": "random", "ar": "AR", "reverse": "reverse", "fixed_random": "fixed-random"}
MODEL_TAG = "anyorder_{order}_d24"                            # checkpoint tag written by runs/train_anyorder.sh
RESULTS = os.path.join(_THIS, "results")


def print_matrix(title, cells, fmt="{:.3f}"):
    """cells[(training order, inference order)] -> value; missing cells print as '-'."""
    print(f"\n{title} (rows: training order, columns: inference order)")
    print(f"{'':14s}" + "".join(f"{NAME[o]:>14s}" for o in ORDERS))
    for m in ORDERS:
        row = [fmt.format(cells[(m, o)]) if (m, o) in cells else "-" for o in ORDERS]
        print(f"{NAME[m]:14s}" + "".join(f"{v:>14s}" for v in row))
