"""MAUVE of every sampled cell against the same 128 real texts (Table 1).

GPT-2-large features of the first 256 GPT-2 tokens, 25 k-means buckets, mean over
5 k-means seeds. Two further disjoint real sets are scored against the reference
in the same way: at 128 samples they, not 1.0, are the attainable ceiling.

Run after eval/sample.py, in an environment with `pip install mauve-text
transformers` (it does not import nanochat):
  python eval/mauve_matrix.py
Features are cached in eval/results/features/.
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys

import numpy as np

from common import ORDERS, RESULTS, print_matrix

MODEL, MAX_LEN, BATCH, BUCKETS, SEEDS = "gpt2-large", 256, 16, 25, (25, 26, 27, 28, 29)


def cells(results):
    """{name: (sample file, feature file)} for every file in <results>/samples."""
    paths = sorted(glob.glob(os.path.join(results, "samples", "*.json")))
    names = [os.path.basename(p)[:-len(".json")] for p in paths]
    return {n: (p, os.path.join(results, "features", n + ".npy")) for n, p in zip(names, paths)}


def featurize(results):
    """Compute the missing feature files."""
    import torch
    from mauve.utils import featurize_tokens_from_model, get_model, get_tokenizer
    os.makedirs(os.path.join(results, "features"), exist_ok=True)
    tok = get_tokenizer(MODEL)
    gpt2 = get_model(MODEL, tok, 0 if torch.cuda.is_available() else "cpu")
    for name, (path, cache) in cells(results).items():
        if os.path.exists(cache):
            continue
        with open(path, encoding="utf-8") as f:
            ids = [torch.LongTensor(tok.encode(t, truncation=True, max_length=MAX_LEN)) for t in json.load(f)]
        np.save(cache, featurize_tokens_from_model(gpt2, ids, BATCH, name=name).float().cpu().numpy())


def score(p, q):
    import mauve
    vals = [mauve.compute_mauve(p_features=p, q_features=q, num_buckets=BUCKETS, seed=s,
                                mauve_scaling_factor=5, verbose=False).mauve for s in SEEDS]
    return float(np.mean(vals)), float(np.std(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=RESULTS, help="folder that holds samples/")
    ap.add_argument("--features-only", action="store_true")
    args = ap.parse_args()
    if args.features_only:
        featurize(args.results)
        return
    if not all(os.path.exists(cache) for _, cache in cells(args.results).values()):
        # in its own process: torch and faiss (k-means) crash each other on macOS
        subprocess.run([sys.executable, os.path.abspath(__file__), "--features-only", "--results", args.results],
                       check=True)
    feats = {name: np.load(cache) for name, (_, cache) in cells(args.results).items()}
    ref = feats.pop("real")
    rows = {name: score(x, ref) for name, x in feats.items()}

    with open(os.path.join(args.results, "mauve.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cell", "mauve", "std_over_kmeans_seeds"])
        w.writerows([name, f"{mu:.6f}", f"{sd:.6f}"] for name, (mu, sd) in rows.items())
    print_matrix("MAUVE", {(m, o): rows[f"{m}__{o}"][0] for m in ORDERS for o in ORDERS if f"{m}__{o}" in rows})
    print("\nreal vs. real: " + ", ".join(f"{rows[k][0]:.3f}" for k in ("real_b", "real_c") if k in rows))


if __name__ == "__main__":
    main()
