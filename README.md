# Raster or Random? Let the Data Decide

**ICLR 2027** | [arXiv](https://arxiv.org/abs/2612.26031) | [Project page](https://shilianghe007.github.io/raster-or-random/)

Lianghe Shi\*, GuangChen Li\*, Huijie Zhang, Yixuan Jia, Qing Qu (University of Michigan; \* joint first authors)

![Teaser](assets/teaser.png)

Autoregressive and masked diffusion models generate tokens in different orders. We make the order the only variable:
one causal Transformer takes the token order as an explicit input, so the training order and the inference order can be
set independently. The autoregressive (AR) order wins on language, the random order wins on images, and the two stages
explain why: random training orders act as data augmentation on images but not on text, and scattered inference orders
prevent shifts from accumulating along the generation.

## Contents

| folder | experiments | built on |
|---|---|---|
| [`image/`](image) | CIFAR-10 in pixel space, causal MAR with a per-token diffusion head | [MAR](https://github.com/LTH14/mar) |
| [`text/`](text) | ClimbMix, 24-layer GPT with any-order training and generation | [nanochat](https://github.com/karpathy/nanochat) |

The code of the synthetic experiments (linear dynamical systems) will be added in a separate folder.

The two folders are independent, with their own environments. Their READMEs give the setup and the commands.

## Which script makes which result

| paper | code |
|---|---|
| Table 1, ClimbMix (MAUVE) | `text/runs/eval_samples.sbatch`, then `text/eval/mauve_matrix.py` |
| Table 1, CIFAR-10 (FID) | `image/scripts/eval_matrix_fid_cifar10.sbatch` |
| Table 2, CIFAR-10 (teacher-forcing MSE) | `image/scripts/teacher_forcing_mse_cifar10.sbatch` |
| Table 2, ClimbMix (bits per byte) | `text/runs/eval_bpb.sbatch` |
| Table 3, CIFAR-10 (shift accumulation) | `image/scripts/closed_loop_cifar10.sbatch` |
| Figure 1, CIFAR-10 samples | `image/analysis/gen_samples.py` |
| Figure 3(a,d), MSE vs. training-set size | `image/scripts/mse_vs_size_cifar10.sbatch` |

## Names of the orders

| paper | `image/` | `text/` |
|---|---|---|
| random | `mar` | `random` |
| AR | `raster` | `ar` |
| reverse | `reverse` | `reverse` |
| fixed-random | `fixed_random` | `fixed_random` |

Fixed-random is one random permutation shared by all samples (seed 42 in both folders).

## Citation

```bibtex
@inproceedings{shi2026rasterorrandom,
  title={Raster or Random? Let the Data Decide},
  author={Shi, Lianghe and Li, GuangChen and Zhang, Huijie and Jia, Yixuan and Qu, Qing},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2027}
}
```

## License

MIT. `image/` is derived from MAR and `text/` from nanochat, both MIT; their license files are kept in the two folders.
