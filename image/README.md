# Image experiments: causal MAR on CIFAR-10

A causal Transformer (`models/mar_causal.py`) trained directly on pixels. A 32 x 32 image is split into 64 patches of
4 x 4 pixels; the patches are permuted into the chosen order, every position predicts the next patch of that order, and
a small diffusion head (`models/diffloss.py`) models each patch. The position of the patch to predict is given to the
model, so a trained model can be evaluated and sampled under any order. MAR-Base has 24 layers of width 768 (206M
parameters), MAR-Tiny 12 layers of width 384 (36M). The code is built on [MAR](https://github.com/LTH14/mar).

Orders (`--train_order` for training, `--eval_order` for sampling): `mar` = random (a new permutation per sample),
`raster` = AR, `reverse`, `fixed_random` (one permutation shared by all samples, `--fixed_order_seed 42`).

## Setup

```bash
cd image
conda env create -f environment.yaml
conda activate mar
mkdir -p logs
```

CIFAR-10 is downloaded to `data/cifar10` on first use. FID uses the CIFAR-10 training-set statistics of torch-fidelity.
The launchers in `scripts/` are Slurm jobs for one GPU per task; submit them from this folder, or copy the `torchrun` /
`python` command out of them.

## Commands

Train the four MAR-Base models, then run the evaluations in any order:

```bash
sbatch scripts/train_orders_cifar10.sbatch          # 4 runs: logs/cifar10_causal_<order>_basemodel
sbatch scripts/eval_matrix_fid_cifar10.sbatch       # Table 1: FID of 50k samples, 4 x 4
sbatch scripts/teacher_forcing_mse_cifar10.sbatch   # Table 2: teacher-forcing MSE, 4 x 4, and training-set MSE
sbatch scripts/closed_loop_cifar10.sbatch           # Table 3: shift accumulation of the random model
python analysis/gen_samples.py                      # samples of the random model under AR and random order
```

Teacher-forcing MSE against the training-set size, MAR-Tiny (Figure 3(a,d)):

```bash
sbatch scripts/train_subsets_cifar10.sbatch                                # 256 ... 32768 images, AR and random
MODEL=mar_tiny sbatch --array=0,1 scripts/train_orders_cifar10.sbatch      # all 50000 images
sbatch scripts/mse_vs_size_cifar10.sbatch
```

FIDs are appended to `fid_results.txt` in each run directory. Everything else is written to `analysis/results/`.

## Files

- `main_mar.py`, `engine_mar.py`: training, sampling and FID. `configs/`: dataset presets.
- `models/mar_causal.py`: the any-order causal model. `models/diffloss.py`, `diffusion/`: the diffusion head.
- `analysis/teacher_forcing_mse.py`: diffusion MSE with ground-truth context. All cells use the same 512 images and the
  same 32 noise draws per patch.
- `analysis/closed_loop_inject.py`, `analysis/plot_closed_loop.py`: two rollouts share the order and all sampling noise;
  one patch gets a small kick, and R-bar is the mean deviation of the later patches in units of the kick.
- `analysis/mse_vs_size.py`, `analysis/plot_mse_vs_size.py`: the training-set-size sweep.
- `analysis/common.py`: checkpoint loading and the paired diffusion loss used by all of the above.
