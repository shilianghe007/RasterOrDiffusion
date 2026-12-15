"""Per-dataset default hyperparameters for MAR training.

Flow: main_mar.py parses --dataset first, then does
    parser.set_defaults(**DATASET_CONFIGS[args.dataset])
before the final parse, so values here act as the baseline while any
CLI flag the user passes still wins.

Only keys that correspond to an argparse `dest` in main_mar.py belong
here; adding unrelated keys will silently do nothing.
"""

# ImageNet 256 + KL-16 VAE. Matches the repo's original defaults so that
# existing runs are unaffected when --dataset is omitted.
IMAGENET_CONFIG = {
    "img_size": 256,
    "class_num": 1000,
    "pixel_space": 0,
    "vae_path": "pretrained_models/vae/kl16.ckpt",
    "vae_embed_dim": 16,
    "vae_stride": 16,
    "patch_size": 1,
    # 1/std of KL-16 ImageNet latents; see original MAR codebase.
    "latent_scale": 0.2325,
    "buffer_size": 64,
    "model": "mar_large",
    "num_iter": 64,
    "data_path": "./data/imagenet",
    "warmup_epochs": 100,
}

# CIFAR-10 pixel-space training: no VAE, 4x4 pixel patches → 8x8 = 64
# tokens per image, each token a flattened RGB patch (3 * 16 = 48 dims).
CIFAR10_CONFIG = {
    "img_size": 32,
    "class_num": 10,
    "pixel_space": 1,
    "vae_path": "",              # unused when pixel_space=1
    "vae_embed_dim": 3,          # RGB channels
    "vae_stride": 1,             # no VAE downsampling
    "patch_size": 4,             # 4x4 pixel patch per token
    # Pixels normalized to [-1, 1] have std ≈ 0.5; factor 1.0 keeps data in
    # that range (standard for DDPM/EDM-style CIFAR training). Retune if
    # the diffusion loss looks mis-scaled.
    "latent_scale": 1.0,
    "buffer_size": 16,
    "model": "mar_base",
    "num_iter": 64,              # == seq_len; same reveal budget as ImageNet
    "data_path": "./data/cifar10",
    "warmup_epochs": 20,
}

DATASET_CONFIGS = {
    "imagenet": IMAGENET_CONFIG,
    "cifar10": CIFAR10_CONFIG,
}
