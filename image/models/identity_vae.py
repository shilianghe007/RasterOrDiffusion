"""Identity VAE used when training directly in pixel space.

Mirrors the minimal surface of `models.vae.AutoencoderKL` that
`main_mar.py` / `engine_mar.py` depend on:
  * `.encode(x)` returns an object with a `.sample()` method.
  * `.decode(z)` returns a tensor shaped like the image input.

Pixels are expected to be already normalized (e.g. to [-1, 1] by the
data transform); this module does no further scaling — the caller is
responsible for `args.latent_scale`.
"""
import torch.nn as nn


class _IdentityPosterior:
    def __init__(self, x):
        self._x = x

    def sample(self):
        return self._x


class IdentityVAE(nn.Module):
    def __init__(self):
        super().__init__()

    def encode(self, x):
        return _IdentityPosterior(x)

    def decode(self, z):
        return z
