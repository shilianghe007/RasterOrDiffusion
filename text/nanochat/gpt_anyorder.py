"""
GPT model with any-order training/inference support.

This file is a modification of `nanochat.gpt`, with all of the existing
architecture preserved (RoPE, GQA, FA3 causal attention, smear, value
embeddings, x0 / resid lambdas, backout, ...). Only the additions below are
specific to any-order:

  * Two new learnable absolute position embeddings on top of RoPE:
      - token_pos_embed[j]:  PE for "this token's natural position is j",
                             added to the input embedding stream.
      - target_pos_embed[j]: PE for "this slot's output predicts natural
                             position j" (the per-slot target hint), also
                             added to the input embedding stream.
    RoPE continues to encode the *sequence-slot* relative position; the new
    embeddings encode "natural position" and "next predicted position".

  * A `fixed_order` buffer (a global random permutation of [0, sequence_len),
    seeded by GPTConfig.fixed_order_seed) used by the "fixed_random" mode.
    For segments shorter than sequence_len, a sub-permutation is derived
    deterministically by filtering `fixed_order` to entries < L.

  * A reorder pass inside forward(). For each segment to reorder, a
    permutation is sampled per the configured train_order mode and (idx,
    targets) are rearranged so the model is supervised on
    "predict the natural-position-pi[j+1]-th token at slot j".

Train order modes:
  * "ar"           : forward order (no reorder; the new PEs are zero-init so
                     this is initially equivalent to gpt.GPT).
  * "reverse"      : reverse the segment.
  * "fixed_random" : every batch/segment uses the same permutation, derived
                     from `fixed_order` truncated to the segment length.
  * "random"       : every (batch, segment) gets an independent random perm.

Loss-mask convention:
  forward() optionally accepts `loss_mask` of shape (B, T+1) (full
  conversation mask including the position BEYOND the input view, supplied
  by the SFT dataloader). When present:
    - Reorder is applied *only* inside contiguous mask=1 spans; outside
      spans pi is identity (the prompt area stays in natural order).
    - After reorder, target=-1 wherever loss_mask at the predicted natural
      position is 0 (mirrors the original SFT semantics: a slot is loss-
      bearing iff the token it predicts is mask=1).

  Pretrain calls forward without loss_mask: the whole row becomes one
  segment and every position is loss-bearing.

When loss_reduction == 'none', forward() returns (loss_2d, targets_used)
so the caller (e.g. evaluate_bpb) can perform byte-counting against the
*reordered* targets. Mean-reduction calls return a scalar loss as usual.
"""

from functools import partial
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from nanochat.common import get_dist_info, print0, COMPUTE_DTYPE
from nanochat.optim import MuonAdamW, DistMuonAdamW

# Our custom Flash Attention module that automatically uses FA3 on Hopper+ and SDPA fallback elsewhere
from nanochat.flash_attention import flash_attn


VALID_TRAIN_ORDERS = ("ar", "reverse", "fixed_random", "random")


@dataclass
class GPTConfig:
    sequence_len: int = 2048
    vocab_size: int = 32768
    n_layer: int = 12
    n_head: int = 6  # number of query heads
    n_kv_head: int = 6  # number of key/value heads (GQA)
    n_embd: int = 768
    # Sliding window attention pattern string, tiled across layers. Final layer always L.
    # Characters: L=long (full context), S=short (quarter context)
    # Examples: "L"=all full context, "SL"=alternating, "SSL"=two short then one long
    window_pattern: str = "SSSL"
    # Any-order training configuration. See module docstring for semantics.
    train_order: str = "ar"
    fixed_order_seed: int = 42


def norm(x):
    return F.rms_norm(x, (x.size(-1),))  # note that this will run in bf16, seems ok


class Linear(nn.Linear):
    """nn.Linear that casts weights to match input dtype in forward.
    Replaces autocast: master weights stay fp32 for optimizer precision,
    but matmuls run in the activation dtype (typically bf16 from embeddings)."""
    def forward(self, x):
        return F.linear(x, self.weight.to(dtype=x.dtype))


def has_ve(layer_idx, n_layer):
    """Returns True if GPT layer should have Value Embedding (alternating, last layer always included)."""
    return layer_idx % 2 == (n_layer - 1) % 2


def apply_rotary_emb(x, cos, sin):
    assert x.ndim == 4  # multihead attention
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]  # split up last dim into two halves
    y1 = x1 * cos + x2 * sin  # rotate pairs of dims
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], 3)


class CausalSelfAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        assert self.n_embd % self.n_head == 0
        assert self.n_kv_head <= self.n_head and self.n_head % self.n_kv_head == 0
        self.c_q = Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = Linear(self.n_embd, self.n_embd, bias=False)
        self.ve_gate_channels = 12
        self.ve_gate = Linear(self.ve_gate_channels, self.n_kv_head, bias=False) if has_ve(layer_idx, config.n_layer) else None

    def forward(self, x, ve, cos_sin, window_size, kv_cache):
        B, T, C = x.size()

        # Project the input to get queries, keys, and values
        # Shape: (B, T, H, D) - FA3's native layout, no transpose needed!
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)

        # Value residual (ResFormer): mix in value embedding with input-dependent gate per head
        if ve is not None:
            ve = ve.view(B, T, self.n_kv_head, self.head_dim)
            gate = 3 * torch.sigmoid(self.ve_gate(x[..., :self.ve_gate_channels]))  # (B, T, n_kv_head), range (0, 3)
            v = v + gate.unsqueeze(-1) * ve

        # Apply Rotary Embeddings to queries and keys to get relative positional encoding
        cos, sin = cos_sin
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        q, k = norm(q), norm(k)  # QK norm
        q = q * 1.2  # sharper attention (split scale between Q and K), TODO think through better
        k = k * 1.2

        # Flash Attention (FA3 on Hopper+, PyTorch SDPA fallback elsewhere)
        # window_size is (left, right) tuple: (N, 0) for causal, (-1, 0) for full context
        if kv_cache is None:
            # Training: causal attention with optional sliding window
            y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)
        else:
            # Inference: use flash_attn_with_kvcache which handles cache management
            k_cache, v_cache = kv_cache.get_layer_cache(self.layer_idx)
            y = flash_attn.flash_attn_with_kvcache(
                q, k_cache, v_cache,
                k=k, v=v,
                cache_seqlens=kv_cache.cache_seqlens,
                causal=True,
                window_size=window_size,
            )
            # Advance position after last layer processes
            if self.layer_idx == kv_cache.n_layers - 1:
                kv_cache.advance(T)

        # Re-assemble the heads and project back to residual stream
        y = y.contiguous().view(B, T, -1)
        y = self.c_proj(y)
        return y


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = Linear(4 * config.n_embd, config.n_embd, bias=False)

    def forward(self, x):
        x = self.c_fc(x)
        x = F.relu(x).square()
        x = self.c_proj(x)
        return x


class Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)

    def forward(self, x, ve, cos_sin, window_size, kv_cache):
        x = x + self.attn(norm(x), ve, cos_sin, window_size, kv_cache)
        x = x + self.mlp(norm(x))
        return x


class GPT(nn.Module):
    def __init__(self, config, pad_vocab_size_to=64):
        """
        NOTE a major footgun: this __init__ function runs in meta device context (!!)
        Therefore, any calculations inside here are shapes and dtypes only, no actual data.
        => We actually initialize all data (parameters, buffers, etc.) in init_weights() instead.
        """
        super().__init__()
        assert config.train_order in VALID_TRAIN_ORDERS, \
            f"train_order must be one of {VALID_TRAIN_ORDERS}, got {config.train_order!r}"
        self.config = config
        # Compute per-layer window sizes for sliding window attention
        # window_size is (left, right) tuple: (-1, 0) for full context, (N, 0) for sliding window
        self.window_sizes = self._compute_window_sizes(config)
        # Pad vocab for efficiency (DDP, tensor cores). This is just an optimization - outputs are cropped in forward().
        # https://huggingface.co/docs/transformers/main_classes/model#transformers.PreTrainedModel.resize_token_embeddings
        padded_vocab_size = ((config.vocab_size + pad_vocab_size_to - 1) // pad_vocab_size_to) * pad_vocab_size_to
        if padded_vocab_size != config.vocab_size:
            print0(f"Padding vocab_size from {config.vocab_size} to {padded_vocab_size} for efficiency")
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(padded_vocab_size, config.n_embd),
            "h": nn.ModuleList([Block(config, layer_idx) for layer_idx in range(config.n_layer)]),
        })
        self.lm_head = Linear(config.n_embd, padded_vocab_size, bias=False)
        # Per-layer learnable scalars (inspired by modded-nanogpt)
        # resid_lambdas: scales the residual stream at each layer (init 1.0 = neutral)
        # x0_lambdas: blends initial embedding back in at each layer (init 0.0 = disabled)
        # Separate parameters so they can have different optimizer treatment
        self.resid_lambdas = nn.Parameter(torch.ones(config.n_layer))   # fake init, real init in init_weights()
        self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layer))     # fake init, real init in init_weights()
        # Smear: mix previous token's embedding into current token (cheap bigram-like info)
        self.smear_gate = Linear(24, 1, bias=False)
        self.smear_lambda = nn.Parameter(torch.zeros(1))
        # Backout: subtract cached mid-layer residual before final norm to remove low-level features
        self.backout_lambda = nn.Parameter(0.2 * torch.ones(1))
        # Value embeddings (ResFormer-style): alternating layers, last layer always included
        head_dim = config.n_embd // config.n_head
        kv_dim = config.n_kv_head * head_dim
        self.value_embeds = nn.ModuleDict({str(i): nn.Embedding(padded_vocab_size, kv_dim) for i in range(config.n_layer) if has_ve(i, config.n_layer)})
        # Any-order extras:
        #   token_pos_embed[j]  : "this slot's input token comes from natural pos j"
        #   target_pos_embed[k] : "this slot is supervised to predict natural pos k"
        # target_pos_embed has size sequence_len+1 because the *boundary* position
        # k = T (= sequence_len in pretrain) is a real, learnable PE row: it
        # represents "predict the token immediately *after* the input window"
        # (the natural-pos-T token, which the standard GPT shift-by-1 dataloader
        # supplies at targets[:, T-1] = batch[:, T]). The last input slot uses
        # this row, gradients flow into it, and it is *not* a no-info sentinel.
        # Pad row count to a multiple of pad_vocab_size_to so the optimizer's
        # reduce_scatter (which requires shape[0] % world_size == 0) is happy
        # for any reasonable world_size; indices are clamped below so the
        # extra padded rows are never accessed and receive no gradient.
        token_pos_rows = ((config.sequence_len + pad_vocab_size_to - 1) // pad_vocab_size_to) * pad_vocab_size_to
        target_pos_rows = ((config.sequence_len + 1 + pad_vocab_size_to - 1) // pad_vocab_size_to) * pad_vocab_size_to
        self.token_pos_embed = nn.Embedding(token_pos_rows, config.n_embd)
        self.target_pos_embed = nn.Embedding(target_pos_rows, config.n_embd)
        # Fixed permutation buffer (used by mode "fixed_random"). Populated in init_weights().
        self.register_buffer(
            "fixed_order",
            torch.zeros(config.sequence_len, dtype=torch.long),
            persistent=True,
        )
        # To support meta device initialization, we init the rotary embeddings here, but it's just "fake" meta tensors only.
        # As for rotary_seq_len, these rotary embeddings are pretty small/cheap in memory,
        # so let's just over-compute them by 10X, but assert fail if we ever reach that amount.
        # In the future we can dynamically grow the cache, for now it's fine.
        self.rotary_seq_len = config.sequence_len * 10  # 10X over-compute should be enough, TODO make nicer?
        head_dim = config.n_embd // config.n_head
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.register_buffer("cos", cos, persistent=False)  # persistent=False means it's not saved to the checkpoint
        self.register_buffer("sin", sin, persistent=False)

    @torch.no_grad()
    def init_weights(self):
        """
        Initialize the full model in this one function for maximum clarity.

        wte (embedding):        normal, std=0.8
        lm_head:                normal, std=0.001
        token_pos_embed:        zeros (so "ar" mode is initially equivalent to gpt.GPT)
        target_pos_embed:       zeros (idem)
        for each block:
            attn.c_q:           uniform, std=1/sqrt(n_embd)
            attn.c_k:           uniform, std=1/sqrt(n_embd)
            attn.c_v:           uniform, std=1/sqrt(n_embd)
            attn.c_proj:        zeros
            mlp.c_fc:           uniform, std=1/sqrt(n_embd)
            mlp.c_proj:         zeros
        """

        # Embedding and unembedding
        torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=0.8)
        torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)

        # Any-order PEs: zero-init so that train_order=="ar" reproduces gpt.GPT at step 0.
        torch.nn.init.zeros_(self.token_pos_embed.weight)
        torch.nn.init.zeros_(self.target_pos_embed.weight)

        # Transformer blocks: uniform init with bound = sqrt(3) * std (same standard deviation as normal)
        n_embd = self.config.n_embd
        s = 3**0.5 * n_embd**-0.5  # sqrt(3) multiplier makes sure Uniform achieves the same std as Normal
        for block in self.transformer.h:
            torch.nn.init.uniform_(block.attn.c_q.weight, -s, s)  # weights use Uniform to avoid outliers
            torch.nn.init.uniform_(block.attn.c_k.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_v.weight, -s, s)
            torch.nn.init.zeros_(block.attn.c_proj.weight)  # projections are zero
            torch.nn.init.uniform_(block.mlp.c_fc.weight, -s * 0.4, s * 0.4)  # 0.4x init scale for c_fc
            torch.nn.init.zeros_(block.mlp.c_proj.weight)

        # Per-layer scalars
        # Per-layer resid init: stronger residual at early layers, weaker at deep layers
        n_layer = self.config.n_layer
        for i in range(n_layer):
            self.resid_lambdas.data[i] = 1.15 - (0.10 * i / max(n_layer - 1, 1))
        # Decaying x0 init: earlier layers get more input embedding blending
        for i in range(n_layer):
            self.x0_lambdas.data[i] = 0.20 - (0.15 * i / max(n_layer - 1, 1))

        # Smear/backout scalars and smear gate must be explicitly initialized
        torch.nn.init.zeros_(self.smear_lambda)
        torch.nn.init.constant_(self.backout_lambda, 0.2)
        torch.nn.init.uniform_(self.smear_gate.weight, 0.0, 0.02)

        # Value embeddings (init like c_v: uniform with same std)
        for ve in self.value_embeds.values():
            torch.nn.init.uniform_(ve.weight, -s, s)

        # Gate weights init with small positive values so gates start slightly above neutral
        for block in self.transformer.h:
            if block.attn.ve_gate is not None:
                torch.nn.init.uniform_(block.attn.ve_gate.weight, 0.0, 0.02)

        # Fixed permutation, deterministic from the configured seed.
        # Constraint: fixed_order[0] == 0 always. This makes the first segment
        # slot a "seed" position regardless of mode, so that BOS-aligned
        # pretrain rows treat batch[0] = BOS as the seed across all orders --
        # otherwise BOS becomes a target somewhere and the bpb metric's
        # special-token exclusion gives a slightly different valid-token count
        # in any-order vs ar. Same convention is enforced in _sample_perm for
        # "reverse" and "random". Cost: not a uniform-over-Sym(L) sample
        # anymore (it's a uniform sample of perms with first entry fixed),
        # which the user has accepted as a deliberate trade-off.
        g = torch.Generator(device='cpu').manual_seed(int(self.config.fixed_order_seed))
        perm_rest = torch.randperm(self.config.sequence_len - 1, generator=g).long() + 1
        perm = torch.cat([torch.zeros(1, dtype=torch.long), perm_rest])
        self.fixed_order.copy_(perm.to(self.fixed_order.device))

        # Rotary embeddings
        head_dim = self.config.n_embd // self.config.n_head
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.cos, self.sin = cos, sin

        # Cast embeddings to COMPUTE_DTYPE: optimizer can tolerate reduced-precision
        # embeddings and it saves memory. Exception: fp16 requires fp32 embeddings
        # because GradScaler cannot unscale fp16 gradients.
        if COMPUTE_DTYPE != torch.float16:
            self.transformer.wte.to(dtype=COMPUTE_DTYPE)
            self.token_pos_embed.to(dtype=COMPUTE_DTYPE)
            self.target_pos_embed.to(dtype=COMPUTE_DTYPE)
            for ve in self.value_embeds.values():
                ve.to(dtype=COMPUTE_DTYPE)

    def _precompute_rotary_embeddings(self, seq_len, head_dim, base=100000, device=None):
        # TODO: bump base theta more? e.g. 100K is more common more recently
        # autodetect the device from model embeddings
        if device is None:
            device = self.transformer.wte.weight.device
        # stride the channels
        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (base ** (channel_range / head_dim))
        # stride the time steps
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        # calculate the rotation frequencies at each (time, channel) pair
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos(), freqs.sin()
        cos, sin = cos.to(COMPUTE_DTYPE), sin.to(COMPUTE_DTYPE)
        cos, sin = cos[None, :, None, :], sin[None, :, None, :]  # add batch and head dims for later broadcasting
        return cos, sin

    def _compute_window_sizes(self, config):
        """
        Compute per-layer window sizes for sliding window attention.

        Returns list of (left, right) tuples for FA3's window_size parameter:
        - left: how many tokens before current position to attend to (-1 = unlimited)
        - right: how many tokens after current position to attend to (0 for causal)

        Pattern string is tiled across layers. Final layer always gets L (full context).
        Characters: L=long (full context), S=short (quarter context)
        """
        pattern = config.window_pattern.upper()
        assert all(c in "SL" for c in pattern), f"Invalid window_pattern: {pattern}. Use only S and L."
        # Map characters to window sizes
        long_window = config.sequence_len
        short_window = -(-long_window // 4 // 128) * 128  # ceil to FA3 tile size (2048 -> 768)
        char_to_window = {
            "L": (long_window, 0),
            "S": (short_window, 0),
        }
        # Tile pattern across layers
        window_sizes = []
        for layer_idx in range(config.n_layer):
            char = pattern[layer_idx % len(pattern)]
            window_sizes.append(char_to_window[char])
        # Final layer always gets full context
        window_sizes[-1] = (long_window, 0)
        return window_sizes

    def get_device(self):
        return self.transformer.wte.weight.device

    def estimate_flops(self):
        """
        Return the estimated FLOPs per token for the model (forward + backward).
        Embeddings (wte, value_embeds, token_pos_embed, target_pos_embed) are excluded
        as lookups, not matmuls. Same convention as gpt.GPT.estimate_flops.
        """
        nparams = sum(p.numel() for p in self.parameters())
        # Exclude non-matmul params: embeddings and per-layer scalars
        value_embeds_numel = sum(ve.weight.numel() for ve in self.value_embeds.values())
        token_pos_numel = self.token_pos_embed.weight.numel()
        target_pos_numel = self.target_pos_embed.weight.numel()
        nparams_exclude = (self.transformer.wte.weight.numel() + value_embeds_numel +
                           token_pos_numel + target_pos_numel +
                           self.resid_lambdas.numel() + self.x0_lambdas.numel() +
                           self.smear_gate.weight.numel() + self.smear_lambda.numel() + self.backout_lambda.numel())
        h, q, t = self.config.n_head, self.config.n_embd // self.config.n_head, self.config.sequence_len
        # Sum attention FLOPs per layer, accounting for sliding window
        attn_flops = 0
        for window_size in self.window_sizes:
            window = window_size[0]  # (left, right) tuple, we use left
            effective_seq = t if window < 0 else min(window, t)
            attn_flops += 12 * h * q * effective_seq
        num_flops_per_token = 6 * (nparams - nparams_exclude) + attn_flops
        return num_flops_per_token

    def num_scaling_params(self):
        """
        Return detailed parameter counts for scaling law analysis.
        """
        wte = sum(p.numel() for p in self.transformer.wte.parameters())
        value_embeds = sum(p.numel() for p in self.value_embeds.parameters())
        anyorder_embeds = (self.token_pos_embed.weight.numel() + self.target_pos_embed.weight.numel())
        lm_head = sum(p.numel() for p in self.lm_head.parameters())
        transformer_matrices = sum(p.numel() for p in self.transformer.h.parameters())
        scalars = self.resid_lambdas.numel() + self.x0_lambdas.numel() + self.smear_gate.weight.numel() + self.smear_lambda.numel() + self.backout_lambda.numel()
        total = wte + value_embeds + anyorder_embeds + lm_head + transformer_matrices + scalars
        assert total == sum(p.numel() for p in self.parameters()), "Parameter count mismatch"
        return {
            'wte': wte,
            'value_embeds': value_embeds,
            'anyorder_embeds': anyorder_embeds,
            'lm_head': lm_head,
            'transformer_matrices': transformer_matrices,
            'scalars': scalars,
            'total': total,
        }

    def setup_optimizer(self, unembedding_lr=0.004, embedding_lr=0.2, matrix_lr=0.02, weight_decay=0.0, scalar_lr=0.5):
        model_dim = self.config.n_embd
        ddp, rank, local_rank, world_size = get_dist_info()

        # Separate out all parameters into groups
        matrix_params = list(self.transformer.h.parameters())
        value_embeds_params = list(self.value_embeds.parameters())
        # Treat any-order PEs the same way as the main token embedding (wte): same LR group.
        embedding_params = list(self.transformer.wte.parameters()) + \
                           list(self.token_pos_embed.parameters()) + \
                           list(self.target_pos_embed.parameters())
        lm_head_params = list(self.lm_head.parameters())
        resid_params = [self.resid_lambdas]
        x0_params = [self.x0_lambdas]
        smear_params = [self.smear_gate.weight, self.smear_lambda, self.backout_lambda]
        assert len(list(self.parameters())) == len(matrix_params) + len(embedding_params) + len(lm_head_params) + len(value_embeds_params) + len(resid_params) + len(x0_params) + len(smear_params)

        # Scale the LR for the AdamW parameters by ∝1/√dmodel (tuned for 768 dim model)
        dmodel_lr_scale = (model_dim / 768) ** -0.5
        print0(f"Scaling the LR for the AdamW parameters ∝1/√({model_dim}/768) = {dmodel_lr_scale:.6f}")

        # Build param_groups with all required fields explicit
        param_groups = [
            # AdamW groups (embeddings, lm_head, scalars)
            dict(kind='adamw', params=lm_head_params, lr=unembedding_lr * dmodel_lr_scale, betas=(0.8, 0.96), eps=1e-10, weight_decay=0.01),
            dict(kind='adamw', params=embedding_params, lr=embedding_lr * dmodel_lr_scale, betas=(0.8, 0.995), eps=1e-10, weight_decay=0.001),
            dict(kind='adamw', params=value_embeds_params, lr=embedding_lr * dmodel_lr_scale * 0.5, betas=(0.8, 0.995), eps=1e-10, weight_decay=0.01),
            dict(kind='adamw', params=resid_params, lr=scalar_lr * 0.01, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.05),
            dict(kind='adamw', params=x0_params, lr=scalar_lr, betas=(0.96, 0.95), eps=1e-10, weight_decay=0.0),  # higher beta1 for x0
            dict(kind='adamw', params=smear_params, lr=0.2, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0),
        ]
        # Muon groups (matrix params, grouped by shape for stacking)
        for shape in sorted({p.shape for p in matrix_params}):
            group_params = [p for p in matrix_params if p.shape == shape]
            param_groups.append(dict(
                kind='muon', params=group_params, lr=matrix_lr,
                momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=weight_decay,
            ))

        Factory = DistMuonAdamW if ddp else MuonAdamW
        optimizer = Factory(param_groups)
        for group in optimizer.param_groups:
            group["initial_lr"] = group["lr"]
        return optimizer

    # ----- order sampling -----

    def _fixed_perm_of_length(self, L):
        """Deterministic perm of [0, L) derived from self.fixed_order.

        Filtering self.fixed_order to entries < L preserves their relative order
        and yields a permutation of [0, L) (since fixed_order is a perm of
        [0, sequence_len) and L <= sequence_len).
        """
        full = self.fixed_order
        if L >= full.numel():
            return full
        return full[full < L]

    def _sample_perm(self, L, mode, device=None, generator=None):
        """Sample a length-L permutation tensor on `device` according to `mode`.

        Convention: for non-AR modes, perm[0] == 0 always (the first slot is
        a fixed "seed" position). See init_weights for the rationale (BOS
        seed parity across orders for bpb comparability). AR is left intact
        (perm = [0, 1, ..., L-1]). Returned dtype is torch.long.

        `generator` is an optional torch.Generator forwarded to `torch.randperm`
        for the "random" mode. Lets callers (e.g. inference) make the sampled
        order reproducible. Ignored by deterministic modes.
        """
        if device is None:
            device = self.get_device()
        if mode == "ar":
            return torch.arange(L, device=device, dtype=torch.long)
        if mode == "reverse":
            # [0, L-1, L-2, ..., 1]: 0 is the seed, the rest are reversed.
            if L == 1:
                return torch.zeros(1, dtype=torch.long, device=device)
            return torch.cat([
                torch.zeros(1, dtype=torch.long, device=device),
                torch.arange(L - 1, 0, -1, device=device, dtype=torch.long),
            ])
        if mode == "fixed_random":
            # `fixed_order` was built with index 0 fixed to 0, so the filtered
            # sub-perm of length L automatically starts with 0.
            return self._fixed_perm_of_length(L).to(device=device, dtype=torch.long)
        if mode == "random":
            # 0 first, then a uniform random perm of [1, L).
            if L == 1:
                return torch.zeros(1, dtype=torch.long, device=device)
            return torch.cat([
                torch.zeros(1, dtype=torch.long, device=device),
                torch.randperm(L - 1, device=device, generator=generator).long() + 1,
            ])
        raise ValueError(f"unknown order mode: {mode}")

    @staticmethod
    def _find_spans_from_mask_row(mask_row):
        """Return list of (start, end) of contiguous mask==1 spans (end exclusive).

        `mask_row` is a 1D Python list / tensor convertible to ints.
        """
        spans = []
        n = len(mask_row)
        i = 0
        while i < n:
            if int(mask_row[i]) == 1:
                j = i
                while j < n and int(mask_row[j]) == 1:
                    j += 1
                spans.append((i, j))
                i = j
            else:
                i += 1
        return spans

    def _build_pi(self, B, T, mode, loss_mask=None):
        """Build pi: (B, T) long tensor. pi[b, j] = natural position of input at slot j.

        If loss_mask is None: pretrain — the whole row is one segment of length T.
        If loss_mask is given: SFT — find contiguous mask=1 spans inside [0, T) and
        permute within each. Outside spans pi is identity (= prompt area unchanged).
        """
        device = self.get_device()
        if loss_mask is None:
            # Pretrain: one segment per row of length T. Vectorize the simple
            # modes. For all non-ar modes, pi[:, 0] = 0 (seed = natural pos 0,
            # which is the BOS token in nanochat's BOS-aligned pretrain
            # dataloader).
            if mode == "ar":
                return torch.arange(T, device=device, dtype=torch.long).unsqueeze(0).expand(B, -1).contiguous()
            if mode in ("reverse", "fixed_random"):
                perm = self._sample_perm(T, mode, device=device)  # already starts with 0
                return perm.unsqueeze(0).expand(B, -1).contiguous()
            if mode == "random":
                # Vectorized per-row random perm of [1, T), prepended with 0.
                if T == 1:
                    return torch.zeros(B, 1, device=device, dtype=torch.long)
                rest = torch.argsort(torch.rand(B, T - 1, device=device), dim=1).long() + 1
                zeros = torch.zeros(B, 1, dtype=torch.long, device=device)
                return torch.cat([zeros, rest], dim=1)
            raise ValueError(f"unknown order mode: {mode}")

        # SFT: per-row, per-segment. Loop in Python (B and span count are small).
        pi = torch.arange(T, device=device, dtype=torch.long).unsqueeze(0).expand(B, -1).contiguous().clone()
        # Use only the [0, T) slice of the mask for span detection (mask may have shape (B, T) or (B, T+1)).
        mask_view = loss_mask[:, :T].detach().to(dtype=torch.int8).cpu().tolist()
        for b in range(B):
            spans = self._find_spans_from_mask_row(mask_view[b])
            for s, e in spans:
                L = e - s
                if L <= 1 or mode == "ar":
                    continue
                perm = self._sample_perm(L, mode, device=device)
                pi[b, s:e] = s + perm
        return pi

    # ----- forward -----

    def forward(self, idx, targets=None, kv_cache=None, loss_reduction='mean',
                loss_mask=None, order_pi=None, order_pi_next=None):
        """Forward pass.

        Args:
            idx: (B, T) input token ids.
                - Training (targets given, kv_cache None): natural-order tokens. They
                  will be reordered internally per `order_pi` (or sampled by the
                  configured train_order if order_pi is None).
                - Inference: tokens already in the desired generation order; pass
                  `order_pi` and `order_pi_next` to inject natural-position info
                  for the new PEs.
            targets: (B, T) original-order targets (= shifted idx). Required to
                     compute loss. Targets may contain -1 to ignore positions.
            kv_cache: optional KV cache for streaming inference.
            loss_reduction: 'mean' | 'none'. With 'none' a (B, T) loss tensor is
                            returned, paired with the targets actually used for
                            loss (so callers can byte-count against them).
            loss_mask: (B, T+1) optional full conversation mask. When given,
                       segments to reorder are the contiguous mask==1 spans of
                       loss_mask[:, :T]; after reorder, target=-1 wherever
                       loss_mask at the predicted natural position is 0.
                       Pretraining can pass None to skip masking entirely.
            order_pi: (B, T) optional explicit natural-position indices per slot.
                      Overrides any auto-sampled permutation in training; required
                      for any-order inference.
            order_pi_next: (B, T) optional explicit "next predicted natural pos"
                           indices per slot for target_pos_embed. Used only by
                           inference; in training it is derived from `order_pi`.
        Returns:
            - If targets is None: logits (B, T, vocab_size).
            - If targets is given and loss_reduction=='mean': scalar loss.
            - If targets is given and loss_reduction=='none': (loss_2d, targets_used).
        """
        B, T = idx.size()
        device = idx.device

        # ------------------------------------------------------------------
        # Determine pi (natural pos per slot) and pi_next (next-pred natural pos).
        # In training we may also reorder idx and targets.
        # ------------------------------------------------------------------
        is_training_loss = (targets is not None) and (kv_cache is None)
        targets_used = targets

        # Fast path: ar + no loss_mask + no explicit order_pi behaves like the
        # original gpt.GPT (the new PEs are zero-init'd to no-ops). All T slots
        # are supervised, including the last one which predicts the boundary
        # token batch[T] = targets[:, T-1] under the explicit PE hint
        # target_pos_embed[T] (the size-+1 row dedicated to the post-window
        # natural position).
        skip_reorder = (
            is_training_loss
            and order_pi is None
            and loss_mask is None
            and self.config.train_order == "ar"
        )

        if is_training_loss and not skip_reorder:
            if order_pi is not None:
                pi = order_pi
            else:
                pi = self._build_pi(B, T, self.config.train_order, loss_mask=loss_mask)

            # Reorder idx if pi is not identity (cheap to always do unconditionally).
            idx_natural = idx
            idx = torch.gather(idx_natural, 1, pi)

            # Build pi_next: pi shifted left by 1. The last slot's "next" is
            # natural position T -- the post-window boundary token (the (T+1)-th
            # in the dataloader's row, supplied as targets[:, T-1] = batch[T]).
            # target_pos_embed[T] is the dedicated learnable PE for this position.
            boundary = torch.full((B, 1), T, dtype=pi.dtype, device=device)
            pi_next = torch.cat([pi[:, 1:], boundary], dim=1)

            # Build reordered targets:
            #   slot j < T-1: target = idx_natural[pi[j+1]]   (the next natural pos in the order)
            #   slot j = T-1: target = targets[T-1] = batch[T]
            #                 (the natural-pos-T boundary token supplied by the
            #                 dataloader's shift-by-1; same supervision as standard AR.)
            tgt_inner = torch.gather(idx_natural, 1, pi[:, 1:])   # (B, T-1)
            tgt_last = targets[:, T-1:T]                          # (B, 1) = batch[T]
            targets_reord = torch.cat([tgt_inner, tgt_last], dim=1).to(targets.dtype)

            # Apply loss mask: a slot is loss-bearing iff loss_mask at the
            # predicted natural position is 1.
            if loss_mask is not None:
                # pi_next values are in [0, T] (T is the boundary index, valid in
                # loss_mask of shape (B, T+1)). For shorter loss_mask, pad with 0.
                lm = loss_mask
                if lm.size(1) < T + 1:
                    pad = torch.zeros(B, T + 1 - lm.size(1), dtype=lm.dtype, device=lm.device)
                    lm = torch.cat([lm, pad], dim=1)
                mask_at_next = torch.gather(lm.to(dtype=torch.int8), 1, pi_next.long())
                targets_reord = torch.where(
                    mask_at_next == 0,
                    torch.full_like(targets_reord, -1),
                    targets_reord,
                )

            targets_used = targets_reord
        else:
            # Inference (or no-targets logits-only forward), or the ar fast path.
            # When using a KV cache, the chunk we are processing starts at
            # absolute slot position T0 = kv_cache.get_pos(), so the default
            # natural-pos indices must use absolute slot indices [T0, T0+T),
            # not [0, T). Without this offset, every decode step (T=1) gets
            # pi=[[0]] regardless of position, which makes the model think
            # it is always at the start of the sequence -- greedy decoding
            # then collapses to the most common "first token" repeatedly.
            T0_abs = 0 if kv_cache is None else kv_cache.get_pos()
            if order_pi is not None:
                pi = order_pi
            else:
                pi = torch.arange(T0_abs, T0_abs + T, device=device, dtype=torch.long).unsqueeze(0).expand(B, -1).contiguous()
            if order_pi_next is not None:
                pi_next = order_pi_next
            else:
                # Default: at absolute slot j, predict natural pos j+1. The
                # last slot in this chunk predicts the post-chunk boundary
                # natural pos T0+T.
                boundary = torch.full((B, 1), T0_abs + T, dtype=pi.dtype, device=device)
                pi_next = torch.cat([pi[:, 1:], boundary], dim=1)

        # ------------------------------------------------------------------
        # Standard GPT forward (with the two new PEs added to the embedding stream).
        # ------------------------------------------------------------------
        # Grab the rotary embeddings for the current sequence length (they are of shape (1, seq_len, 1, head_dim/2))
        assert T <= self.cos.size(1), f"Sequence length grew beyond the rotary embeddings cache: {T} > {self.cos.size(1)}"
        assert idx.device == self.cos.device, f"Rotary embeddings and idx are on different devices: {idx.device} != {self.cos.device}"
        assert self.cos.dtype == COMPUTE_DTYPE, f"Rotary embeddings must be in {COMPUTE_DTYPE}, got {self.cos.dtype}"
        # if kv cache exists, we need to offset the rotary embeddings to the current position in the cache
        T0 = 0 if kv_cache is None else kv_cache.get_pos()
        cos_sin = self.cos[:, T0:T0+T], self.sin[:, T0:T0+T]  # truncate cache to current sequence length

        # Embed the tokens.
        x = self.transformer.wte(idx)
        x = x.to(COMPUTE_DTYPE)
        # Add the any-order PEs.
        # token_pos_embed: indexed by pi (B, T), values in [0, sequence_len). Cast for COMPUTE_DTYPE consistency.
        tok_pe = self.token_pos_embed(pi.clamp_max(self.config.sequence_len - 1)).to(x.dtype)
        # target_pos_embed: indexed by pi_next (B, T), values in [0, sequence_len].
        tgt_pe = self.target_pos_embed(pi_next.clamp_max(self.config.sequence_len)).to(x.dtype)
        x = x + tok_pe + tgt_pe
        x = norm(x)

        # Smear: mix previous token's embedding into current position (cheap bigram info)
        if kv_cache is None:
            # Training / naive generate: full sequence available, use fast slice.
            # T==1 only happens at inference (e.g. naive generate with a length-1
            # prompt); training always has T>1. Skip smear for T==1 to mirror the
            # KV-cache decode path's no-prev-embedding fallback.
            if T > 1:
                gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, 1:, :24]))
                x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)
        else:
            # KV cache inference: read prev embedding from cache, store current for next step
            x_pre_smear = kv_cache.prev_embedding
            kv_cache.prev_embedding = x[:, -1:, :]
            if T > 1:
                # Prefill: apply smear to positions 1+, same as training
                gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, 1:, :24]))
                x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)
            elif x_pre_smear is not None:
                # Decode: single token, use cached prev embedding
                gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, :, :24]))
                x = x + gate * x_pre_smear

        # Forward the trunk of the Transformer
        x0 = x  # save initial normalized embedding for x0 residual
        n_layer = self.config.n_layer
        backout_layer = n_layer // 2  # cache at halfway point
        x_backout = None
        for i, block in enumerate(self.transformer.h):
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            ve = self.value_embeds[str(i)](idx).to(x.dtype) if str(i) in self.value_embeds else None
            x = block(x, ve, cos_sin, self.window_sizes[i], kv_cache)
            if i == backout_layer:
                x_backout = x
        # Subtract mid-layer residual to remove low-level features before logit projection
        if x_backout is not None:
            x = x - self.backout_lambda.to(x.dtype) * x_backout
        x = norm(x)

        # Forward the lm_head (compute logits)
        softcap = 15  # smoothly cap the logits to the range [-softcap, softcap]
        logits = self.lm_head(x)  # (B, T, padded_vocab_size) <- very big tensor, large amount of memory
        logits = logits[..., :self.config.vocab_size]  # slice to remove padding
        logits = logits.float()  # switch to fp32 for logit softcap and loss computation
        logits = softcap * torch.tanh(logits / softcap)  # squash the logits

        if targets is None:
            return logits
        # Compute loss against the (possibly reordered) targets.
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            targets_used.view(-1),
            ignore_index=-1,
            reduction=loss_reduction,
        )
        if loss_reduction == 'none':
            loss = loss.view(B, T)
            return loss, targets_used
        return loss

    # ----- inference helpers -----

    @torch.inference_mode()
    def generate(self, tokens, max_tokens, temperature=1.0, top_k=None, seed=42):
        """Naive autoregressive streaming inference (raster / forward order).

        Equivalent to gpt.GPT.generate. Kept for backward compatibility. Any-order
        generation should use `generate_anyorder`.
        """
        assert isinstance(tokens, list)
        device = self.get_device()
        rng = None
        if temperature > 0:
            rng = torch.Generator(device=device)
            rng.manual_seed(seed)
        ids = torch.tensor([tokens], dtype=torch.long, device=device)  # add batch dim
        for _ in range(max_tokens):
            logits = self.forward(ids)  # (B, T, vocab_size)
            logits = logits[:, -1, :]
            if top_k is not None and top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            if temperature > 0:
                logits = logits / temperature
                probs = F.softmax(logits, dim=-1)
                next_ids = torch.multinomial(probs, num_samples=1, generator=rng)
            else:
                next_ids = torch.argmax(logits, dim=-1, keepdim=True)
            ids = torch.cat((ids, next_ids), dim=1)
            token = next_ids.item()
            yield token

    @torch.inference_mode()
    def generate_anyorder(self, prompt_tokens, gen_len, order=None, order_mode=None,
                          temperature=1.0, top_k=None, seed=42,
                          order_seed=None, use_kv_cache=True,
                          bos_token_id=None):
        """Any-order generation, optionally with KV cache.

        Inference order is decoupled from training order:
          * If `order` is given, it is used directly (must be a permutation of
            [0, gen_len)).
          * Else `order_mode` selects the order sampler. `order_mode=None`
            falls back to `self.config.train_order` (i.e. inherit the order
            the model was trained with).
          * `order_mode="fixed_random"` uses the model's saved `fixed_order`
            buffer -- the same permutation seen during training, persisted in
            the checkpoint as a `state_dict` buffer.
          * `order_mode="random"` can be made reproducible via `order_seed`.

        KV cache: with `use_kv_cache=True` (default), prefill is run once on
        the prompt, then each generation step does a single-token forward
        with the appropriate (pi, pi_next) for the new slot. Complexity goes
        from naive O(gen_len^2) to O(gen_len). The naive path (T_curr-length
        forward per step) is preserved behind `use_kv_cache=False` for
        equivalence testing.

        Yields (natural_offset, token_id) per step. natural_offset is in
        [0, gen_len) and indicates the offset within the generation region:
        the token belongs at position len(prompt_tokens) + natural_offset of
        the final natural-order conversation.

        IMPORTANT: `prompt_tokens[0]` should be the BOS token to match the
        training distribution. nanochat's pretrain dataloader is BOS-aligned
        and `_sample_perm` enforces `pi[0] = 0`, so during training slot 0
        always holds BOS. At inference, slot 0 is `prompt_tokens[0]`, so
        passing a non-BOS first token shifts the model out of distribution.
        Pass `bos_token_id` to enable a defensive check.

        Args:
            prompt_tokens: list[int]. Must be non-empty; should start with BOS.
            gen_len: int > 0.
            order: optional explicit permutation of [0, gen_len). Takes
                   priority over `order_mode`.
            order_mode: one of VALID_TRAIN_ORDERS, or None to inherit
                        `self.config.train_order`.
            order_seed: optional int seed for "random" mode reproducibility.
            use_kv_cache: bool. If False, falls back to the naive O(gen_len^2)
                          path.
            bos_token_id: optional int. If provided, asserts that
                          `prompt_tokens[0] == bos_token_id` so callers fail
                          loudly when forgetting the BOS prefix.
            temperature, top_k, seed: token-level sampling controls.
        """
        assert isinstance(prompt_tokens, list)
        assert len(prompt_tokens) > 0, "prompt_tokens must be non-empty (and should start with BOS)"
        assert gen_len > 0
        if bos_token_id is not None:
            assert prompt_tokens[0] == bos_token_id, (
                f"prompt_tokens[0]={prompt_tokens[0]} does not match bos_token_id={bos_token_id}; "
                f"any-order training expects BOS at slot 0"
            )
        device = self.get_device()
        P = len(prompt_tokens)
        assert P + gen_len <= self.config.sequence_len, \
            f"P + gen_len = {P + gen_len} exceeds sequence_len {self.config.sequence_len}"

        # ----- resolve generation order -----
        if order is None:
            if order_mode is None:
                order_mode = self.config.train_order
            order_g = None
            if order_seed is not None:
                order_g = torch.Generator(device=device)
                order_g.manual_seed(int(order_seed))
            order = self._sample_perm(gen_len, order_mode, device=device, generator=order_g).tolist()
        else:
            assert len(order) == gen_len
            assert sorted(order) == list(range(gen_len)), "order must be a permutation of [0, gen_len)"

        # ----- token-sampling RNG -----
        rng = None
        if temperature > 0:
            rng = torch.Generator(device=device)
            rng.manual_seed(seed)

        def _sample_one(next_logits):
            """Sample one token from logits of shape (1, V). Returns Python int."""
            if top_k is not None and top_k > 0:
                v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                next_logits = next_logits.masked_fill(next_logits < v[:, [-1]], -float('inf'))
            if temperature > 0:
                next_logits = next_logits / temperature
                probs = F.softmax(next_logits, dim=-1)
                nid = torch.multinomial(probs, num_samples=1, generator=rng)
            else:
                nid = torch.argmax(next_logits, dim=-1, keepdim=True)
            return int(nid.item())

        # ----- naive (no KV cache) path: kept for equivalence testing -----
        if not use_kv_cache:
            ids = torch.tensor([list(prompt_tokens)], dtype=torch.long, device=device)  # (1, P)
            for k in range(gen_len):
                T_curr = ids.size(1)
                # pi for current input: prompt slots = identity, generated slots use natural offsets.
                pi = torch.arange(T_curr, device=device, dtype=torch.long)
                for i in range(k):
                    pi[P + i] = P + order[i]
                tail = torch.tensor([P + order[k]], device=device, dtype=torch.long)
                pi_next = torch.cat([pi[1:], tail], dim=0)
                logits = self.forward(
                    ids,
                    order_pi=pi.unsqueeze(0),
                    order_pi_next=pi_next.unsqueeze(0),
                )
                next_id = _sample_one(logits[:, -1, :])
                ids = torch.cat([ids, torch.tensor([[next_id]], dtype=torch.long, device=device)], dim=1)
                yield order[k], next_id
            return

        # ----- KV cache path -----
        # Local import: nanochat.engine -> checkpoint_manager -> gpt_anyorder, so
        # importing engine at module top-level would create a cycle.
        from nanochat.engine import KVCache

        m = self.config
        # Match the dtype convention used in nanochat.engine.Engine.generate.
        cache_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        kv_cache = KVCache(
            batch_size=1,
            seq_len=P + gen_len,
            device=device,
            dtype=cache_dtype,
            num_heads=m.n_kv_head,
            head_dim=m.n_embd // m.n_head,
            num_layers=m.n_layer,
        )

        # 1) Prefill on the full prompt (T = P).
        #    pi is identity over prompt slots; the last prompt slot's pi_next
        #    points at the first natural position to be generated, P + order[0].
        ids = torch.tensor([list(prompt_tokens)], dtype=torch.long, device=device)  # (1, P)
        pi_prefill = torch.arange(P, device=device, dtype=torch.long).unsqueeze(0)  # (1, P)
        boundary = torch.tensor([[P + order[0]]], device=device, dtype=torch.long)
        pi_next_prefill = torch.cat([pi_prefill[:, 1:], boundary], dim=1)  # (1, P)
        logits = self.forward(
            ids,
            kv_cache=kv_cache,
            order_pi=pi_prefill,
            order_pi_next=pi_next_prefill,
        )  # (1, P, vocab)
        next_id = _sample_one(logits[:, -1, :])
        yield order[0], next_id

        # 2) Decode loop: feed the previously sampled token, get logits for the next.
        #    The token entering the cache at step k goes to natural pos P + order[k-1];
        #    its slot must predict natural pos P + order[k].
        for k in range(1, gen_len):
            ids_step = torch.tensor([[next_id]], dtype=torch.long, device=device)  # (1, 1)
            pi_step = torch.tensor([[P + order[k - 1]]], device=device, dtype=torch.long)
            pi_next_step = torch.tensor([[P + order[k]]], device=device, dtype=torch.long)
            logits = self.forward(
                ids_step,
                kv_cache=kv_cache,
                order_pi=pi_step,
                order_pi_next=pi_next_step,
            )  # (1, 1, vocab)
            next_id = _sample_one(logits[:, -1, :])
            yield order[k], next_id
