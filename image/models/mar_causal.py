"""Causal-AR variant of MAR.

Differences vs. MAR (Li et al., 2024, https://github.com/LTH14/mar):
  * Single ViT-style transformer stack (no encoder/decoder split).
  * Causal self-attention (F.scaled_dot_product_attention with is_causal=True).
  * Token sequence is permuted into the reveal order up front, so at each
    sequence position the model has access to all strictly-earlier revealed
    tokens and predicts the current target — LLM-style next-token training.
  * One forward pass supervises all N image positions in parallel.
  * Two learnable image-position embeddings:
      - token_pos_embed[j]  = PE of a token whose natural image pos is j.
        Added BEFORE the reorder so it travels with the token.
      - target_pos_embed[j] = PE marking "this output predicts image pos j".
        Added AFTER the reorder at the positions whose outputs participate
        in the loss (positions B-1 .. B+N-2).
  * DiffLoss head and training-time CFG dropout are unchanged from MAR.
  * Sampling is strict one-token-per-step AR (num_iter is ignored).

Order convention follows MAR: `orders[b, :k]` are the positions that
remain masked when k positions are masked, so the reveal sequence is the
reverse of `orders`. Internally we work with `reveal = flip(orders)` so that
`reveal[b, i]` is directly the image position revealed at sequence step i.
"""

from functools import partial
import math

import numpy as np
import scipy.stats as stats
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from timm.models.vision_transformer import Mlp

from models.diffloss import DiffLoss


class CausalAttention(nn.Module):
    """Multi-head causal self-attention using SDPA.

    Mirrors timm's Attention interface (qkv / proj / dropouts) so the
    surrounding Block looks like a ViT block, but forces is_causal=True
    so PyTorch materializes the triangular mask internally.
    """

    def __init__(self, dim, num_heads, qkv_bias=True, attn_drop=0., proj_drop=0.):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop_p = attn_drop
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, kv_cache=None):
        """`kv_cache`: optional dict. If given, this call's K/V are appended to
        `kv_cache['k'] / ['v']` and attention runs against the whole cache, so
        AR decoding can feed one new token per step instead of re-running the
        prefix. A fresh (empty) dict means "start caching here".
        """
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # each [B, nH, N, hD]
        if kv_cache is None:
            is_causal = True
        else:
            if 'k' in kv_cache:
                k = torch.cat([kv_cache['k'], k], dim=2)
                v = torch.cat([kv_cache['v'], v], dim=2)
            kv_cache['k'], kv_cache['v'] = k, v
            # A single new query attends to every cached key, which is already
            # exactly the causal pattern — a triangular mask would be wrong here
            # because SDPA aligns it to the top-left of the (1, L) score matrix.
            is_causal = q.shape[2] == k.shape[2] and q.shape[2] > 1
        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.attn_drop_p if self.training else 0.,
            is_causal=is_causal,
        )
        out = out.transpose(1, 2).reshape(B, N, C)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out


class CausalBlock(nn.Module):
    """Pre-norm ViT block with causal self-attention."""

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=True,
                 proj_drop=0., attn_drop=0., norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = CausalAttention(dim, num_heads, qkv_bias=qkv_bias,
                                    attn_drop=attn_drop, proj_drop=proj_drop)
        self.norm2 = norm_layer(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=hidden,
                       act_layer=nn.GELU, drop=proj_drop)

    def forward(self, x, kv_cache=None):
        x = x + self.attn(self.norm1(x), kv_cache=kv_cache)
        x = x + self.mlp(self.norm2(x))
        return x


class MARCausal(nn.Module):
    def __init__(self, img_size=256, vae_stride=16, patch_size=1,
                 embed_dim=1024, depth=32, num_heads=16,
                 mlp_ratio=4., norm_layer=nn.LayerNorm,
                 vae_embed_dim=16,
                 mask_ratio_min=0.7,      # accepted for signature parity; unused
                 label_drop_prob=0.1,
                 class_num=1000,
                 attn_dropout=0.1,
                 proj_dropout=0.1,
                 buffer_size=64,
                 diffloss_d=3,
                 diffloss_w=1024,
                 num_sampling_steps='100',
                 diffusion_batch_mul=4,
                 grad_checkpointing=False,
                 train_order="mar",
                 next_token_loss=0,       # accepted for signature parity; unused
                 fixed_order_seed=42,
                 ):
        super().__init__()

        # --- Tokenizer / patchify specifics ---
        self.vae_embed_dim = vae_embed_dim
        self.img_size = img_size
        self.vae_stride = vae_stride
        self.patch_size = patch_size
        self.seq_h = self.seq_w = img_size // vae_stride // patch_size
        self.seq_len = self.seq_h * self.seq_w
        self.token_embed_dim = vae_embed_dim * patch_size ** 2
        self.grad_checkpointing = grad_checkpointing
        self.embed_dim = embed_dim

        # --- Class embedding + CFG unconditional latent ---
        self.num_classes = class_num
        self.class_emb = nn.Embedding(class_num, embed_dim)
        self.label_drop_prob = label_drop_prob
        self.fake_latent = nn.Parameter(torch.zeros(1, embed_dim))

        # --- Order configuration (same CLI semantics as mar.MAR) ---
        assert train_order in ("mar", "raster", "reverse", "fixed_random"), train_order
        self.train_order = train_order
        self.fixed_order_seed = fixed_order_seed
        g = torch.Generator().manual_seed(fixed_order_seed)
        self.register_buffer(
            "fixed_order", torch.randperm(self.seq_len, generator=g).long(), persistent=True,
        )
        # next_token_loss is meaningless under causal-AR (every position is the next
        # position for the previous one); kept on the signature so shared launchers
        # don't need attn_mode-specific branches. Same for mask_ratio_min.
        self.next_token_loss = int(next_token_loss)
        self.mask_ratio_generator = stats.truncnorm((mask_ratio_min - 1.0) / 0.25, 0,
                                                   loc=1.0, scale=0.25)

        # --- Input projection + post-PE LayerNorm (matches mar.MAR's z_proj / z_proj_ln) ---
        self.z_proj = nn.Linear(self.token_embed_dim, embed_dim, bias=True)
        self.z_proj_ln = nn.LayerNorm(embed_dim, eps=1e-6)

        # --- Buffer (class-conditioning prefix) ---
        self.buffer_size = buffer_size
        self.buffer_pos_embed = nn.Parameter(torch.zeros(1, buffer_size, embed_dim))

        # --- Two image-position embeddings (both learnable, both size [1, N, D]) ---
        self.token_pos_embed = nn.Parameter(torch.zeros(1, self.seq_len, embed_dim))
        self.target_pos_embed = nn.Parameter(torch.zeros(1, self.seq_len, embed_dim))

        # --- Causal transformer stack ---
        self.blocks = nn.ModuleList([
            CausalBlock(embed_dim, num_heads, mlp_ratio=mlp_ratio,
                        qkv_bias=True, proj_drop=proj_dropout,
                        attn_drop=attn_dropout, norm_layer=norm_layer)
            for _ in range(depth)
        ])
        self.norm = norm_layer(embed_dim)

        # --- Per-target-image-position PE applied right before DiffLoss (matches MAR) ---
        self.diffusion_pos_embed_learned = nn.Parameter(torch.zeros(1, self.seq_len, embed_dim))

        # IMPORTANT: run initialize_weights BEFORE instantiating DiffLoss so that
        # `self.apply(self._init_weights)` (which walks all submodules) does not
        # overwrite DiffLoss.SimpleMLPAdaLN's carefully zero-init'd final layer
        # and adaLN modulation layers. Same ordering as mar.MAR.__init__.
        self.initialize_weights()

        # --- DiffLoss (unchanged from mar.MAR) ---
        self.diffloss = DiffLoss(
            target_channels=self.token_embed_dim,
            z_channels=embed_dim,
            width=diffloss_w,
            depth=diffloss_d,
            num_sampling_steps=num_sampling_steps,
            grad_checkpointing=grad_checkpointing,
        )
        self.diffusion_batch_mul = diffusion_batch_mul

    # ----- init -----

    def initialize_weights(self):
        torch.nn.init.normal_(self.class_emb.weight, std=.02)
        torch.nn.init.normal_(self.fake_latent, std=.02)
        torch.nn.init.normal_(self.buffer_pos_embed, std=.02)
        torch.nn.init.normal_(self.token_pos_embed, std=.02)
        torch.nn.init.normal_(self.target_pos_embed, std=.02)
        torch.nn.init.normal_(self.diffusion_pos_embed_learned, std=.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
            if m.weight is not None:
                nn.init.constant_(m.weight, 1.0)

    # ----- patchify (identical to mar.MAR) -----

    def patchify(self, x):
        bsz, c, h, w = x.shape
        p = self.patch_size
        h_, w_ = h // p, w // p
        x = x.reshape(bsz, c, h_, p, w_, p)
        x = torch.einsum('nchpwq->nhwcpq', x)
        x = x.reshape(bsz, h_ * w_, c * p ** 2)
        return x

    def unpatchify(self, x):
        bsz = x.shape[0]
        p = self.patch_size
        c = self.vae_embed_dim
        h_, w_ = self.seq_h, self.seq_w
        x = x.reshape(bsz, h_, w_, c, p, p)
        x = torch.einsum('nhwcpq->nchpwq', x)
        x = x.reshape(bsz, c, h_ * p, w_ * p)
        return x

    # ----- order sampling (delegates to the same convention as mar.MAR) -----

    def sample_orders(self, bsz):
        orders = []
        for _ in range(bsz):
            order = np.array(list(range(self.seq_len)))
            np.random.shuffle(order)
            orders.append(order)
        orders = torch.Tensor(np.array(orders)).cuda().long()
        return orders

    def sample_orders_by_mode(self, bsz, mode=None):
        """Identical semantics to mar.MAR.sample_orders_by_mode.

        The returned tensor still follows the MAR convention (reversed reveal
        order); conversion to a direct reveal sequence is done inside forward
        and sample_tokens via `_reveal_from_orders`.
        """
        mode = self.train_order if mode is None else mode
        if mode == "mar":
            return self.sample_orders(bsz)
        if mode == "raster":
            row = torch.arange(self.seq_len - 1, -1, -1, device="cuda", dtype=torch.long)
            return row.unsqueeze(0).expand(bsz, -1).contiguous()
        if mode == "reverse":
            row = torch.arange(self.seq_len, device="cuda", dtype=torch.long)
            return row.unsqueeze(0).expand(bsz, -1).contiguous()
        if mode == "fixed_random":
            return self.fixed_order.to("cuda").long().unsqueeze(0).expand(bsz, -1).contiguous()
        raise ValueError(f"unknown order mode: {mode}")

    @staticmethod
    def _reveal_from_orders(orders):
        """`reveal[b, i]` = image position revealed at sequence step i.

        MAR stores `orders[b, :k]` as the positions that stay masked when k
        remain; the reveal sequence is therefore the reverse.
        """
        return torch.flip(orders, dims=[-1]).contiguous()

    # ----- transformer stack wrapper -----

    def _run_blocks(self, x, kv_caches=None):
        if self.grad_checkpointing and not torch.jit.is_scripting():
            for block in self.blocks:
                x = checkpoint(block, x)
        else:
            for i, block in enumerate(self.blocks):
                x = block(x, kv_cache=None if kv_caches is None else kv_caches[i])
        return self.norm(x)

    # ----- training forward -----

    def forward(self, imgs, labels):
        bsz = imgs.size(0)
        B = self.buffer_size
        N = self.seq_len
        D = self.embed_dim
        device = imgs.device

        # Patchify; keep a detached copy for loss targets.
        x = self.patchify(imgs)                        # [bsz, N, token_embed_dim]
        gt_latents = x.detach()

        # Sample order per sample (MAR convention) and convert to direct reveal.
        orders = self.sample_orders_by_mode(bsz=bsz)   # [bsz, N]
        reveal = self._reveal_from_orders(orders)      # [bsz, N]

        # Embed image tokens. Add natural-position PE BEFORE reorder so the
        # PE travels with each token; gather by reveal to get the sequence order.
        x_emb = self.z_proj(x) + self.token_pos_embed                       # [bsz, N, D]
        idx_embed = reveal.unsqueeze(-1).expand(-1, -1, D)
        x_emb_ord = torch.gather(x_emb, dim=1, index=idx_embed)             # [bsz, N, D]

        # Class-embedding prefix with CFG dropout during training.
        cls_emb = self.class_emb(labels)                                    # [bsz, D]
        if self.training and self.label_drop_prob > 0:
            drop = (torch.rand(bsz, device=device) < self.label_drop_prob).unsqueeze(-1)
            cls_emb = torch.where(
                drop,
                self.fake_latent.to(cls_emb.dtype).expand(bsz, -1),
                cls_emb,
            )
        buffer = cls_emb.unsqueeze(1).expand(-1, B, -1) + self.buffer_pos_embed  # [bsz, B, D]

        # Concatenate: [buffer, reordered image tokens]. Length = B + N.
        seq = torch.cat([buffer, x_emb_ord], dim=1)                         # [bsz, B+N, D]

        # Target PE. At seq positions B-1 .. B+N-2 (N slots) add PE_target[reveal[0..N-1]].
        # These are exactly the positions whose outputs produce the N loss terms.
        # Position 0..B-2 and B+N-1 get 0 (no prediction consumed there).
        target_pe = torch.zeros_like(seq)
        idx_target = reveal.unsqueeze(-1).expand(-1, -1, D)
        tgt_pe = torch.gather(
            self.target_pos_embed.expand(bsz, -1, -1), dim=1, index=idx_target,
        )                                                                   # [bsz, N, D]
        target_pe[:, B - 1:B + N - 1] = tgt_pe
        seq = seq + target_pe

        seq = self.z_proj_ln(seq)

        # Causal transformer.
        z = self._run_blocks(seq)                                           # [bsz, B+N, D]

        # Outputs used for loss: positions B-1 .. B+N-2, i.e. the N positions whose
        # next-token target is img[reveal[0..N-1]]. Position B+N-1 is computed but
        # unsupervised (no "next" to predict).
        z_pred = z[:, B - 1:B + N - 1]                                      # [bsz, N, D]

        # Per-target-image-pos diffusion PE, gathered by reveal to match z_pred ordering.
        idx_diff = reveal.unsqueeze(-1).expand(-1, -1, D)
        diff_pe = torch.gather(
            self.diffusion_pos_embed_learned.expand(bsz, -1, -1), dim=1, index=idx_diff,
        )                                                                   # [bsz, N, D]
        z_pred = z_pred + diff_pe

        # Targets in reveal order (same indexing as z_pred).
        idx_t = reveal.unsqueeze(-1).expand(-1, -1, self.token_embed_dim)
        target_ordered = torch.gather(gt_latents, dim=1, index=idx_t)       # [bsz, N, token_dim]

        return self.forward_loss(z=z_pred, target=target_ordered)

    def forward_loss(self, z, target):
        # Every position is supervised (no mask needed); diffusion_batch_mul
        # replication follows the same recipe as mar.MAR.forward_loss.
        bsz, seq_len, _ = target.shape
        target = target.reshape(bsz * seq_len, -1).repeat(self.diffusion_batch_mul, 1)
        z = z.reshape(bsz * seq_len, -1).repeat(self.diffusion_batch_mul, 1)
        return self.diffloss(z=z, target=target, mask=None)

    # ----- sampling -----

    def sample_tokens(self, bsz, num_iter=None, cfg=1.0, cfg_schedule="linear",
                      labels=None, temperature=1.0, progress=False, orders=None,
                      kv_cache=False):
        """Strict causal-AR sampling: seq_len steps, one token per step.

        `num_iter` is accepted for interface parity with mar.MAR.sample_tokens
        but is ignored — causal decoding cannot sample multiple future tokens
        from a single forward pass on real (non-mask-trained) inputs.

        `kv_cache=True` decodes incrementally: the prefix embeddings never
        change across steps (each already-placed position keeps its own token
        PE and its own target PE), so cached K/V are exact and the transformer
        cost drops from O(N^2) to O(N) token-forwards. Mathematically identical
        to the default path up to floating-point reassociation; costs
        ~ depth * 2 * eff_bsz * (B+N) * D activations of cache memory.
        """
        del num_iter  # explicit: the number of steps is fixed to seq_len.

        B = self.buffer_size
        N = self.seq_len
        D = self.embed_dim
        device = next(self.parameters()).device

        # Orders → reveal (direct sequence).
        if orders is None:
            orders = self.sample_orders(bsz)
        else:
            assert orders.shape == (bsz, N), \
                f"orders must be [bsz, seq_len]=({bsz},{N}), got {tuple(orders.shape)}"
            orders = orders.long().cuda()
        reveal = self._reveal_from_orders(orders)                           # [bsz, N]

        # Class conditioning, with an unconditional duplicate for CFG.
        if labels is not None:
            cls_emb = self.class_emb(labels)
        else:
            cls_emb = self.fake_latent.repeat(bsz, 1)
        do_cfg = (cfg != 1.0)
        if do_cfg:
            cls_emb_all = torch.cat(
                [cls_emb, self.fake_latent.expand(bsz, -1)], dim=0,
            )                                                               # [2*bsz, D]
            reveal_all = torch.cat([reveal, reveal], dim=0)                 # [2*bsz, N]
            eff_bsz = 2 * bsz
        else:
            cls_emb_all = cls_emb
            reveal_all = reveal
            eff_bsz = bsz

        # Running natural-order token buffer; scatter-written at each step.
        tokens = torch.zeros(bsz, N, self.token_embed_dim, device=device)

        steps = range(N)
        if progress:
            steps = tqdm(steps)

        kv_caches = [{} for _ in self.blocks] if kv_cache else None
        last_sampled = None  # token drawn at the previous step (kv_cache path)

        for step in steps:
            # Length of the input sequence at this step: buffer + already-sampled tokens.
            # Output at the LAST position predicts image pos reveal[:, step].
            L = B + step

            # Buffer (conditional + unconditional along batch axis).
            buffer = cls_emb_all.unsqueeze(1).expand(-1, B, -1) + self.buffer_pos_embed  # [eff_bsz, B, D]

            if kv_cache:
                # Feed only what is new since the previous step: the whole buffer
                # at step 0, then one token per step. Positions already in the
                # cache keep exactly the embeddings they were cached with.
                if step == 0:
                    seq = buffer.clone()                                     # [eff_bsz, B, D]
                    # Only the last buffer slot carries a target PE (PE_target[reveal[0]]).
                    seq[:, B - 1] = seq[:, B - 1] + self.target_pos_embed[0, reveal_all[:, 0]]
                else:
                    x_new = last_sampled                                     # [eff_bsz, token_dim]
                    seq = self.z_proj(x_new).unsqueeze(1)                    # [eff_bsz, 1, D]
                    seq = seq + self.token_pos_embed[0, reveal_all[:, step - 1]].unsqueeze(1)
                    seq = seq + self.target_pos_embed[0, reveal_all[:, step]].unsqueeze(1)
                seq = self.z_proj_ln(seq)
                z = self._run_blocks(seq, kv_caches=kv_caches)               # [eff_bsz, <=B, D]
            else:
                if step == 0:
                    seq = buffer                                             # [eff_bsz, B, D]
                else:
                    # Gather revealed tokens in reveal order (length `step`).
                    idx_tok = reveal[:, :step].unsqueeze(-1).expand(-1, -1, self.token_embed_dim)
                    x_so_far = torch.gather(tokens, dim=1, index=idx_tok)    # [bsz, step, token_dim]
                    if do_cfg:
                        x_so_far = x_so_far.repeat(2, 1, 1)                  # [eff_bsz, step, token_dim]
                    x_emb_so_far = self.z_proj(x_so_far)                     # [eff_bsz, step, D]
                    idx_pe = reveal_all[:, :step].unsqueeze(-1).expand(-1, -1, D)
                    tok_pe = torch.gather(
                        self.token_pos_embed.expand(eff_bsz, -1, -1), dim=1, index=idx_pe,
                    )                                                        # [eff_bsz, step, D]
                    x_emb_so_far = x_emb_so_far + tok_pe
                    seq = torch.cat([buffer, x_emb_so_far], dim=1)           # [eff_bsz, B+step, D]

                # Target PE at positions B-1 .. B+step-1 (step+1 slots): PE_target[reveal[0..step]].
                target_pe = torch.zeros(eff_bsz, L, D, device=device, dtype=seq.dtype)
                idx_tgt = reveal_all[:, :step + 1].unsqueeze(-1).expand(-1, -1, D)
                tgt_pe = torch.gather(
                    self.target_pos_embed.expand(eff_bsz, -1, -1), dim=1, index=idx_tgt,
                )                                                            # [eff_bsz, step+1, D]
                target_pe[:, B - 1:B + step] = tgt_pe
                seq = seq + target_pe

                seq = self.z_proj_ln(seq)
                z = self._run_blocks(seq)                                    # [eff_bsz, L, D]

            # Last-position output conditions the diffusion step.
            z_last = z[:, -1]                                                # [eff_bsz, D]
            diff_pe = self.diffusion_pos_embed_learned[0, reveal_all[:, step]]  # [eff_bsz, D]
            z_last = z_last + diff_pe

            # CFG schedule mirrors mar.MAR.sample_tokens: linear ramps from 1 to cfg
            # as more tokens become revealed.
            if do_cfg:
                if cfg_schedule == "linear":
                    cfg_iter = 1 + (cfg - 1) * (step + 1) / N
                elif cfg_schedule == "constant":
                    cfg_iter = cfg
                else:
                    raise NotImplementedError
            else:
                cfg_iter = 1.0

            sampled = self.diffloss.sample(z_last, temperature, cfg_iter)    # [eff_bsz, token_dim]
            if do_cfg:
                sampled, _ = sampled.chunk(2, dim=0)                         # [bsz, token_dim]

            # Scatter into natural-order tokens at image pos reveal[:, step].
            scatter_idx = reveal[:, step:step + 1].unsqueeze(-1).expand(-1, -1, self.token_embed_dim)
            tokens.scatter_(dim=1, index=scatter_idx, src=sampled.unsqueeze(1))

            if kv_cache:
                # Both CFG halves condition on the same drawn token (forward_with_cfg
                # returns identical halves), matching what the non-cached path feeds.
                last_sampled = sampled.repeat(2, 1) if do_cfg else sampled

        return self.unpatchify(tokens)


# -------- Factory functions (same names as models.mar so --model is shared) --------

def _apply_diffloss_defaults(kwargs, depth, width):
    if kwargs.get("diffloss_d") is None:
        kwargs["diffloss_d"] = depth
    if kwargs.get("diffloss_w") is None:
        kwargs["diffloss_w"] = width


def mar_ttiny(**kwargs):
    # Extra-tiny: half tiny's width and depth (single-stack depth 6 = 3 + 3),
    # head_dim=64 (192/3) kept consistent. ~1/8 of tiny's params.
    _apply_diffloss_defaults(kwargs, depth=2, width=384)
    model = MARCausal(
        embed_dim=192, depth=6, num_heads=3,
        mlp_ratio=4, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model


def mar_tiny(**kwargs):
    # Single-stack depth = MAR-tiny's encoder_depth + decoder_depth (6 + 6).
    # head_dim=64 (384/6), matching base/large.
    _apply_diffloss_defaults(kwargs, depth=4, width=768)
    model = MARCausal(
        embed_dim=384, depth=12, num_heads=6,
        mlp_ratio=4, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model


def mar_base(**kwargs):
    # Single-stack depth = MAR-B's encoder_depth + decoder_depth (12 + 12).
    _apply_diffloss_defaults(kwargs, depth=6, width=1024)
    model = MARCausal(
        embed_dim=768, depth=24, num_heads=12,
        mlp_ratio=4, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model


def mar_large(**kwargs):
    # 16 + 16
    _apply_diffloss_defaults(kwargs, depth=8, width=1280)
    model = MARCausal(
        embed_dim=1024, depth=32, num_heads=16,
        mlp_ratio=4, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model


def mar_huge(**kwargs):
    # 20 + 20
    _apply_diffloss_defaults(kwargs, depth=12, width=1536)
    model = MARCausal(
        embed_dim=1280, depth=40, num_heads=16,
        mlp_ratio=4, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model
