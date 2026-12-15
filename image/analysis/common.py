"""Helpers shared by the image analysis scripts: checkpoint loading, CIFAR-10
patch tokens, and the teacher-forcing diffusion loss per generation step.

Conventions
-----------
`reveal[b, s]` is the image position generated at step s, i.e. the direct
sequence returned by `MARCausal._reveal_from_orders(orders)`.

Common random numbers: the diffusion loss is stochastic (t ~ U{0..999},
eps ~ N(0, I)). Every token gets a fixed bank of K draws (t_k, eps_k) indexed by
its natural image position, so it carries the same noise under every order and
the comparison between orders (and models) is paired.
"""
import os
import sys

import torch
import torchvision.datasets as datasets
import torchvision.transforms as transforms

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import main_mar  # noqa: E402  (get_args_parser + DATASET_CONFIGS)
from models import mar_causal  # noqa: E402


def build_eval_args(run_dir, order, model="mar_base"):
    """Argument namespace of the FID evaluation of one CIFAR-10 run (best checkpoint)."""
    argv = ["--dataset", "cifar10", "--attn_mode", "causal", "--model", model,
            "--train_order", order, "--output_dir", run_dir, "--resume", run_dir,
            "--resume_ckpt", "best"]
    parser = main_mar.get_args_parser()
    pre, _ = parser.parse_known_args(argv)
    parser.set_defaults(**main_mar.DATASET_CONFIGS.get(pre.dataset, {}))
    return parser.parse_args(argv)


def build_mar_ema(args, device):
    """The run's checkpoint-best.pth with its EMA weights, in eval mode."""
    model = mar_causal.__dict__[args.model](
        img_size=args.img_size, vae_stride=args.vae_stride,
        patch_size=args.patch_size, vae_embed_dim=args.vae_embed_dim,
        mask_ratio_min=args.mask_ratio_min,
        label_drop_prob=args.label_drop_prob, class_num=args.class_num,
        attn_dropout=args.attn_dropout, proj_dropout=args.proj_dropout,
        buffer_size=args.buffer_size, diffloss_d=args.diffloss_d,
        diffloss_w=args.diffloss_w,
        num_sampling_steps=args.num_sampling_steps,
        diffusion_batch_mul=args.diffusion_batch_mul,
        grad_checkpointing=False, train_order=args.train_order,
        next_token_loss=args.next_token_loss,
        fixed_order_seed=args.fixed_order_seed,
    ).to(device)
    ckpt = torch.load(os.path.join(args.resume, "checkpoint-best.pth"),
                      map_location="cpu", weights_only=False)
    sd = ckpt["model"]
    if "fixed_order" not in sd and hasattr(model, "fixed_order"):
        sd = {**sd, "fixed_order": model.fixed_order.cpu()}
    model.load_state_dict(sd)
    # swap in EMA weights, same as engine_mar.evaluate(use_ema=True)
    ema_sd = ckpt["model_ema"]
    msd = model.state_dict()
    for name, _ in model.named_parameters():
        msd[name] = ema_sd[name]
    model.load_state_dict(msd)
    return model.eval()


@torch.no_grad()
def data_tokens(model, data_path, n, device, train=True):
    """First n CIFAR-10 images as patch tokens [n, 64, 48], with their labels."""
    tf = transforms.Compose([transforms.ToTensor(),
                             transforms.Normalize([0.5] * 3, [0.5] * 3)])
    ds = datasets.CIFAR10(root=data_path, train=train, download=True, transform=tf)
    loader = torch.utils.data.DataLoader(ds, batch_size=500, shuffle=False)
    toks, labs, cnt = [], [], 0
    for x, y in loader:
        if cnt >= n:
            break
        toks.append(model.patchify(x.to(device)).float().cpu())  # [B, 64, 48]
        labs.append(y.long())
        cnt += x.size(0)
    return torch.cat(toks)[:n], torch.cat(labs)[:n]


def make_noise_bank(bsz, seq_len, token_dim, K, num_timesteps, device,
                    seed=0, stratified=True):
    """Fixed (t, eps) draws per (image, NATURAL token position, k).

    stratified=True lays the K timesteps on a jittered uniform grid over
    [0, num_timesteps), which is a large variance reduction over i.i.d.
    randint at the same K.

    Returns t [B,N,K] long, eps [B,N,K,Dt] float.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    if stratified:
        u = torch.rand(bsz, seq_len, K, generator=g)
        grid = torch.arange(K, dtype=torch.float32).view(1, 1, K)
        t = ((grid + u) * (num_timesteps / K)).long().clamp_(0, num_timesteps - 1)
    else:
        t = torch.randint(0, num_timesteps, (bsz, seq_len, K), generator=g)
    eps = torch.randn(bsz, seq_len, K, token_dim, generator=g)
    return t.to(device), eps.to(device)


@torch.no_grad()
def compute_z(model, tokens, labels, reveal):
    """Conditioning vector fed to the diffusion head at each reveal step.

    Mirrors MARCausal.forward (models/mar_causal.py) but takes `reveal`
    directly and returns z instead of a scalar loss.  Model must be in eval
    mode (no label dropout, no attn/proj dropout).

    Args:
        tokens: [B, N, Dt] patchified image tokens (natural order).
        labels: [B] long.
        reveal: [B, N] long, image position revealed at each step.
    Returns:
        z: [B, N, D] -- z[:, s] conditions the prediction of token reveal[:, s].
    """
    B = model.buffer_size
    N = model.seq_len
    D = model.embed_dim
    bsz = tokens.shape[0]
    idx = reveal.unsqueeze(-1).expand(-1, -1, D)

    x_emb = model.z_proj(tokens) + model.token_pos_embed          # [b,N,D]
    x_emb_ord = torch.gather(x_emb, 1, idx)

    cls_emb = model.class_emb(labels)
    buffer = cls_emb.unsqueeze(1).expand(-1, B, -1) + model.buffer_pos_embed
    seq = torch.cat([buffer, x_emb_ord], dim=1)                   # [b,B+N,D]

    target_pe = torch.zeros_like(seq)
    target_pe[:, B - 1:B + N - 1] = torch.gather(
        model.target_pos_embed.expand(bsz, -1, -1), 1, idx)
    seq = model.z_proj_ln(seq + target_pe)

    z = model._run_blocks(seq)[:, B - 1:B + N - 1]                 # [b,N,D]
    z = z + torch.gather(model.diffusion_pos_embed_learned.expand(bsz, -1, -1), 1, idx)
    return z


@torch.no_grad()
def step_losses(model, z, tokens, reveal, t_bank, eps_bank, chunk=65536,
                keep_k=False, only_steps=None):
    """Per-step diffusion losses for a batch of orders.

    Args:
        z:        [B, N, D]   from compute_z.
        tokens:   [B, N, Dt]  natural-order targets.
        reveal:   [B, N]
        t_bank:   [B, N, K]   long,  indexed by NATURAL token position.
        eps_bank: [B, N, K, Dt] float, indexed by NATURAL token position.
    Returns dict of [B, N] tensors (mean over K), in REVEAL-STEP order:
        'loss' = mse + vb  (exactly MAR's training objective, DiffLoss.forward)
        'mse'  = ||eps - eps_hat||^2 averaged over channels
        'vb'   = the per-timestep VLB term, in BITS per dim
    With keep_k=True the K axis is kept: [B, N, K].  `only_steps` restricts the
    computation to a subset of reveal steps (the N axis of the output shrinks
    accordingly) -- the transformer forward already produced every z, so this
    just avoids paying for diffusion-head evaluations nobody looks at.
    """
    bsz, _, K = t_bank.shape
    Dt = tokens.shape[-1]
    D = z.shape[-1]

    if only_steps is not None:
        sel = torch.as_tensor(only_steps, dtype=torch.long, device=reveal.device)
        reveal = reveal.index_select(1, sel)
        z = z.index_select(1, sel)
    N = reveal.shape[1]

    idx_t = reveal.unsqueeze(-1).expand(-1, -1, Dt)
    target = torch.gather(tokens, 1, idx_t)                       # [B,N,Dt]
    idx_k = reveal.unsqueeze(-1).expand(-1, -1, K)
    t_ord = torch.gather(t_bank, 1, idx_k)                        # [B,N,K]
    eps_ord = torch.gather(
        eps_bank, 1, reveal[:, :, None, None].expand(-1, -1, K, Dt))

    flat_t = t_ord.reshape(-1)                                    # [B*N*K]
    flat_eps = eps_ord.reshape(-1, Dt)
    flat_tgt = target.unsqueeze(2).expand(-1, -1, K, -1).reshape(-1, Dt)
    flat_z = z.unsqueeze(2).expand(-1, -1, K, -1).reshape(-1, D)

    diff = model.diffloss.train_diffusion
    net = model.diffloss.net
    outs = {"loss": [], "mse": [], "vb": []}
    for s in range(0, flat_t.numel(), chunk):
        e = s + chunk
        terms = diff.training_losses(
            net, flat_tgt[s:e], flat_t[s:e],
            model_kwargs=dict(c=flat_z[s:e]), noise=flat_eps[s:e])
        for key in outs:
            outs[key].append(terms[key].float())
    out = {k: torch.cat(v).view(bsz, N, K) for k, v in outs.items()}
    if keep_k:
        return out
    return {k: v.mean(-1) for k, v in out.items()}
