import argparse
import datetime
import numpy as np
import os
import time
from pathlib import Path

import torch
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter
import torchvision.transforms as transforms
import torchvision.datasets as datasets

from util.crop import center_crop_arr
import util.misc as misc
from util.misc import NativeScalerWithGradNormCount as NativeScaler
from util.loader import CachedFolder

from models.vae import AutoencoderKL
from models.identity_vae import IdentityVAE
from models import mar_causal
from engine_mar import train_one_epoch, evaluate, save_sample_grid
from configs import DATASET_CONFIGS
import copy

# Attention mode -> model module; --model names a factory in it (mar_tiny, mar_base, ...).
_MODEL_MODULES = {"causal": mar_causal}


def get_args_parser():
    parser = argparse.ArgumentParser('MAR training with Diffusion Loss', add_help=False)
    parser.add_argument('--batch_size', default=16, type=int,
                        help='Batch size per GPU (effective batch size is batch_size * # gpus')
    parser.add_argument('--epochs', default=400, type=int)

    # Model parameters
    parser.add_argument('--model', default='mar_large', type=str, metavar='MODEL',
                        help='Name of model to train')
    parser.add_argument('--attn_mode', default='causal', choices=['causal'],
                        help='causal: single Transformer stack with causal self-attention and '
                             'next-token training under a controllable token order '
                             '(models/mar_causal.py). Kept as a flag for checkpoint '
                             'argument compatibility.')

    # Dataset preset. Loading this first lets configs/dataset_configs.py
    # supply per-dataset defaults; CLI flags still override.
    parser.add_argument('--dataset', default='imagenet',
                        choices=list(DATASET_CONFIGS.keys()),
                        help='Dataset preset whose defaults populate the parser.')

    # VAE / tokenizer parameters
    parser.add_argument('--img_size', default=256, type=int,
                        help='images input size')
    parser.add_argument('--pixel_space', type=int, default=0, choices=[0, 1],
                        help='If 1, skip the VAE and train/generate directly in '
                             'pixel space (uses models.identity_vae.IdentityVAE).')
    parser.add_argument('--vae_path', default="pretrained_models/vae/kl16.ckpt", type=str,
                        help='VAE checkpoint path (unused when pixel_space=1).')
    parser.add_argument('--vae_embed_dim', default=16, type=int,
                        help='vae output embedding dimension (or #channels in pixel mode).')
    parser.add_argument('--vae_ch_mult', default=[1, 1, 2, 2, 4], type=int, nargs='+',
                        help='Per-level channel multipliers of the KL-VAE conv stack; '
                             'len-1 = #downsamples, so f = 2**(len-1). Default matches '
                             'the ImageNet KL-16 VAE; use "1 2 4" for the CIFAR f4d4 '
                             'VAEs from image_encoder/. Must equal vae_stride.')
    parser.add_argument('--vae_stride', default=16, type=int,
                        help='tokenizer stride; 1 in pixel mode.')
    parser.add_argument('--patch_size', default=1, type=int,
                        help='number of latent cells (or pixels) grouped per token.')
    parser.add_argument('--latent_scale', type=float, default=0.2325,
                        help='Multiplier applied to encoder outputs before the '
                             'diffusion loss (inverse std). Use 1.0 for pixel space.')

    # Generation parameters
    parser.add_argument('--num_iter', default=64, type=int,
                        help='number of autoregressive iterations to generate an image')
    parser.add_argument('--num_images', default=5000, type=int,
                        help='number of images to generate')
    parser.add_argument('--cfg', default=1.0, type=float, help="classifier-free guidance")
    parser.add_argument('--cfg_schedule', default="linear", type=str)
    parser.add_argument('--label_drop_prob', default=0.1, type=float)
    parser.add_argument('--eval_freq', type=int, default=40, help='evaluation frequency')
    parser.add_argument('--save_last_freq', type=int, default=5, help='save last frequency')
    parser.add_argument('--online_eval', action='store_true')
    parser.add_argument('--evaluate', action='store_true')
    parser.add_argument('--eval_bsz', type=int, default=64, help='generation batch size')
    parser.add_argument('--eval_order', default='auto',
                        choices=['auto', 'mar', 'raster', 'reverse', 'fixed_random'],
                        help='Token reveal order used during evaluation generation. '
                             '"auto" (default) uses the model\'s train_order.')
    parser.add_argument('--amp_dtype', default='fp16', choices=['fp16', 'bf16'],
                        help='autocast dtype for training and sampling. fp16 is the '
                             'historical default; bf16 trades mantissa bits for fp32 '
                             'exponent range and is needed at large token_embed_dim '
                             '(e.g. patch_size 16 -> 768-dim tokens overflows fp16 '
                             'in the diffusion head and the loss goes nan).')
    parser.add_argument('--kv_cache', type=int, default=0, choices=[0, 1],
                        help='Causal mode only: decode with a K/V cache (one new token per '
                             'step instead of re-running the prefix). Mathematically '
                             'equivalent, O(N) instead of O(N^2); essential for long '
                             'sequences (small --patch_size). Costs cache memory that '
                             'grows with eval_bsz * seq_len, so lower --eval_bsz if OOM.')

    # Optimizer parameters
    parser.add_argument('--weight_decay', type=float, default=0.02,
                        help='weight decay (default: 0.02)')

    parser.add_argument('--grad_checkpointing', action='store_true')
    parser.add_argument('--lr', type=float, default=None, metavar='LR',
                        help='learning rate (absolute lr)')
    parser.add_argument('--blr', type=float, default=1e-4, metavar='LR',
                        help='base learning rate: absolute_lr = base_lr * total_batch_size / 256')
    parser.add_argument('--accum_iter', type=int, default=1,
                        help='Gradient accumulation steps. Per-update effective batch '
                             'is batch_size * world_size * accum_iter. NOTE: the linear '
                             'LR rule folds in only batch_size*world_size (not accum_iter); '
                             'use accum to reduce per-step gradient noise without inflating LR.')
    parser.add_argument('--min_lr', type=float, default=0., metavar='LR',
                        help='lower lr bound for cyclic schedulers that hit 0')
    parser.add_argument('--lr_schedule', type=str, default='constant',
                        help='learning rate schedule')
    parser.add_argument('--warmup_epochs', type=int, default=100, metavar='N',
                        help='epochs to warmup LR')
    parser.add_argument('--ema_rate', default=0.9999, type=float)

    # MAR params
    parser.add_argument('--mask_ratio_min', type=float, default=0.7,
                        help='Minimum mask ratio')
    parser.add_argument('--grad_clip', type=float, default=3.0,
                        help='Gradient clip')
    parser.add_argument('--attn_dropout', type=float, default=0.1,
                        help='attention dropout')
    parser.add_argument('--proj_dropout', type=float, default=0.1,
                        help='projection dropout')
    parser.add_argument('--buffer_size', type=int, default=64)

    # Token-order / loss ablation params
    parser.add_argument('--train_order', default='mar',
                        choices=['mar', 'raster', 'reverse', 'fixed_random'],
                        help='Token ordering used at training time. '
                             'mar: fresh random per sample (standard); '
                             'raster: left-to-right; reverse: right-to-left; '
                             'fixed_random: one seeded permutation shared by all samples.')
    parser.add_argument('--next_token_loss', type=int, default=0, choices=[0, 1],
                        help='If 1, diffusion loss is computed only at the next-to-reveal '
                             'position of the training order. If 0, loss is computed over '
                             'all masked positions (standard MAR).')
    parser.add_argument('--fixed_order_seed', type=int, default=42,
                        help='Seed for the permutation used by --train_order fixed_random.')

    # Online grid-sample (visual) evaluation params
    parser.add_argument('--grid_eval_freq', type=int, default=10,
                        help='Run the grid-sample online evaluation every N epochs. '
                             'Set to 0 to disable.')
    parser.add_argument('--grid_num_samples', type=int, default=400,
                        help='Number of images generated per grid-eval round.')
    parser.add_argument('--grid_seed', type=int, default=0,
                        help='Seed for the class labels used in grid eval (fixed across epochs).')

    # Diffusion Loss params.
    # diffloss_d / diffloss_w default to None; if not overridden on the CLI, the
    # mar_base/large/huge factory in models/mar_causal.py fills in a size-appropriate
    # default (MAR paper values: B=6/1024, L=8/1280, H=12/1536).
    parser.add_argument('--diffloss_d', type=int, default=None)
    parser.add_argument('--diffloss_w', type=int, default=None)
    parser.add_argument('--num_sampling_steps', type=str, default="100")
    parser.add_argument('--diffusion_batch_mul', type=int, default=4)
    parser.add_argument('--temperature', default=1.0, type=float, help='diffusion loss sampling temperature')

    # Dataset parameters
    parser.add_argument('--data_path', default='./data/imagenet', type=str,
                        help='dataset path')
    parser.add_argument('--class_num', default=1000, type=int)
    parser.add_argument('--train_subset_size', type=int, default=0,
                        help='If >0, train on a fixed class-stratified subset with this '
                             'many images. The subset indices are tiled back to the full '
                             'dataset length, so iters/epoch — and hence total gradient '
                             'updates, LR schedule, and eval/save cadence — stay identical '
                             'to a full-data run with the same --epochs. Effective passes '
                             'over the subset scale as full_len/subset_size. Indices are '
                             'saved to output_dir/subset_indices.npy.')
    parser.add_argument('--train_subset_seed', type=int, default=0,
                        help='Seed for the subset draw. Subsets are nested across sizes '
                             'for a fixed seed (smaller subsets are prefixes of larger).')

    parser.add_argument('--output_dir', default='./output_dir',
                        help='path where to save, empty for no saving')
    parser.add_argument('--log_dir', default='./output_dir',
                        help='path where to tensorboard log')
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=1, type=int)
    parser.add_argument('--resume', default='',
                        help='resume from checkpoint')
    parser.add_argument('--resume_ckpt', default='last', choices=['last', 'best'],
                        help='Which checkpoint file under --resume to load: '
                             'checkpoint-last.pth (default) or checkpoint-best.pth.')

    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--num_workers', default=10, type=int)
    parser.add_argument('--pin_mem', action='store_true',
                        help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.')
    parser.add_argument('--no_pin_mem', action='store_false', dest='pin_mem')
    parser.set_defaults(pin_mem=True)

    # distributed training parameters
    parser.add_argument('--world_size', default=1, type=int,
                        help='number of distributed processes')
    parser.add_argument('--local_rank', default=-1, type=int)
    parser.add_argument('--dist_on_itp', action='store_true')
    parser.add_argument('--dist_url', default='env://',
                        help='url used to set up distributed training')

    # caching latents
    parser.add_argument('--use_cached', action='store_true', dest='use_cached',
                        help='Use cached latents')
    parser.set_defaults(use_cached=False)
    parser.add_argument('--cached_path', default='', help='path to cached latents')

    return parser


def main(args):
    misc.init_distributed_mode(args)

    print('job dir: {}'.format(os.path.dirname(os.path.realpath(__file__))))
    print("{}".format(args).replace(', ', ',\n'))

    device = torch.device(args.device)

    # fix the seed for reproducibility
    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)

    cudnn.benchmark = True

    num_tasks = misc.get_world_size()
    global_rank = misc.get_rank()

    if global_rank == 0 and args.log_dir is not None:
        os.makedirs(args.log_dir, exist_ok=True)
        log_writer = SummaryWriter(log_dir=args.log_dir)
    else:
        log_writer = None

    # Per-dataset augmentation. CIFAR-10 keeps the standard flip-only
    # recipe; ImageNet/default uses the DiT/ADM center-crop pipeline.
    if args.dataset == 'cifar10':
        transform_train = transforms.Compose([
            # transforms.RandomCrop(args.img_size, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])
    else:
        transform_train = transforms.Compose([
            transforms.Lambda(lambda pil_image: center_crop_arr(pil_image, args.img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])

    if args.use_cached:
        assert not args.pixel_space, "--use_cached is only meaningful with a VAE; not supported in pixel space."
        dataset_train = CachedFolder(args.cached_path)
    elif args.dataset == 'cifar10':
        dataset_train = datasets.CIFAR10(
            root=args.data_path, train=True, download=True, transform=transform_train,
        )
    else:
        dataset_train = datasets.ImageFolder(os.path.join(args.data_path, 'train'), transform=transform_train)
    print(dataset_train)

    if args.train_subset_size > 0:
        # Class-stratified, seed-deterministic subset. Per-class index lists are
        # shuffled once with the seed and prefixes are taken, so subsets are
        # nested across sizes and shared across ranks / train orders.
        full_len = len(dataset_train)
        assert args.train_subset_size <= full_len
        targets = np.asarray(dataset_train.targets)
        rng = np.random.RandomState(args.train_subset_seed)
        per_class = [np.flatnonzero(targets == c) for c in range(args.class_num)]
        for idx in per_class:
            rng.shuffle(idx)
        base, rem = divmod(args.train_subset_size, args.class_num)
        counts = [base + (1 if c < rem else 0) for c in range(args.class_num)]
        sub_idx = np.sort(np.concatenate(
            [idx[:k] for idx, k in zip(per_class, counts)]))
        if global_rank == 0:
            np.save(os.path.join(args.output_dir, 'subset_indices.npy'), sub_idx)
        # Tile back to the full dataset length: iters/epoch (and therefore total
        # gradient updates and the update-level LR/eval/save schedule) match a
        # full-data run; each subset image just recurs full_len/subset_size
        # times per epoch.
        reps = int(np.ceil(full_len / len(sub_idx)))
        tiled = np.tile(sub_idx, reps)[:full_len]
        dataset_train = torch.utils.data.Subset(dataset_train, tiled.tolist())
        print(f"train subset: {len(sub_idx)} images (seed {args.train_subset_seed}), "
              f"tiled to {len(dataset_train)}; effective passes over subset = "
              f"{args.epochs * full_len / len(sub_idx):.1f} at --epochs {args.epochs}")

    sampler_train = torch.utils.data.DistributedSampler(
        dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True
    )
    print("Sampler_train = %s" % str(sampler_train))

    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True,
    )

    # define the vae (or identity stub) and mar model
    if args.pixel_space:
        vae = IdentityVAE().cuda().eval()
    else:
        assert 2 ** (len(args.vae_ch_mult) - 1) == args.vae_stride, \
            f"vae_ch_mult {args.vae_ch_mult} implies stride {2 ** (len(args.vae_ch_mult) - 1)}, " \
            f"but --vae_stride is {args.vae_stride}"
        vae = AutoencoderKL(embed_dim=args.vae_embed_dim, ch_mult=tuple(args.vae_ch_mult),
                            ckpt_path=args.vae_path).cuda().eval()
    for param in vae.parameters():
        param.requires_grad = False

    model_module = _MODEL_MODULES[args.attn_mode]
    model = model_module.__dict__[args.model](
        img_size=args.img_size,
        vae_stride=args.vae_stride,
        patch_size=args.patch_size,
        vae_embed_dim=args.vae_embed_dim,
        mask_ratio_min=args.mask_ratio_min,
        label_drop_prob=args.label_drop_prob,
        class_num=args.class_num,
        attn_dropout=args.attn_dropout,
        proj_dropout=args.proj_dropout,
        buffer_size=args.buffer_size,
        diffloss_d=args.diffloss_d,
        diffloss_w=args.diffloss_w,
        num_sampling_steps=args.num_sampling_steps,
        diffusion_batch_mul=args.diffusion_batch_mul,
        grad_checkpointing=args.grad_checkpointing,
        train_order=args.train_order,
        next_token_loss=args.next_token_loss,
        fixed_order_seed=args.fixed_order_seed,
    )

    print("Model = %s" % str(model))
    # following timm: set wd as 0 for bias and norm layers
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Number of trainable parameters: {}M".format(n_params / 1e6))

    model.to(device)
    model_without_ddp = model

    eff_batch_size = args.batch_size * misc.get_world_size()

    if args.lr is None:  # only base_lr is specified
        args.lr = args.blr * eff_batch_size / 256

    print("base lr: %.2e" % (args.lr * 256 / eff_batch_size))
    print("actual lr: %.2e" % args.lr)
    print("effective batch size (data-parallel): %d" % eff_batch_size)
    print("accum_iter: %d  ->  per-update batch: %d"
          % (args.accum_iter, eff_batch_size * args.accum_iter))

    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
        model_without_ddp = model.module

    # no weight decay on bias, norm layers, and diffloss MLP
    param_groups = misc.add_weight_decay(model_without_ddp, args.weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))
    print(optimizer)
    loss_scaler = NativeScaler()

    # resume training
    ckpt_filename = f"checkpoint-{args.resume_ckpt}.pth"
    ckpt_path = os.path.join(args.resume, ckpt_filename) if args.resume else ""
    if args.resume and os.path.exists(ckpt_path):
        checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        ckpt_sd = checkpoint['model']
        # Backward-compat: older checkpoints didn't persist `fixed_order`. Fall back to the
        # freshly built buffer (deterministic from --fixed_order_seed).
        if 'fixed_order' not in ckpt_sd and hasattr(model_without_ddp, 'fixed_order'):
            ckpt_sd = {**ckpt_sd, 'fixed_order': model_without_ddp.fixed_order.cpu()}
        model_without_ddp.load_state_dict(ckpt_sd)
        model_params = list(model_without_ddp.parameters())
        ema_state_dict = checkpoint['model_ema']
        ema_params = [ema_state_dict[name].cuda() for name, _ in model_without_ddp.named_parameters()]
        print("Resume checkpoint %s" % ckpt_path)

        if 'optimizer' in checkpoint and 'epoch' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer'])
            args.start_epoch = checkpoint['epoch'] + 1
            if 'scaler' in checkpoint:
                loss_scaler.load_state_dict(checkpoint['scaler'])
            print("With optim & sched!")
        del checkpoint
    else:
        model_params = list(model_without_ddp.parameters())
        ema_params = copy.deepcopy(model_params)
        print("Training from scratch")

    # track best FID across evaluations; recover from existing best ckpt if present
    best_fid = float('inf')
    best_fid_epoch = -1
    best_path = os.path.join(args.output_dir, "checkpoint-best.pth")
    if os.path.exists(best_path):
        try:
            best_ckpt = torch.load(best_path, map_location='cpu', weights_only=False)
            best_fid = float(getattr(best_ckpt.get('args', None), 'best_fid', float('inf')))
            best_fid_epoch = int(best_ckpt.get('epoch', -1))
            print(f"Found existing best checkpoint at epoch {best_fid_epoch} with FID {best_fid:.4f}")
            del best_ckpt
        except Exception as e:
            print(f"Could not read existing best checkpoint: {e}")

    eval_order = None if args.eval_order == 'auto' else args.eval_order

    # evaluate FID and IS
    if args.evaluate:
        torch.cuda.empty_cache()
        fid_value = evaluate(model_without_ddp, vae, ema_params, args, 0, batch_size=args.eval_bsz,
                             log_writer=log_writer, cfg=args.cfg, use_ema=True, eval_order=eval_order)
        if misc.is_main_process():
            order_name = eval_order if eval_order is not None else getattr(args, 'train_order', 'auto')
            fid_log_path = os.path.join(args.output_dir, "fid_results.txt")
            with open(fid_log_path, "a") as f:
                f.write(f"[{args.resume_ckpt}] {order_name}: {fid_value:.4f}\n")
        return

    # training
    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)

        train_one_epoch(
            model, vae,
            model_params, ema_params,
            data_loader_train,
            optimizer, device, epoch, loss_scaler,
            log_writer=log_writer,
            args=args
        )

        # save checkpoint
        if epoch % args.save_last_freq == 0 or epoch + 1 == args.epochs:
            misc.save_model(args=args, model=model, model_without_ddp=model_without_ddp, optimizer=optimizer,
                            loss_scaler=loss_scaler, epoch=epoch, ema_params=ema_params, epoch_name="last")

        # online evaluation
        if args.online_eval and (epoch % args.eval_freq == 0 or epoch + 1 == args.epochs):
            torch.cuda.empty_cache()
            cur_fid = evaluate(model_without_ddp, vae, ema_params, args, epoch, batch_size=args.eval_bsz,
                               log_writer=log_writer, cfg=1.0, use_ema=True, eval_order=eval_order)
            # Training-dynamics log: one row per online eval, so FID-vs-epoch can be
            # plotted later without parsing tfevents.
            if misc.is_main_process() and cur_fid is not None:
                hist_path = os.path.join(args.output_dir, "fid_history.csv")
                new_file = not os.path.exists(hist_path)
                with open(hist_path, "a") as f:
                    if new_file:
                        f.write("epoch,order,num_images,cfg,fid\n")
                    f.write("{},{},{},{},{:.4f}\n".format(
                        epoch,
                        eval_order if eval_order is not None else args.train_order,
                        args.num_images, 1.0, cur_fid))
            if not (args.cfg == 1.0 or args.cfg == 0.0):
                evaluate(model_without_ddp, vae, ema_params, args, epoch, batch_size=args.eval_bsz // 2,
                         log_writer=log_writer, cfg=args.cfg, use_ema=True, eval_order=eval_order)
            torch.cuda.empty_cache()

            # save best checkpoint if cfg=1.0 FID improved
            if cur_fid is not None and cur_fid < best_fid:
                best_fid = cur_fid
                best_fid_epoch = epoch
                args.best_fid = best_fid
                misc.save_model(args=args, model=model, model_without_ddp=model_without_ddp,
                                optimizer=optimizer, loss_scaler=loss_scaler, epoch=epoch,
                                ema_params=ema_params, epoch_name="best")
                if misc.is_main_process():
                    print(f"[best] new best FID {best_fid:.4f} at epoch {epoch} -> saved checkpoint-best.pth")

        # visual-only grid sampling (no FID). Uses the same order mode as training.
        if args.grid_eval_freq > 0 and (
            epoch % args.grid_eval_freq == 0 or epoch + 1 == args.epochs
        ):
            torch.cuda.empty_cache()
            save_sample_grid(model_without_ddp, vae, ema_params, args, epoch, use_ema=True)
            torch.cuda.empty_cache()

        if misc.is_main_process():
            if log_writer is not None:
                log_writer.flush()

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))


if __name__ == '__main__':
    parser = get_args_parser()
    # Two-pass parse: read --dataset, load its preset into parser defaults,
    # then re-parse so explicit CLI flags still override the preset.
    pre_args, _ = parser.parse_known_args()
    preset = DATASET_CONFIGS.get(pre_args.dataset, {})
    parser.set_defaults(**preset)
    args = parser.parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    args.log_dir = args.output_dir
    main(args)
