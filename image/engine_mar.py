import math
import sys
from typing import Iterable

import torch
import torchvision.utils as vutils

import util.misc as misc
import util.lr_sched as lr_sched
from models.vae import DiagonalGaussianDistribution
import torch_fidelity
import shutil
import cv2
import numpy as np
import os
import copy
import time


def _autocast(args):
    dtype = torch.bfloat16 if getattr(args, 'amp_dtype', 'fp16') == 'bf16' else torch.float16
    return torch.cuda.amp.autocast(dtype=dtype)


def _kv_cache_kwargs(args):
    if getattr(args, 'kv_cache', 0) and getattr(args, 'attn_mode', '') == 'causal':
        return {'kv_cache': True}
    return {}


def update_ema(target_params, source_params, rate=0.99):
    """
    Update target parameters to be closer to those of source parameters using
    an exponential moving average.

    :param target_params: the target parameter sequence.
    :param source_params: the source parameter sequence.
    :param rate: the EMA rate (closer to 1 means slower).
    """
    for targ, src in zip(target_params, source_params):
        targ.detach().mul_(rate).add_(src, alpha=1 - rate)


def train_one_epoch(model, vae,
                    model_params, ema_params,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, loss_scaler,
                    log_writer=None,
                    args=None):
    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 20

    accum_iter = max(1, getattr(args, 'accum_iter', 1))
    optimizer.zero_grad()

    if log_writer is not None:
        print('log_dir: {}'.format(log_writer.log_dir))

    for data_iter_step, (samples, labels) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):

        # we use a per iteration (instead of per epoch) lr scheduler
        lr_sched.adjust_learning_rate(optimizer, data_iter_step / len(data_loader) + epoch, args)

        samples = samples.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.no_grad():
            if args.use_cached:
                moments = samples
                posterior = DiagonalGaussianDistribution(moments)
            else:
                posterior = vae.encode(samples)

            # Unit-variance rescale. For VAE latents this is the inverse std of the
            # tokenizer's posterior; for pixel_space this is 1.0 (see config).
            x = posterior.sample().mul_(args.latent_scale)

        # forward
        with _autocast(args):
            loss = model(x, labels)

        loss_value = loss.item()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)

        # Divide by accum_iter so the accumulated gradient equals the mean over
        # accum_iter micro-batches (equivalent to one forward on a batch of size
        # batch_size*accum_iter). LR therefore does not need to change with accum.
        scaled_loss = loss / accum_iter
        update = ((data_iter_step + 1) % accum_iter == 0)

        loss_scaler(
            scaled_loss, optimizer,
            clip_grad=args.grad_clip if update else None,
            parameters=model.parameters(),
            update_grad=update,
        )
        if update:
            optimizer.zero_grad()
            torch.cuda.synchronize()
            # EMA follows optimizer steps (not micro-steps), so the effective
            # half-life stays tied to real weight updates across accum settings.
            update_ema(ema_params, model_params, rate=args.ema_rate)

        metric_logger.update(loss=loss_value)

        lr = optimizer.param_groups[0]["lr"]
        metric_logger.update(lr=lr)

        loss_value_reduce = misc.all_reduce_mean(loss_value)
        if log_writer is not None:
            """ We use epoch_1000x as the x-axis in tensorboard.
            This calibrates different curves when batch size changes.
            """
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
            log_writer.add_scalar('train_loss', loss_value_reduce, epoch_1000x)
            log_writer.add_scalar('lr', lr, epoch_1000x)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


def evaluate(model_without_ddp, vae, ema_params, args, epoch, batch_size=16, log_writer=None, cfg=1.0,
             use_ema=True, eval_order=None):
    model_without_ddp.eval()
    # Default to the order the model was trained with.
    if eval_order is None:
        eval_order = getattr(model_without_ddp, "train_order", "mar")
    num_steps = args.num_images // (batch_size * misc.get_world_size()) + 1
    save_folder = os.path.join(args.output_dir, "ariter{}-diffsteps{}-temp{}-{}cfg{}-image{}-order{}".format(args.num_iter,
                                                                                                     args.num_sampling_steps,
                                                                                                     args.temperature,
                                                                                                     args.cfg_schedule,
                                                                                                     cfg,
                                                                                                     args.num_images,
                                                                                                     eval_order))
    if use_ema:
        save_folder = save_folder + "_ema"
    if args.evaluate:
        # Two --evaluate jobs on the same checkpoint (e.g. the same order at a
        # different --amp_dtype) would otherwise land in the same folder and
        # shutil.rmtree each other's images out from under the FID pass. The
        # job id is shared by all ranks of one job but differs across jobs.
        save_folder = save_folder + "_evaluate"
        job_id = os.environ.get('SLURM_JOB_ID', '')
        if job_id:
            save_folder = save_folder + "_" + job_id
    print("Save to:", save_folder)
    if misc.get_rank() == 0:
        if not os.path.exists(save_folder):
            os.makedirs(save_folder)

    # switch to ema params
    if use_ema:
        model_state_dict = copy.deepcopy(model_without_ddp.state_dict())
        ema_state_dict = copy.deepcopy(model_without_ddp.state_dict())
        for i, (name, _value) in enumerate(model_without_ddp.named_parameters()):
            assert name in ema_state_dict
            ema_state_dict[name] = ema_params[i]
        print("Switch to ema")
        model_without_ddp.load_state_dict(ema_state_dict)

    class_num = args.class_num
    assert args.num_images % class_num == 0  # number of images per class must be the same
    class_label_gen_world = np.arange(0, class_num).repeat(args.num_images // class_num)
    class_label_gen_world = np.hstack([class_label_gen_world, np.zeros(50000)])
    world_size = misc.get_world_size()
    local_rank = misc.get_rank()
    used_time = 0
    gen_img_cnt = 0

    for i in range(num_steps):
        print("Generation step {}/{}".format(i, num_steps))

        labels_gen = class_label_gen_world[world_size * batch_size * i + local_rank * batch_size:
                                                world_size * batch_size * i + (local_rank + 1) * batch_size]
        labels_gen = torch.Tensor(labels_gen).long().cuda()


        torch.cuda.synchronize()
        start_time = time.time()

        # generation
        with torch.no_grad():
            with _autocast(args):
                orders = model_without_ddp.sample_orders_by_mode(batch_size, mode=eval_order)
                sampled_tokens = model_without_ddp.sample_tokens(bsz=batch_size, num_iter=args.num_iter, cfg=cfg,
                                                                 cfg_schedule=args.cfg_schedule, labels=labels_gen,
                                                                 temperature=args.temperature, orders=orders,
                                                                 **_kv_cache_kwargs(args))
                sampled_images = vae.decode(sampled_tokens / args.latent_scale)

        # measure speed after the first generation batch
        if i >= 1:
            torch.cuda.synchronize()
            used_time += time.time() - start_time
            gen_img_cnt += batch_size
            print("Generating {} images takes {:.5f} seconds, {:.5f} sec per image".format(gen_img_cnt, used_time, used_time / gen_img_cnt))

        torch.distributed.barrier()
        # .float() before leaving the GPU: under --amp_dtype bf16 the sampler
        # returns bfloat16, which numpy has no dtype for (the .numpy() below
        # raises "unsupported ScalarType BFloat16").
        sampled_images = sampled_images.detach().float().cpu()
        sampled_images = (sampled_images + 1) / 2

        # distributed save
        for b_id in range(sampled_images.size(0)):
            img_id = i * sampled_images.size(0) * world_size + local_rank * sampled_images.size(0) + b_id
            if img_id >= args.num_images:
                break
            gen_img = np.round(np.clip(sampled_images[b_id].numpy().transpose([1, 2, 0]) * 255, 0, 255))
            gen_img = gen_img.astype(np.uint8)[:, :, ::-1]
            cv2.imwrite(os.path.join(save_folder, '{}.png'.format(str(img_id).zfill(5))), gen_img)

    torch.distributed.barrier()
    time.sleep(10)

    # back to no ema
    if use_ema:
        print("Switch back from ema")
        model_without_ddp.load_state_dict(model_state_dict)

    # compute FID and IS
    fid_value = float('inf')
    if log_writer is not None:
        fid_kwargs = dict(
            input1=save_folder,
            cuda=True,
            isc=True,
            fid=True,
            kid=False,
            prc=False,
            verbose=False,
        )
        if getattr(args, 'dataset', None) == 'cifar10' or args.img_size == 32:
            # torch_fidelity ships a 'cifar10-train' shortcut that auto-downloads
            # the reference set, so no precomputed stats file is required.
            fid_kwargs['input2'] = 'cifar10-train'
        elif args.img_size == 256:
            fid_kwargs['input2'] = None
            fid_kwargs['fid_statistics_file'] = 'fid_stats/adm_in256_stats.npz'
        else:
            raise NotImplementedError
        metrics_dict = torch_fidelity.calculate_metrics(**fid_kwargs)
        fid = metrics_dict['frechet_inception_distance']
        inception_score = metrics_dict['inception_score_mean']
        postfix = ""
        if use_ema:
           postfix = postfix + "_ema"
        if not cfg == 1.0:
           postfix = postfix + "_cfg{}".format(cfg)
        log_writer.add_scalar('fid{}'.format(postfix), fid, epoch)
        log_writer.add_scalar('is{}'.format(postfix), inception_score, epoch)
        print("FID: {:.4f}, Inception Score: {:.4f}".format(fid, inception_score))
        fid_value = float(fid)
        # remove temporal saving folder
        shutil.rmtree(save_folder)

    # Broadcast FID from rank 0 so all ranks can decide whether this is a new best.
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        fid_t = torch.tensor([fid_value], device='cuda', dtype=torch.float32)
        torch.distributed.broadcast(fid_t, src=0)
        fid_value = float(fid_t.item())

    torch.distributed.barrier()
    time.sleep(10)
    return fid_value


def save_sample_grid(model_without_ddp, vae, ema_params, args, epoch,
                     use_ema=True):
    """Generate `args.grid_num_samples` samples and save them as a single grid PNG.

    - Runs on rank 0 only; other ranks wait on a barrier.
    - Uses the same order mode as training (model_without_ddp.train_order), so an
      MAR-trained model samples with fresh random permutations per sample, while
      raster/reverse/fixed_random use their respective deterministic orders.
    - No FID / IS computation: this is a visual-only online eval.
    """
    if misc.is_main_process():
        model_without_ddp.eval()

        # Switch to EMA weights if requested.
        if use_ema:
            model_state_dict = copy.deepcopy(model_without_ddp.state_dict())
            ema_state_dict = copy.deepcopy(model_without_ddp.state_dict())
            for i, (name, _value) in enumerate(model_without_ddp.named_parameters()):
                assert name in ema_state_dict
                ema_state_dict[name] = ema_params[i]
            print("[grid-eval] switch to ema")
            model_without_ddp.load_state_dict(ema_state_dict)

        num_samples = int(args.grid_num_samples)
        bsz = int(args.eval_bsz)
        num_batches = (num_samples + bsz - 1) // bsz

        # Reproducible class labels across epochs so the grid is directly comparable.
        g = torch.Generator().manual_seed(int(args.grid_seed))
        all_labels = torch.randint(0, args.class_num, (num_samples,), generator=g).long().cuda()

        all_images = []
        t0 = time.time()
        for i in range(num_batches):
            labels = all_labels[i * bsz:(i + 1) * bsz]
            if labels.numel() == 0:
                break
            b = labels.numel()
            # Same order convention as training — re-sampled per batch for "mar" mode.
            orders = model_without_ddp.sample_orders_by_mode(b)
            with torch.no_grad():
                with _autocast(args):
                    tokens = model_without_ddp.sample_tokens(
                        bsz=b, num_iter=args.num_iter, cfg=1.0,
                        cfg_schedule=args.cfg_schedule, labels=labels,
                        temperature=args.temperature, orders=orders,
                        **_kv_cache_kwargs(args),
                    )
                    imgs = vae.decode(tokens / args.latent_scale)
            all_images.append(imgs.detach().float().cpu())

        images = torch.cat(all_images, dim=0)[:num_samples]
        images = ((images + 1) / 2).clamp(0, 1)

        save_dir = os.path.join(args.output_dir, "grid_eval")
        os.makedirs(save_dir, exist_ok=True)
        nrow = int(math.ceil(math.sqrt(num_samples)))
        order_tag = getattr(model_without_ddp, "train_order", "mar")
        save_path = os.path.join(
            save_dir, f"grid_order-{order_tag}_epoch{epoch:04d}.png"
        )
        vutils.save_image(images, save_path, nrow=nrow)
        print(f"[grid-eval] saved {num_samples} samples to {save_path} "
              f"(took {time.time() - t0:.1f}s)")

        # Switch back to non-EMA weights so training continues unaffected.
        if use_ema:
            print("[grid-eval] switch back from ema")
            model_without_ddp.load_state_dict(model_state_dict)

    if misc.is_dist_avail_and_initialized():
        torch.distributed.barrier()


def cache_latents(vae,
                  data_loader: Iterable,
                  device: torch.device,
                  args=None):
    metric_logger = misc.MetricLogger(delimiter="  ")
    header = 'Caching: '
    print_freq = 20

    for data_iter_step, (samples, _, paths) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):

        samples = samples.to(device, non_blocking=True)

        with torch.no_grad():
            posterior = vae.encode(samples)
            moments = posterior.parameters
            posterior_flip = vae.encode(samples.flip(dims=[3]))
            moments_flip = posterior_flip.parameters

        for i, path in enumerate(paths):
            save_path = os.path.join(args.cached_path, path + '.npz')
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            np.savez(save_path, moments=moments[i].cpu().numpy(), moments_flip=moments_flip[i].cpu().numpy())

        if misc.is_dist_avail_and_initialized():
            torch.cuda.synchronize()

    return
