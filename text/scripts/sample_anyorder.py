"""
Lightweight any-order sampling script.

Bypasses `nanochat.engine.Engine` (which is built around chat / tool-use /
stop-token state machines) and calls `model.generate_anyorder` directly.

Inference order is decoupled from training order:
  * `--order-mode {ar,reverse,fixed_random,random}` overrides the order
    used at inference. Default (none) inherits the checkpoint's
    `train_order`.
  * `fixed_random` uses the model's saved `fixed_order` buffer (the same
    permutation seen during training).
  * `random` can be made reproducible with `--order-seed`.

Examples:

    # AR checkpoint, default prompts, greedy
    python -m scripts.sample_anyorder --model-tag anyorder_ar_d24

    # Reverse checkpoint, custom prompt, 32 tokens, temperature 0.8, 4 samples
    python -m scripts.sample_anyorder \\
        --model-tag anyorder_reverse_d24 \\
        --prompt "The capital of France is" \\
        --gen-len 32 --temperature 0.8 --num-samples 4

    # Override order for a fixed_random model -> sample in reverse instead
    python -m scripts.sample_anyorder \\
        --model-tag anyorder_fixed_random_d24 \\
        --order-mode reverse
"""
import argparse
import torch

from nanochat.common import autodetect_device_type, compute_init, compute_cleanup, print0
from nanochat.checkpoint_manager import load_model
from nanochat.gpt_anyorder import VALID_TRAIN_ORDERS


DEFAULT_PROMPTS = [
    "The capital of France is",
    "The chemical symbol of gold is",
    "If yesterday was Friday, then tomorrow will be",
    "The opposite of hot is",
    "The planets of the solar system are:",
    "My favorite color is",
    "If 5*x + 3 = 13, then x is",
    ""
]


def parse_args():
    p = argparse.ArgumentParser(description="Any-order sampling from a nanochat checkpoint")
    p.add_argument("--source", type=str, default="base", choices=["base", "sft", "rl"],
                   help="Checkpoint family to load from (default: base)")
    p.add_argument("--model-tag", type=str, required=True, help="Checkpoint tag (e.g. anyorder_ar_d24)")
    p.add_argument("--step", type=int, default=None, help="Checkpoint step (default: latest)")
    p.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")

    p.add_argument("--prompt", action="append", default=None,
                   help="A single prompt (repeatable). If omitted, a default prompt set is used.")
    p.add_argument("--gen-len", type=int, default=32, help="Number of tokens to generate per sample")
    p.add_argument("--num-samples", type=int, default=1, help="Independent samples per prompt")

    p.add_argument("--order-mode", type=str, default=None, choices=list(VALID_TRAIN_ORDERS),
                   help="Inference order. Default: inherit train_order from checkpoint.")
    p.add_argument("--order-seed", type=int, default=None, help="Seed for 'random' order reproducibility")

    p.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
    p.add_argument("--top-k", type=int, default=None, help="Optional top-k filter")
    p.add_argument("--seed", type=int, default=42, help="Token-sampling RNG seed")

    p.add_argument("--no-kv-cache", action="store_true", help="Use the naive O(N^2) path (mainly for debugging)")
    p.add_argument("--show-gen-order", action="store_true",
                   help="Also print the natural-position offsets used at each generation step")
    return p.parse_args()


def assemble_natural_order(prompt_tokens, gen_pairs, gen_len):
    """gen_pairs: list of (natural_offset, token_id) yielded by generate_anyorder.
    Returns the full token sequence in natural order: prompt + [gen tokens placed at offsets]."""
    P = len(prompt_tokens)
    out = [None] * gen_len
    for offset, tok in gen_pairs:
        assert 0 <= offset < gen_len
        assert out[offset] is None, f"duplicate offset {offset} in generation order"
        out[offset] = tok
    assert all(t is not None for t in out), "missing offsets in generation"
    return list(prompt_tokens) + out


def main():
    args = parse_args()

    device_type = autodetect_device_type() if args.device_type == "" else args.device_type
    _, ddp_rank, _, _, device = compute_init(device_type)
    if ddp_rank != 0:
        # Sampling is single-process; if launched under torchrun, only rank 0 does work.
        compute_cleanup()
        return

    model, tokenizer, meta = load_model(args.source, device, phase="eval",
                                        model_tag=args.model_tag, step=args.step)
    train_order = model.config.train_order
    used_order = args.order_mode if args.order_mode is not None else train_order
    print0("=" * 80)
    print0(f"Model: {args.source}/{args.model_tag} step {meta['step']}  (train_order={train_order})")
    print0(f"Inference order: {used_order}"
           + (f"  (overrides train_order)" if args.order_mode and args.order_mode != train_order else ""))
    print0(f"gen_len={args.gen_len}  num_samples={args.num_samples}  "
           f"temperature={args.temperature}  top_k={args.top_k}  kv_cache={not args.no_kv_cache}")
    print0("=" * 80)

    prompts = args.prompt if args.prompt else DEFAULT_PROMPTS
    use_kv_cache = not args.no_kv_cache

    for prompt in prompts:
        prompt_tokens = tokenizer(prompt, prepend="<|bos|>")
        print0("-" * 80)
        print0(f"PROMPT: {prompt!r}  (len={len(prompt_tokens)})")
        for s in range(args.num_samples):
            # Bump per-sample sampling seed so multiple samples differ at temperature > 0.
            sample_seed = args.seed + s
            order_seed = None if args.order_seed is None else args.order_seed + s
            pairs = list(model.generate_anyorder(
                prompt_tokens=prompt_tokens,
                gen_len=args.gen_len,
                order_mode=args.order_mode,
                order_seed=order_seed,
                temperature=args.temperature,
                top_k=args.top_k,
                seed=sample_seed,
                use_kv_cache=use_kv_cache,
                bos_token_id=tokenizer.get_bos_token_id(),
            ))
            full_tokens = assemble_natural_order(prompt_tokens, pairs, args.gen_len)
            decoded = tokenizer.decode(full_tokens)
            tag = f"  [sample {s}]" if args.num_samples > 1 else ""
            print0(f"OUTPUT{tag}: {decoded}")
            if args.show_gen_order:
                offsets = [off for off, _ in pairs]
                print0(f"  gen offsets: {offsets}")

    compute_cleanup()


if __name__ == "__main__":
    main()
