"""
Verification: generate_anyorder must produce identical (offset, token) sequences
under use_kv_cache=True and use_kv_cache=False, given the same explicit `order`,
same prompt, and temperature=0 (greedy).

Run:
    python -m scripts.verify_anyorder_kvcache --model-tag anyorder_random_d24

Optionally check multiple checkpoints:
    python -m scripts.verify_anyorder_kvcache --model-tag anyorder_ar_d24
    python -m scripts.verify_anyorder_kvcache --model-tag anyorder_reverse_d24
    python -m scripts.verify_anyorder_kvcache --model-tag anyorder_fixed_random_d24
"""
import argparse
import torch

from nanochat.common import autodetect_device_type, compute_init, compute_cleanup, print0
from nanochat.checkpoint_manager import load_model


def build_orders(gen_len: int):
    """Return a list of (label, order) pairs to test."""
    g = torch.Generator(device="cpu").manual_seed(0)
    rand_perm = torch.randperm(gen_len - 1, generator=g).tolist()
    rand_perm = [0] + [x + 1 for x in rand_perm]  # convention: order[0] == 0
    rev = [0] + list(range(gen_len - 1, 0, -1))
    return [
        ("ar (identity)", list(range(gen_len))),
        ("reverse", rev),
        ("random_seed0", rand_perm),
    ]


def run_one(model, prompt_tokens, gen_len, order, use_kv_cache, bos_id):
    pairs = list(model.generate_anyorder(
        prompt_tokens=prompt_tokens,
        gen_len=gen_len,
        order=order,
        temperature=0.0,
        use_kv_cache=use_kv_cache,
        bos_token_id=bos_id,
    ))
    return pairs


def compare(label, pairs_naive, pairs_kv):
    if pairs_naive == pairs_kv:
        print0(f"  [{label}] PASS  ({len(pairs_naive)} tokens identical)")
        return True
    # find first mismatch for diagnostics
    n = min(len(pairs_naive), len(pairs_kv))
    first_diff = next(
        (i for i in range(n) if pairs_naive[i] != pairs_kv[i]),
        None,
    )
    print0(f"  [{label}] FAIL")
    print0(f"    naive len={len(pairs_naive)}  kv len={len(pairs_kv)}")
    if first_diff is not None:
        print0(f"    first mismatch at step {first_diff}: naive={pairs_naive[first_diff]} kv={pairs_kv[first_diff]}")
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="base", choices=["base", "sft", "rl"])
    parser.add_argument("--model-tag", required=True)
    parser.add_argument("--step", type=int, default=None)
    parser.add_argument("--gen-len", type=int, default=24)
    parser.add_argument("--device-type", default="")
    args = parser.parse_args()

    device_type = autodetect_device_type() if args.device_type == "" else args.device_type
    _, ddp_rank, _, _, device = compute_init(device_type)
    if ddp_rank != 0:
        compute_cleanup()
        return

    model, tokenizer, meta = load_model(args.source, device, phase="eval",
                                        model_tag=args.model_tag, step=args.step)
    train_order = model.config.train_order
    print0("=" * 80)
    print0(f"Model: {args.source}/{args.model_tag} step {meta['step']}  (train_order={train_order})")
    print0("=" * 80)

    bos_id = tokenizer.get_bos_token_id()
    # NOTE: empty prompt -> only [BOS] (T=1) trips an `assert T > 1` in the
    # naive path's smear logic, so we cannot exercise the equivalence test
    # there. Use only non-empty prompts for the comparison.
    prompts = [
        "The capital of France is",
        "If 5*x + 3 = 13, then x is",
    ]
    orders = build_orders(args.gen_len)

    all_pass = True
    for prompt in prompts:
        prompt_tokens = tokenizer(prompt, prepend="<|bos|>")
        print0("-" * 80)
        print0(f"PROMPT: {prompt!r}  (len={len(prompt_tokens)})")
        for label, order in orders:
            pairs_naive = run_one(model, prompt_tokens, args.gen_len, order, use_kv_cache=False, bos_id=bos_id)
            pairs_kv = run_one(model, prompt_tokens, args.gen_len, order, use_kv_cache=True, bos_id=bos_id)
            ok = compare(label, pairs_naive, pairs_kv)
            all_pass = all_pass and ok

    print0("=" * 80)
    print0("ALL PASS" if all_pass else "SOME FAILED")
    print0("=" * 80)
    compute_cleanup()


if __name__ == "__main__":
    main()
