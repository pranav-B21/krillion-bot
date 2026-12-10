"""Train an MLX LoRA policy on ranked groups of offline Krillion list rewards (Dr. GRPO / GRPO)."""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np

from krillion.data import load_sheets, load_splits
from krillion.generation import prompt_ids
from krillion.match import SheetMatcher, normalize
from krillion.prompts import parse_final_list
from krillion.reward import RewardConfig, score_list
from krillion.rl import group_advantages, should_update_group


def rollout(model, tokenizer, prompt, group_size, max_tokens, temp=1.0):
    from mlx_lm.generate import BatchGenerator
    from mlx_lm.sample_utils import make_sampler

    generator = BatchGenerator(
        model, max_tokens=max_tokens, sampler=make_sampler(temp=temp, top_p=0.95),
        stop_tokens=[[t] for t in tokenizer.eos_token_ids],
        completion_batch_size=group_size, prefill_batch_size=group_size,
    )
    try:
        uids = generator.insert([prompt] * group_size, [max_tokens] * group_size)
        tokens = {uid: [] for uid in uids}
        old_logps = {uid: [] for uid in uids}
        while responses := generator.next_generated():
            for response in responses:
                tokens[response.uid].append(response.token)
                old_logps[response.uid].append(response.logprobs[response.token].item())
    finally:
        generator.close()
    texts = [tokenizer.decode(tokens[uid], skip_special_tokens=True) for uid in uids]
    return texts, [tokens[uid] for uid in uids], [old_logps[uid] for uid in uids]


def pack_group(prompt, tokens, old_logps):
    import mlx.core as mx

    width = max(1, max(map(len, tokens)))
    # Each prompt is identical within a group. Right padding leaves every
    # active position's causal context intact.
    inputs = mx.array([prompt + row + [0] * (width - len(row)) for row in tokens])
    old = mx.array([row + [0.0] * (width - len(row)) for row in old_logps], dtype=mx.float32)
    mask = mx.arange(width)[None, :] < mx.array([len(row) for row in tokens])[:, None]
    return inputs, old, mask


def compute_ref_logps(model, ref_params, inputs, prompt_length):
    import mlx.core as mx
    from mlx.nn.losses import cross_entropy
    from mlx.utils import tree_flatten, tree_unflatten

    cur_params = list(tree_flatten(model.trainable_parameters()))
    model.update(tree_unflatten(ref_params))
    logits = model(inputs[:, :-1])[:, prompt_length - 1:, :].astype(mx.float32)
    ref_logps = mx.stop_gradient(-cross_entropy(logits, inputs[:, prompt_length:], reduction="none"))
    mx.eval(ref_logps)
    model.update(tree_unflatten(cur_params))
    return ref_logps


def grpo_loss(
    model, inputs, prompt_length, old_logps, ref_logps, mask, advantages,
    *, max_tokens: int, kl_coef: float, clip_low: float, clip_high: float, length_norm: str,
):
    import mlx.core as mx
    from mlx.nn.losses import cross_entropy

    logits = model(inputs[:, :-1])[:, prompt_length - 1:, :].astype(mx.float32)
    token_logps = -cross_entropy(logits, inputs[:, prompt_length:], reduction="none")
    log_ratio = mx.where(mask, mx.clip(token_logps - old_logps, -20.0, 20.0), 0.0)
    ratio = mx.exp(log_ratio)
    advantage = advantages[:, None]
    objective = mx.minimum(ratio * advantage, mx.clip(ratio, clip_low, clip_high) * advantage)

    if length_norm == "fixed":
        denom = float(max_tokens)
    else:
        denom = mx.maximum(mx.sum(mask, axis=1), 1.0)
    pg_loss = -mx.mean(mx.sum(mx.where(mask, objective, 0.0), axis=1) / denom)

    if ref_logps is not None and kl_coef > 0:
        diff = mx.where(mask, mx.clip(ref_logps - token_logps, -20.0, 20.0), 0.0)
        # Schulman unbiased k3 KL estimator: exp(log_ref - log_pi) - (log_ref - log_pi) - 1
        per_tok_kl = mx.where(mask, mx.exp(diff) - diff - 1.0, 0.0)
        kl_loss = mx.mean(mx.sum(per_tok_kl, axis=1) / denom)
        return pg_loss + kl_coef * kl_loss, kl_loss
    return pg_loss, mx.array(0.0, dtype=mx.float32)


def rollout_signature(score: dict) -> str:
    matched = sorted(normalize(m) for m in score["matched"] if m)
    return "|".join(matched) if matched else "__none__"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rft-adapter", type=Path, required=True, help="Warm-start LoRA adapter")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--algo", choices=["dr_grpo", "grpo"], default="dr_grpo")
    ap.add_argument("--steps", type=int, default=320, help="Number of prompt groups sampled")
    ap.add_argument("--prompts-per-step", type=int, default=8, help="Active prompt groups per optimizer step")
    ap.add_argument("--updates-per-batch", type=int, default=1, help="Gradient steps per accumulated batch")
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=80)
    ap.add_argument("--max-guesses", type=int, default=5)
    ap.add_argument("--sheet-cap", type=int, default=0, help="Max train sheet size (0 = no cap)")
    ap.add_argument("--match-mode", choices=["strict", "semi_strict"], default="semi_strict")
    ap.add_argument("--reward-mode", choices=["convex", "linear"], default="convex")
    ap.add_argument("--invalid-penalty", type=float, default=0.2)
    ap.add_argument("--duplicate-penalty", type=float, default=0.15)
    ap.add_argument("--krillion-bonus", type=float, default=0.0)
    ap.add_argument("--scale-by-sheet-size", action="store_true")
    ap.add_argument("--uniqueness-alpha", type=float, default=0.3)
    ap.add_argument("--no-outcome-filter", action="store_true")
    ap.add_argument("--kl-coef", type=float, default=0.02)
    ap.add_argument("--clip-low", type=float, default=0.8)
    ap.add_argument("--clip-high", type=float, default=1.28)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--learning-rate", type=float, default=1e-5)
    ap.add_argument("--save-every", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if (min(args.steps, args.prompts_per_step, args.updates_per_batch, args.max_tokens, args.save_every) < 1
            or args.group_size < 2 or args.sheet_cap < 0):
        ap.error("invalid step, batch, token, sheet-cap, or group-size parameter")
    if args.learning_rate <= 0 or not math.isfinite(args.learning_rate):
        ap.error("learning rate must be positive and finite")
    if args.output.exists():
        ap.error("output directory already exists")

    config = RewardConfig(
        args.max_guesses, args.invalid_penalty, args.duplicate_penalty,
        args.krillion_bonus, args.scale_by_sheet_size, args.match_mode, args.reward_mode,
    )
    adapter_config = json.loads((args.rft_adapter / "adapter_config.json").read_text())
    if (adapter_config.get("fine_tune_type", "lora") != "lora"
            or "sft_high" in {args.rft_adapter.resolve().name, Path(adapter_config.get("data") or "").name}):
        ap.error("warm start must be an RFT LoRA adapter")

    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_map

    from mlx_lm import load

    sheets = load_sheets()
    train_keys = load_splits()["train"]
    keys = [k for k in train_keys if args.sheet_cap == 0 or len(sheets[k].answers) <= args.sheet_cap]
    if not keys:
        ap.error("no training sheets meet the size cap")

    rng = random.Random(args.seed)
    mx.random.seed(args.seed)
    model, tokenizer = load(args.model, adapter_path=str(args.rft_adapter))
    model.freeze()
    for _, module in model.named_modules():
        if "lora_a" in module and "lora_b" in module:
            module.unfreeze(keys=["lora_a", "lora_b"], recurse=False, strict=True)
    trainable = list(tree_flatten(model.trainable_parameters()))
    if not trainable:
        ap.error("no trainable LoRA weights were loaded")
    # Eval mode keeps LoRA dropout off for both sampling and teacher forcing.
    model.eval()
    ref_params = [(k, v) for k, v in trainable]
    mx.eval([v for _, v in ref_params])

    optimizer = optim.AdamW(learning_rate=args.learning_rate, weight_decay=0.0)
    normalize_std = args.algo == "grpo"
    length_norm = "fixed" if args.algo == "dr_grpo" else "seq"

    last_kl_val = [mx.array(0.0, dtype=mx.float32)]

    def loss_fn(model, inputs, prompt_length, old_logps, ref_logps, mask, advantages):
        loss, kl = grpo_loss(
            model, inputs, prompt_length, old_logps, ref_logps, mask, advantages,
            max_tokens=args.max_tokens, kl_coef=args.kl_coef,
            clip_low=args.clip_low, clip_high=args.clip_high, length_norm=length_norm,
        )
        last_kl_val[0] = mx.stop_gradient(kl)
        return loss

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    args.output.mkdir(parents=True)
    (args.output / "adapter_config.json").write_text(json.dumps(adapter_config, indent=2))
    (args.output / "grpo_config.json").write_text(json.dumps(vars(args), default=str, indent=2))

    updates = 0
    skipped = 0
    pending_batch = []

    def apply_batch(batch_items):
        nonlocal updates
        last_loss, last_kl, last_grad_norm = 0.0, 0.0, 0.0
        for _ in range(args.updates_per_batch):
            accum_grads = None
            losses, kls = [], []
            for item in batch_items:
                inputs, prompt_len, old, ref, mask, adv = item
                loss, grads = loss_and_grad(model, inputs, prompt_len, old, ref, mask, adv)
                kl = last_kl_val[0]
                mx.eval(loss, kl, grads)
                losses.append(loss.item())
                kls.append(kl.item())
                accum_grads = grads if accum_grads is None else tree_map(lambda a, b: a + b, accum_grads, grads)
            avg_grads = tree_map(lambda g: g / len(batch_items), accum_grads)
            if args.grad_clip > 0:
                avg_grads, grad_norm = optim.clip_grad_norm(avg_grads, args.grad_clip)
                last_grad_norm = grad_norm.item()
            optimizer.update(model, avg_grads)
            mx.eval(model.parameters(), optimizer.state)
            updates += 1
            last_loss = float(np.mean(losses))
            last_kl = float(np.mean(kls))
        return last_loss, last_kl, last_grad_norm

    with (args.output / "training.jsonl").open("x") as log:
        for step in range(1, args.steps + 1):
            if (step - 1) % len(keys) == 0:
                rng.shuffle(keys)
            sheet = sheets[keys[(step - 1) % len(keys)]]
            prompt = prompt_ids(tokenizer, sheet.prompt, "list", config.max_guesses)
            texts, tokens, old_logps = rollout(
                model, tokenizer, prompt, args.group_size, args.max_tokens, temp=args.temp
            )
            matcher = SheetMatcher(sheet.answers)
            scores = [score_list(matcher, parse_final_list(text), config) for text in texts]
            rewards = [row["reward"] for row in scores]
            active = should_update_group(scores, filter_outcome=not args.no_outcome_filter)
            advantages = (
                group_advantages(
                    rewards,
                    normalize_std=normalize_std,
                    signatures=[rollout_signature(s) for s in scores],
                    uniqueness_alpha=args.uniqueness_alpha,
                )
                if active else np.zeros(len(rewards), dtype=np.float32)
            )

            loss = kl = grad_norm = None
            if active and np.any(advantages):
                inputs, old, mask = pack_group(prompt, tokens, old_logps)
                ref = compute_ref_logps(model, ref_params, inputs, len(prompt)) if args.kl_coef > 0 else None
                pending_batch.append((inputs, len(prompt), old, ref, mask, mx.array(advantages)))
            else:
                skipped += 1

            if len(pending_batch) >= args.prompts_per_step or (step == args.steps and pending_batch):
                loss, kl, grad_norm = apply_batch(pending_batch)
                pending_batch.clear()

            report = {
                "step": step,
                "key": sheet.key,
                "sheet_size": len(sheet.answers),
                "updates": updates,
                "skipped": skipped,
                "active": active,
                "loss": loss,
                "kl": kl,
                "grad_norm": grad_norm,
                "reward": float(np.mean(rewards)),
                "list_max": float(np.mean([r["list_max"] for r in scores])),
                "n_valid_unique": float(np.mean([r["n_valid_unique"] for r in scores])),
                "multi_answer_rate": float(np.mean([len(r["guesses"]) >= 2 for r in scores])),
                "deepcut_rate": float(np.mean([r["hit_deepcut_or_better"] for r in scores])),
                "krillion_rate": float(np.mean([r["hit_krillion"] for r in scores])),
            }
            print(json.dumps(report), file=log, flush=True)
            if step % args.save_every == 0 or step == args.steps:
                print(json.dumps(report), flush=True)
                tmp = args.output / "adapters.pending.safetensors"
                mx.save_safetensors(str(tmp), dict(tree_flatten(model.trainable_parameters())))
                tmp.replace(args.output / "adapters.safetensors")


if __name__ == "__main__":
    main()
