"""Train an MLX LoRA policy on ranked groups of offline Krillion list rewards."""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np

from krillion.data import load_sheets, load_splits
from krillion.generation import prompt_ids
from krillion.match import SheetMatcher
from krillion.prompts import parse_final_list
from krillion.reward import RewardConfig, score_list
from krillion.rl import group_advantages


def rollout(model, tokenizer, prompt, group_size, max_tokens):
    from mlx_lm.generate import BatchGenerator
    from mlx_lm.sample_utils import make_sampler

    generator = BatchGenerator(
        model, max_tokens=max_tokens, sampler=make_sampler(temp=1.0),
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


def update_group(model, optimizer, loss_and_grad, prompt, tokens, old_logps, advantages):
    import mlx.core as mx

    width = max(map(len, tokens))
    # Each prompt is identical within a group. Right padding leaves every
    # active position's causal context intact.
    inputs = mx.array([prompt + row + [0] * (width - len(row)) for row in tokens])
    old = mx.array([row + [0.0] * (width - len(row)) for row in old_logps])
    mask = mx.arange(width)[None, :] < mx.array([len(row) for row in tokens])[:, None]
    loss, grads = loss_and_grad(model, inputs, len(prompt), old, mask, mx.array(advantages))
    optimizer.update(model, grads)
    mx.eval(model.parameters(), optimizer.state, loss)
    return loss.item()


def grpo_loss(model, inputs, prompt_length, old_logps, mask, advantages):
    import mlx.core as mx
    from mlx.nn.losses import cross_entropy

    logits = model(inputs[:, :-1])[:, prompt_length - 1:, :].astype(mx.float32)
    token_logps = -cross_entropy(logits, inputs[:, prompt_length:], reduction="none")
    log_ratio = mx.where(mask, token_logps - old_logps, 0.0)
    ratio = mx.exp(log_ratio)
    advantage = advantages[:, None]
    objective = mx.minimum(ratio * advantage, mx.clip(ratio, 0.8, 1.2) * advantage)
    return -mx.mean(mx.sum(mx.where(mask, objective, 0.0), axis=1) / mx.sum(mask, axis=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rft-adapter", type=Path, required=True, help="Adapter from rejection-sampling SFT")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--steps", type=int, default=300, help="Number of prompt groups")
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=80)
    ap.add_argument("--max-guesses", type=int, default=5)
    ap.add_argument("--sheet-cap", type=int, default=500)
    ap.add_argument("--invalid-penalty", type=float, default=0.2)
    ap.add_argument("--duplicate-penalty", type=float, default=0.1)
    ap.add_argument("--krillion-bonus", type=float, default=0.0)
    ap.add_argument("--scale-by-sheet-size", action="store_true")
    ap.add_argument("--learning-rate", type=float, default=1e-5)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if min(args.steps, args.sheet_cap, args.max_tokens, args.save_every) < 1 or args.group_size < 2:
        ap.error("steps, cap, tokens, and save interval must be positive; group size must be at least two")
    if args.learning_rate <= 0 or not math.isfinite(args.learning_rate):
        ap.error("learning rate must be positive and finite")
    if args.output.exists():
        ap.error("output directory already exists")
    config = RewardConfig(args.max_guesses, args.invalid_penalty, args.duplicate_penalty,
                          args.krillion_bonus, args.scale_by_sheet_size)
    adapter_config = json.loads((args.rft_adapter / "adapter_config.json").read_text())
    if (adapter_config.get("fine_tune_type", "lora") != "lora"
            or "sft_high" in {args.rft_adapter.resolve().name, Path(adapter_config.get("data") or "").name}):
        ap.error("warm start must be an RFT LoRA adapter")

    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from mlx_lm import load

    sheets = load_sheets()
    keys = [k for k in load_splits()["train"] if len(sheets[k].answers) <= args.sheet_cap]
    if not keys:
        ap.error("no training sheets meet the size cap")
    rng = random.Random(args.seed)
    mx.random.seed(args.seed)
    model, tokenizer = load(args.model, adapter_path=str(args.rft_adapter))
    model.freeze()
    for _, module in model.named_modules():
        if "lora_a" in module and "lora_b" in module:
            module.unfreeze(keys=["lora_a", "lora_b"], recurse=False, strict=True)
    if not tree_flatten(model.trainable_parameters()):
        ap.error("no trainable LoRA weights were loaded")
    # Eval mode keeps LoRA dropout off for both sampling and teacher forcing.
    model.eval()
    optimizer = optim.Adam(learning_rate=args.learning_rate)
    loss_and_grad = nn.value_and_grad(model, grpo_loss)
    args.output.mkdir(parents=True)
    (args.output / "adapter_config.json").write_text(json.dumps(adapter_config, indent=2))
    (args.output / "grpo_config.json").write_text(json.dumps(vars(args), default=str, indent=2))

    updates = 0
    with (args.output / "training.jsonl").open("x") as log:
        for step in range(1, args.steps + 1):
            if (step - 1) % len(keys) == 0:
                rng.shuffle(keys)
            sheet = sheets[keys[(step - 1) % len(keys)]]
            prompt = prompt_ids(tokenizer, sheet.prompt, "list", config.max_guesses)
            texts, tokens, old_logps = rollout(model, tokenizer, prompt, args.group_size, args.max_tokens)
            matcher = SheetMatcher(sheet.answers)
            scores = [score_list(matcher, parse_final_list(text), config) for text in texts]
            rewards = [row["reward"] for row in scores]
            advantages = group_advantages(rewards)
            loss = None
            if np.any(advantages):
                loss = update_group(model, optimizer, loss_and_grad, prompt, tokens, old_logps, advantages)
                updates += 1
            report = {"step": step, "key": sheet.key, "updates": updates, "loss": loss,
                      "reward": float(np.mean(rewards)),
                      "list_max": float(np.mean([r["list_max"] for r in scores])),
                      "n_valid_unique": float(np.mean([r["n_valid_unique"] for r in scores]))}
            print(json.dumps(report), file=log, flush=True)
            if step % args.save_every == 0 or step == args.steps:
                print(json.dumps(report), flush=True)
                tmp = args.output / "adapters.pending.safetensors"
                mx.save_safetensors(str(tmp), dict(tree_flatten(model.trainable_parameters())))
                tmp.replace(args.output / "adapters.safetensors")


if __name__ == "__main__":
    main()
