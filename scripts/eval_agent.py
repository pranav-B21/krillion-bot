"""Evaluate the multi-turn KrillionToolEnv on val/test prompts using local MLX or an OpenAI-compatible endpoint."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
import urllib.request
from pathlib import Path

import numpy as np

from krillion.agent_env import KrillionToolEnv
from krillion.data import HIGH_TIERS, ROOT, load_sheets, load_splits
from krillion.tools import DEFAULT_CACHE, WikiToolBox

RESULTS = ROOT / "results"


def make_openai_generator(model: str, base_url: str, api_key: str, temp: float, max_tokens: int):
    url = base_url.rstrip("/") + "/chat/completions"

    def _gen(messages: list[dict]) -> str:
        payload = json.dumps({
            "model": model,
            "messages": messages,
            "temperature": temp,
            "max_tokens": max_tokens,
        }).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"] or ""

    return _gen


def make_mlx_generator(model_name: str, adapter: str | None, temp: float, max_tokens: int):
    from mlx_lm import generate as mlx_generate, load
    from mlx_lm.sample_utils import make_sampler

    model, tokenizer = load(model_name, adapter_path=adapter)
    sampler = make_sampler(temp=temp, top_p=0.95) if temp > 0 else None

    def _gen(messages: list[dict]) -> str:
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return mlx_generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=sampler)

    return _gen


def bootstrap(values, iters=2000, seed=0):
    rng = np.random.default_rng(seed)
    v = np.asarray(values, dtype=float)
    means = rng.choice(v, (iters, len(v))).mean(1)
    return [
        round(float(v.mean()), 4),
        round(float(np.percentile(means, 2.5)), 4),
        round(float(np.percentile(means, 97.5)), 4),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", required=True)
    ap.add_argument("--backend", choices=["mlx", "openai"], default="mlx")
    ap.add_argument("--model", default="mlx-community/Qwen2.5-7B-Instruct-4bit")
    ap.add_argument("--adapter")
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--max-guesses", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--match-mode", choices=["strict", "semi_strict"], default="semi_strict")
    ap.add_argument("--cache-path", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--offline-only", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    result_path = RESULTS / f"{args.name}.jsonl"
    summary_path = RESULTS / f"{args.name}.summary.json"
    if result_path.exists() or summary_path.exists():
        ap.error("run name already exists")

    sheets = load_sheets()
    keys = load_splits()[args.split]
    if args.limit:
        keys = random.Random(args.seed).sample(keys, min(args.limit, len(keys)))

    if args.backend == "openai":
        if not args.api_key:
            ap.error("--api-key or OPENAI_API_KEY required for openai backend")
        gen_fn = make_openai_generator(args.model, args.base_url, args.api_key, args.temp, args.max_tokens)
    else:
        gen_fn = make_mlx_generator(args.model, args.adapter, args.temp, args.max_tokens)

    toolbox = WikiToolBox(cache_path=args.cache_path, offline_only=args.offline_only)
    env = KrillionToolEnv(
        toolbox, max_turns=args.max_turns, max_guesses=args.max_guesses, match_mode=args.match_mode,
    )
    RESULTS.mkdir(exist_ok=True)
    rows = []
    t0 = time.time()
    try:
        with result_path.open("x") as f:
            for idx, key in enumerate(keys, 1):
                sheet = sheets[key]
                ep = env.run_episode(sheet, gen_fn)
                first_tier = ep.score["tiers"][0] if ep.score["tiers"] else None
                row = {
                    "key": key,
                    "prompt": sheet.prompt,
                    "category": sheet.category,
                    "sheet_size": len(sheet.answers),
                    "tool_calls": ep.tool_calls,
                    "episode_reward": ep.episode_reward,
                    "grounded_invalid": ep.grounded_invalid,
                    "ungrounded_invalid": ep.ungrounded_invalid,
                    "first_valid": first_tier is not None,
                    "first_deepcut_or_better": first_tier in HIGH_TIERS,
                    "first_krillion": first_tier == "krillion",
                    "score": ep.score,
                    "messages": ep.messages,
                }
                rows.append(row)
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(
                    f"[{idx}/{len(keys)}] {key} tools={ep.tool_calls} "
                    f"max={ep.score['list_max']} valid={ep.score['n_valid_unique']}/{len(ep.score['guesses'])} "
                    f"krillion={ep.score['hit_krillion']}",
                    flush=True,
                )
    finally:
        toolbox.close()

    elapsed = round(time.time() - t0, 1)
    summary = {
        "name": args.name,
        "backend": args.backend,
        "model": args.model,
        "adapter": args.adapter,
        "split": args.split,
        "prompts": len(rows),
        "elapsed_seconds": elapsed,
        "max_turns": args.max_turns,
        "max_guesses": args.max_guesses,
        "match_mode": args.match_mode,
        "mean_tool_calls": round(float(np.mean([r["tool_calls"] for r in rows])), 3),
        "episode_reward": bootstrap([r["episode_reward"] for r in rows]),
        "list_max": bootstrap([r["score"]["list_max"] for r in rows]),
        "list_sum": bootstrap([r["score"]["list_sum"] for r in rows]),
        "n_valid_unique": bootstrap([r["score"]["n_valid_unique"] for r in rows]),
        "hit_deepcut_or_better": bootstrap([r["score"]["hit_deepcut_or_better"] for r in rows]),
        "hit_krillion": bootstrap([r["score"]["hit_krillion"] for r in rows]),
        "first_valid": bootstrap([r["first_valid"] for r in rows]),
        "first_deepcut_or_better": bootstrap([r["first_deepcut_or_better"] for r in rows]),
        "first_krillion": bootstrap([r["first_krillion"] for r in rows]),
        "mean_grounded_invalid": round(float(np.mean([r["grounded_invalid"] for r in rows])), 3),
        "mean_ungrounded_invalid": round(float(np.mean([r["ungrounded_invalid"] for r in rows])), 3),
    }
    summary_path.write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
