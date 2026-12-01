"""Generate guesses for held-out prompts and score them against the real answer sheets.

A guess missing from the sheet counts as invalid ("made up"). The public sheets
lack the game's hidden aliases, so treat that rate as an upper bound.
"""

import argparse
import json
import random
import time
from collections import Counter

import numpy as np
from mlx_lm import batch_generate, load
from mlx_lm.sample_utils import make_sampler

from krillion.data import ROOT, TIERS, load_sheets, load_splits
from krillion.match import SheetMatcher, normalize
from krillion.prompts import clean_output, messages

RESULTS = ROOT / "results"


def generate(model, tok, prompts, style, n, temp, max_tokens):
    ids = [tok.apply_chat_template(messages(p, style), add_generation_prompt=True) for p in prompts]
    sampler = make_sampler(temp=temp, top_p=0.95) if temp > 0 else None
    out = batch_generate(
        model, tok, [i for i in ids for _ in range(n)], max_tokens=max_tokens,
        sampler=sampler, completion_batch_size=256, prefill_batch_size=64,
    )
    texts = [clean_output(t) for t in out.texts]
    return [texts[i * n:(i + 1) * n] for i in range(len(prompts))]


def score_prompt(matcher, greedy, samples, max_guesses):
    hits = [matcher.lookup(g) for g in samples]
    ordered, seen = [], set()
    for g, h in zip(samples, hits):
        n = normalize(g)
        if n and n not in seen:
            seen.add(n)
            ordered.append(h)
    game = next((h[2] for h in ordered[:max_guesses] if h), 0)
    g_hit = matcher.lookup(greedy)
    return {
        "valid": [h is not None for h in hits],
        "points": [h[2] if h else 0 for h in hits],
        "tiers": [h[1] if h else None for h in hits],
        "matched": [h[0] if h else None for h in hits],
        "unique_rate": len(seen) / len(samples),
        "game_points": game,
        "greedy_points": g_hit[2] if g_hit else 0,
        "greedy_valid": g_hit is not None,
    }


def bootstrap(values, iters=2000, seed=0):
    rng = np.random.default_rng(seed)
    v = np.asarray(values, dtype=float)
    means = rng.choice(v, (iters, len(v))).mean(1)
    return [round(float(v.mean()), 4), round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter")
    ap.add_argument("--style", default="plain", choices=["plain", "obscure"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--max-guesses", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=24)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    sheets = load_sheets()
    keys = load_splits()[args.split]
    if args.limit:
        keys = random.Random(0).sample(keys, args.limit)
    prompts = [sheets[k].prompt for k in keys]

    model, tok = load(args.model, adapter_path=args.adapter)
    t0 = time.time()
    greedy = [g[0] for g in generate(model, tok, prompts, args.style, 1, 0.0, args.max_tokens)]
    samples = generate(model, tok, prompts, args.style, args.samples, args.temp, args.max_tokens)
    gen_s = time.time() - t0

    RESULTS.mkdir(exist_ok=True)
    per_prompt = []
    with (RESULTS / f"{args.name}.jsonl").open("w") as f:
        for k, g, s in zip(keys, greedy, samples):
            r = score_prompt(SheetMatcher(sheets[k].answers), g, s, args.max_guesses)
            r.update(key=k, prompt=sheets[k].prompt, category=sheets[k].category, greedy=g, samples=s)
            per_prompt.append(r)
            f.write(json.dumps(r) + "\n")

    valid_tiers = Counter(t for r in per_prompt for t in r["tiers"] if t)
    n_valid = sum(valid_tiers.values())
    summary = {
        "name": args.name, "model": args.model, "adapter": args.adapter, "style": args.style,
        "split": args.split, "prompts": len(keys), "samples": args.samples, "temp": args.temp,
        "generation_seconds": round(gen_s, 1),
        "valid_rate": bootstrap([np.mean(r["valid"]) for r in per_prompt]),
        "points_per_guess": bootstrap([np.mean(r["points"]) for r in per_prompt]),
        "points_per_valid_guess": round(sum(sum(r["points"]) for r in per_prompt) / max(n_valid, 1), 2),
        "high_tier_share_of_valid": round((valid_tiers["deepcut"] + valid_tiers["krillion"]) / max(n_valid, 1), 4),
        "valid_tier_mix": {t: round(valid_tiers[t] / max(n_valid, 1), 4) for t in TIERS},
        "unique_rate": round(float(np.mean([r["unique_rate"] for r in per_prompt])), 4),
        f"game_points_{args.max_guesses}_guesses": bootstrap([r["game_points"] for r in per_prompt]),
        "greedy_valid_rate": bootstrap([r["greedy_valid"] for r in per_prompt]),
        "greedy_points": bootstrap([r["greedy_points"] for r in per_prompt]),
    }
    (RESULTS / f"{args.name}.summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
