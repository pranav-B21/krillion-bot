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

from krillion.data import HIGH_TIERS, ROOT, TIERS, load_sheets, load_splits
from krillion.match import SheetMatcher, normalize
from krillion.generation import generate
from krillion.prompts import clean_output, parse_final_list
from krillion.reward import RewardConfig, pairwise_correct_mode_diversity, score_list_prompt

RESULTS = ROOT / "results"


LIST_METRICS = ("list_max", "list_sum", "hit_krillion", "n_valid_unique",
                "hit_deepcut_or_better", "n_invalid", "n_duplicates", "reward")


def list_summary(rows, config):
    if not rows:
        return {"prompts": 0}
    summary = {"prompts": len(rows)}
    for metric in LIST_METRICS:
        summary[metric] = bootstrap([np.mean([x[metric] for x in r["lists"]]) for r in rows])
        summary[f"greedy_{metric}"] = bootstrap([r["greedy_list"][metric] for r in rows])
    summary["list_valid_rate"] = bootstrap([
        np.mean([x["n_valid_unique"] / max(1, len(x["guesses"])) for x in r["lists"]])
        for r in rows
    ])
    summary["list_slot_valid_rate"] = bootstrap([
        np.mean([x["n_valid_unique"] / config.max_guesses for x in r["lists"]])
        for r in rows
    ])
    summary["multi_answer_rate"] = bootstrap([
        np.mean([len(x["guesses"]) >= 2 for x in r["lists"]])
        for r in rows
    ])
    answers = [normalize(g) for r in rows for x in r["lists"] for g in x["guesses"]]
    summary["list_answer_diversity"] = round(len(set(answers)) / max(1, len(answers)), 4)
    pcmds = []
    for r in rows:
        valid_matched = [
            normalize(m) for x in r["lists"] for m in x["matched"] if m
        ]
        val = pairwise_correct_mode_diversity(valid_matched)
        if val is not None:
            pcmds.append(val)
    summary["list_pcmd"] = round(float(np.mean(pcmds)), 4) if pcmds else None
    return summary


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
    ap.add_argument("--style", default="plain", choices=["plain", "obscure", "list"])
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--max-guesses", type=int, default=5)
    ap.add_argument("--max-tokens", type=int)
    ap.add_argument("--generation-batch-size", type=int, default=256)
    ap.add_argument("--list-ranking", choices=["sample", "logp", "sheet-oracle"], default="sample")
    ap.add_argument("--invalid-penalty", type=float, default=0.2)
    ap.add_argument("--duplicate-penalty", type=float, default=0.1)
    ap.add_argument("--krillion-bonus", type=float, default=0.0)
    ap.add_argument("--scale-by-sheet-size", action="store_true")
    ap.add_argument("--match-mode", choices=["strict", "semi_strict", "fuzzy"], default="strict")
    ap.add_argument("--reward-mode", choices=["linear", "convex"], default="linear")
    ap.add_argument("--size-cap", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    if args.max_tokens is None:
        args.max_tokens = 80 if args.style == "list" else 24
    if min(args.samples, args.max_guesses, args.max_tokens, args.size_cap, args.generation_batch_size) < 1:
        ap.error("sample, guess, token, and sheet-size limits must be positive")
    if not np.isfinite(args.temp) or args.temp < 0 or (args.limit is not None and args.limit < 1):
        ap.error("temperature must be nonnegative and limit must be positive")
    if args.style == "list" and args.list_ranking != "sample":
        ap.error("list ranking uses single-answer samples; choose plain or obscure style")
    config = RewardConfig(args.max_guesses, args.invalid_penalty, args.duplicate_penalty,
                          args.krillion_bonus, args.scale_by_sheet_size,
                          args.match_mode, args.reward_mode)
    result_path = RESULTS / f"{args.name}.jsonl"
    summary_path = RESULTS / f"{args.name}.summary.json"
    if result_path.exists() or summary_path.exists():
        ap.error("run name already exists")

    sheets = load_sheets()
    keys = load_splits()[args.split]
    if args.limit:
        keys = random.Random(args.seed).sample(keys, min(args.limit, len(keys)))
    prompts = [sheets[k].prompt for k in keys]

    import mlx.core as mx
    from mlx_lm import load

    mx.random.seed(args.seed)
    model, tok = load(args.model, adapter_path=args.adapter)
    t0 = time.time()
    greedy = [g[0][0] for g in generate(
        model, tok, prompts, args.style, 1, 0.0, args.max_tokens, max_guesses=args.max_guesses,
        completion_batch_size=args.generation_batch_size,
    )]
    samples = generate(
        model, tok, prompts, args.style, args.samples, args.temp, args.max_tokens,
        max_guesses=args.max_guesses, logprobs=args.list_ranking != "sample",
        completion_batch_size=args.generation_batch_size,
    )
    gen_s = time.time() - t0

    RESULTS.mkdir(exist_ok=True)
    per_prompt = []
    ranking = "native" if args.style == "list" else args.list_ranking
    with result_path.open("x") as f:
        for k, g, s in zip(keys, greedy, samples):
            sheet = sheets[k]
            matcher = SheetMatcher(sheet.answers)
            lists, greedy_list = score_list_prompt(matcher, g, s, config, ranking)
            if ranking == "native":
                # Also project each completion to its first guess for legacy metrics.
                first = lambda text: next(iter(parse_final_list(text)), "")
            else:
                first = clean_output
            first_samples = [first(text) for text, _ in s]
            r = score_prompt(matcher, first(g), first_samples, args.max_guesses)
            r.update(key=k, prompt=sheet.prompt, category=sheet.category, greedy=first(g),
                     samples=first_samples, sheet_size=len(sheet.answers), lists=lists,
                     greedy_list=greedy_list, completions=[text for text, _ in s],
                     greedy_completion=g)
            if args.list_ranking != "sample":
                r["mean_token_logprobs"] = [score for _, score in s]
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
        "first_guess_deepcut_or_better": bootstrap([
            np.mean([t in HIGH_TIERS for t in r["tiers"]]) for r in per_prompt
        ]),
        "first_guess_krillion": bootstrap([
            np.mean([t == "krillion" for t in r["tiers"]]) for r in per_prompt
        ]),
        "any_sample_krillion": bootstrap([
            any(t == "krillion" for t in r["tiers"]) for r in per_prompt
        ]),
    }
    first_pcmds = [
        v for r in per_prompt
        if (v := pairwise_correct_mode_diversity([normalize(m) for m in r["matched"] if m])) is not None
    ]
    summary["pcmd"] = round(float(np.mean(first_pcmds)), 4) if first_pcmds else None
    summary.update(list_ranking=ranking, seed=args.seed, max_tokens=args.max_tokens,
                   generation_batch_size=args.generation_batch_size,
                   list_reward_config=vars(config), size_cap=args.size_cap)
    summary.update(list_summary(per_prompt, config))
    summary["size_matched"] = list_summary(
        [r for r in per_prompt if r["sheet_size"] <= args.size_cap], config
    )
    with summary_path.open("x") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
