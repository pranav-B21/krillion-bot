"""Sample the base policy and build a rejection-sampling LoRA dataset."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from krillion.data import ROOT, load_sheets, load_splits
from krillion.generation import generate
from krillion.match import SheetMatcher, normalize
from krillion.prompts import clean_output, messages


def accepted_rows(sheet, samples, rng):
    matcher = SheetMatcher(sheet.answers)
    seen = set()
    for text, _ in samples:
        guess = clean_output(text)
        hit = matcher.lookup(guess, strict=True)
        if hit is None or normalize(hit[0]) in seen:
            continue
        seen.add(normalize(hit[0]))
        tier = hit[1]
        keep = {"plankton": 0.1, "tooclever": 0.1, "schooler": 0.35}.get(tier, 1.0)
        if rng.random() < keep:
            yield {"messages": messages(sheet.prompt, answer=guess)}, tier


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--output", type=Path, default=ROOT / "data/sft/sft_rft")
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--style", default="plain", choices=["plain", "obscure"], help="Prompt used for sampling")
    ap.add_argument("--prompt-batch", type=int, default=4)
    ap.add_argument("--limit", type=int, help="Cap prompts per split for smoke runs")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if min(args.samples, args.prompt_batch, args.limit if args.limit is not None else 1) < 1:
        ap.error("sample, batch, and prompt limits must be positive")
    if args.output.exists():
        ap.error("output directory already exists")

    import mlx.core as mx
    from mlx_lm import load

    rng = random.Random(args.seed)
    mx.random.seed(args.seed)
    sheets, splits = load_sheets(), load_splits()
    model, tok = load(args.model)
    datasets = {}
    for split, filename in (("train", "train.jsonl"), ("val", "valid.jsonl")):
        keys = list(splits[split])
        rng.shuffle(keys)
        keys = keys[:args.limit]
        rows, counts = [], Counter()
        for i in range(0, len(keys), args.prompt_batch):
            batch = [sheets[k] for k in keys[i:i + args.prompt_batch]]
            samples = generate(model, tok, [s.prompt for s in batch], args.style, args.samples, 1.0, 24)
            for sheet, guesses in zip(batch, samples):
                for row, tier in accepted_rows(sheet, guesses, rng):
                    rows.append(row)
                    counts[tier] += 1
            if (i // args.prompt_batch + 1) % 10 == 0:
                print(f"{split}: {i + len(batch)}/{len(keys)} prompts, {len(rows)} retained", flush=True)
        if not rows:
            raise SystemExit(f"No accepted samples for {split}")
        rng.shuffle(rows)
        datasets[filename] = rows
        print(f"{split}: {len(rows)} examples, tiers {dict(counts)}", flush=True)

    args.output.mkdir(parents=True)
    for filename, rows in datasets.items():
        with (args.output / filename).open("x") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
