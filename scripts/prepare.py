"""Build date-based splits and the two LoRA training sets.

sft_all  : answers drawn uniformly from each training prompt's full accepted sheet.
sft_high : answers drawn only from the Deep Cut and One in a Krillion tiers.
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from krillion.data import HIGH_TIERS, ROOT, SPLITS, load_sheets, make_splits
from krillion.prompts import messages

SFT = ROOT / "data" / "sft"


def write_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def examples(sheets, keys, per_prompt, tiers, rng):
    rows, tier_counts = [], Counter()
    for k in keys:
        pool = [(a, t) for a, (t, _) in sheets[k].answers.items() if tiers is None or t in tiers]
        for a, t in rng.sample(pool, min(per_prompt, len(pool))):
            rows.append({"messages": messages(sheets[k].prompt, answer=a)})
            tier_counts[t] += 1
    rng.shuffle(rows)
    return rows, tier_counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-prompt", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    sheets = load_sheets()
    splits = make_splits(sheets)
    SPLITS.write_text(json.dumps(splits, indent=1))
    for name in ("train", "val", "test"):
        keys = splits[name]
        dates = sorted({sheets[k].date for k in keys})
        print(f"{name}: {len(keys)} prompts, {dates[0]} to {dates[-1]}")
    print("dropped near-duplicate held-out prompts:", splits["dropped_near_duplicates"])

    for variant, tiers in (("sft_all", None), ("sft_high", HIGH_TIERS)):
        rng = random.Random(args.seed)
        train, counts = examples(sheets, splits["train"], args.per_prompt, tiers, rng)
        valid, _ = examples(sheets, splits["val"], 8, tiers, rng)
        write_jsonl(SFT / variant / "train.jsonl", train)
        write_jsonl(SFT / variant / "valid.jsonl", valid)
        print(f"{variant}: {len(train)} train / {len(valid)} valid examples, tiers {dict(counts)}")


if __name__ == "__main__":
    main()
