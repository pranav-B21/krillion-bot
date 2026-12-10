"""Group accepted rejection-sampling answers into list-format LoRA examples."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from krillion.data import ROOT, load_sheets, load_splits
from krillion.match import SheetMatcher, normalize
from krillion.prompts import list_messages


def list_examples(source, sheets, max_guesses):
    prompt_counts = Counter(sheet.prompt for sheet in sheets)
    matchers = {
        sheet.prompt: SheetMatcher(sheet.answers)
        for sheet in sheets if prompt_counts[sheet.prompt] == 1
    }
    candidates = defaultdict(dict)
    for line in source:
        _, question, response = json.loads(line)["messages"]
        prompt, answer = question["content"], response["content"]
        matcher = matchers.get(prompt)
        if matcher is None:
            continue
        hit = matcher.lookup(answer, strict=True)
        if hit:
            candidates[prompt][normalize(hit[0])] = (answer, hit[2])

    for prompt, answers in candidates.items():
        if len(answers) < 2:
            continue
        ranked = sorted(answers.values(), key=lambda entry: -entry[1])[:max_guesses]
        lines = ["<answer>", *(f"- {answer}" for answer, _ in ranked), "</answer>"]
        chat = list_messages(prompt, max_guesses)
        chat.append({"role": "assistant", "content": "\n".join(lines)})
        yield {"messages": chat}, len(ranked)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=ROOT / "data/sft/sft_rft")
    ap.add_argument("--output", type=Path, default=ROOT / "data/sft/sft_rft_list")
    ap.add_argument("--max-guesses", type=int, default=5)
    args = ap.parse_args()
    if args.max_guesses < 2:
        ap.error("max guesses must be at least two")
    if args.output.exists():
        ap.error("output directory already exists")

    sheets, splits = load_sheets(), load_splits()
    datasets = {}
    for split, filename in (("train", "train.jsonl"), ("val", "valid.jsonl")):
        with (args.source / filename).open() as source:
            examples = list(list_examples(source, [sheets[key] for key in splits[split]], args.max_guesses))
        if not examples:
            ap.error(f"no multi-answer examples for {split}")
        datasets[filename] = examples

    args.output.mkdir(parents=True)
    for filename, examples in datasets.items():
        with (args.output / filename).open("x") as target:
            for row, _ in examples:
                target.write(json.dumps(row) + "\n")
        print(f"{filename}: {len(examples)} lists, lengths {dict(sorted(Counter(n for _, n in examples).items()))}")


if __name__ == "__main__":
    main()
