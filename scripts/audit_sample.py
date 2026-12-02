"""Dump a random sample of guesses that missed the answer sheet, for hand-labeling.

Each line shows the prompt, the guess, and the closest sheet entries, so a
reviewer can tell an alias the public data lacks from an invented answer.
"""

import argparse
import json
import random

from rapidfuzz import fuzz, process

from krillion.data import ROOT, load_sheets
from krillion.match import normalize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("-n", type=int, default=30)
    ap.add_argument("--list", action="store_true", help="Audit strict misses in scored lists")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    sheets = load_sheets()
    for run in args.runs:
        misses = []
        for line in (ROOT / "results" / f"{run}.jsonl").open():
            r = json.loads(line)
            if args.list:
                guesses = ((guess, tier is not None) for row in r["lists"]
                           for guess, tier in zip(row["guesses"], row["tiers"]))
            else:
                guesses = zip(r["samples"], r["valid"])
            for g, ok in guesses:
                if not ok and normalize(g):
                    misses.append((r["key"], r["prompt"], g))
        rng = random.Random(args.seed)
        sample = rng.sample(misses, min(args.n, len(misses)))
        out = ROOT / "results" / f"{run}{'.list' if args.list else ''}.audit.jsonl"
        with out.open("w") as f:
            for key, prompt, guess in sample:
                near = process.extract(guess, list(sheets[key].answers), scorer=fuzz.WRatio, limit=3)
                f.write(json.dumps({"key": key, "prompt": prompt, "guess": guess,
                                    "nearest": [n[0] for n in near], "label": None}) + "\n")
                print(f"[{run}] {prompt[:60]!r} | {guess!r} | nearest: {[n[0] for n in near]}")
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
