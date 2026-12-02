"""Strict offline reward shared by list evaluation and GRPO."""

import math
from dataclasses import dataclass

from krillion.match import SheetMatcher, normalize
from krillion.prompts import clean_output, parse_final_list


@dataclass(frozen=True)
class RewardConfig:
    max_guesses: int = 5
    invalid_penalty: float = 0.2
    duplicate_penalty: float = 0.1
    krillion_bonus: float = 0.0
    scale_by_sheet_size: bool = False

    def __post_init__(self):
        if self.max_guesses < 1:
            raise ValueError("max_guesses must be positive")
        for value in (self.invalid_penalty, self.duplicate_penalty, self.krillion_bonus):
            if not math.isfinite(value) or value < 0:
                raise ValueError("Reward penalties and bonus must be finite and nonnegative")


def score_list(matcher: SheetMatcher, guesses: list[str], config: RewardConfig = RewardConfig()) -> dict:
    seen = set()
    entries = []
    duplicates = 0
    for guess in guesses:
        key = normalize(guess) or guess.strip()
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        if len(entries) < config.max_guesses:
            entries.append((guess, matcher.lookup(guess, strict=True)))

    points = [hit[2] if hit else 0 for _, hit in entries]
    tiers = [hit[1] if hit else None for _, hit in entries]
    invalid = tiers.count(None)
    krillion = "krillion" in tiers
    total = sum(points) / 100
    if config.scale_by_sheet_size:
        total /= max(1.0, math.log1p(matcher.sheet_size))
    # Empty output earns no credit and pays the cost of one failed guess.
    reward = (total - config.invalid_penalty * (invalid if entries else 1)
              - config.duplicate_penalty * duplicates + config.krillion_bonus * krillion)
    return {
        "guesses": [guess for guess, _ in entries],
        "points": points,
        "tiers": tiers,
        "matched": [hit[0] if hit else None for _, hit in entries],
        "n_invalid": invalid,
        "n_duplicates": duplicates,
        "n_valid_unique": len(entries) - invalid,
        "hit_krillion": krillion,
        "hit_deepcut_or_better": krillion or "deepcut" in tiers,
        "list_max": max(points, default=0),
        "list_sum": sum(points),
        "reward": reward,
    }


def score_list_prompt(matcher, greedy, samples, config, ranking):
    if ranking == "native":
        results = [score_list(matcher, parse_final_list(text), config) for text, _ in samples]
        return results, score_list(matcher, parse_final_list(greedy), config)

    if ranking in ("logp", "sheet-oracle"):
        samples = sorted(
            (item for item in samples if item[1] is not None), key=lambda item: item[1]
        )
    guesses = [guess for text, _ in samples if (guess := clean_output(text))]
    if ranking == "sheet-oracle":
        guesses = [guess for guess in guesses if matcher.lookup(guess, strict=True)]
    return [score_list(matcher, guesses, config)], score_list(matcher, [clean_output(greedy)], config)
