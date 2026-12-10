"""Strict offline reward shared by list evaluation and GRPO."""

import math
from collections import Counter
from dataclasses import dataclass

from krillion.match import SheetMatcher, normalize
from krillion.prompts import clean_output, parse_final_list


def pairwise_correct_mode_diversity(valid_items: list[str]) -> float | None:
    """PCMD = 1 - sum(q_c^2) over verified answers (arXiv:2610.11064)."""
    if len(valid_items) < 2:
        return None
    counts = Counter(valid_items)
    n = len(valid_items)
    return 1.0 - sum((c / n) ** 2 for c in counts.values())


CONVEX_TIER_REWARDS = {
    "plankton": 0.10,
    "tooclever": 0.10,
    "schooler": 0.30,
    "rare": 0.65,
    "deepcut": 1.00,
    "krillion": 1.60,
}


@dataclass(frozen=True)
class RewardConfig:
    max_guesses: int = 5
    invalid_penalty: float = 0.2
    duplicate_penalty: float = 0.1
    krillion_bonus: float = 0.0
    scale_by_sheet_size: bool = False
    match_mode: str = "strict"
    reward_mode: str = "linear"

    def __post_init__(self):
        if self.max_guesses < 1:
            raise ValueError("max_guesses must be positive")
        for value in (self.invalid_penalty, self.duplicate_penalty, self.krillion_bonus):
            if not math.isfinite(value) or value < 0:
                raise ValueError("Reward penalties and bonus must be finite and nonnegative")
        if self.match_mode not in ("strict", "semi_strict", "fuzzy"):
            raise ValueError(f"Unknown match_mode: {self.match_mode}")
        if self.reward_mode not in ("linear", "convex"):
            raise ValueError(f"Unknown reward_mode: {self.reward_mode}")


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
            entries.append((guess, matcher.lookup(guess, mode=config.match_mode)))

    points = [hit[2] if hit else 0 for _, hit in entries]
    tiers = [hit[1] if hit else None for _, hit in entries]
    invalid = tiers.count(None)
    krillion = "krillion" in tiers
    if config.reward_mode == "convex":
        # Score all K slots (missing slots pay invalid_penalty so shrinking to 1 guess never wins).
        slot_vals = [
            (CONVEX_TIER_REWARDS[t] + (config.krillion_bonus if t == "krillion" else 0.0))
            if t is not None
            else -config.invalid_penalty
            for t in tiers
        ]
        slot_vals.extend([-config.invalid_penalty] * (config.max_guesses - len(slot_vals)))
        valid_vals = [
            (CONVEX_TIER_REWARDS[t] + (config.krillion_bonus if t == "krillion" else 0.0))
            for t in tiers
            if t is not None
        ]
        best = max(valid_vals, default=-config.invalid_penalty)
        mean_slot = sum(slot_vals) / config.max_guesses
        base = 0.7 * best + 0.3 * mean_slot
        if config.scale_by_sheet_size and base > 0:
            base /= max(1.0, math.log1p(matcher.sheet_size))
        reward = base - config.duplicate_penalty * duplicates
    else:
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
        guesses = [guess for guess in guesses if matcher.lookup(guess, mode=config.match_mode)]
    return [score_list(matcher, guesses, config)], score_list(matcher, [clean_output(greedy)], config)
