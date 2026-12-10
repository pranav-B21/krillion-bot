"""Group-relative advantages for offline list-reward training."""

from collections import Counter

import numpy as np


def group_advantages(
    rewards,
    *,
    normalize_std: bool = True,
    signatures: list[str] | None = None,
    uniqueness_alpha: float = 0.0,
):
    rewards = np.asarray(rewards, dtype=np.float32)
    if rewards.min() == rewards.max():
        return np.zeros_like(rewards)
    centered = rewards - rewards.mean()
    adv = centered / (rewards.std() + 1e-4) if normalize_std else centered
    if signatures is not None and uniqueness_alpha > 0:
        counts = Counter(signatures)
        weights = np.array(
            [1.0 / (counts[sig] ** uniqueness_alpha) if a > 0 else 1.0 for sig, a in zip(signatures, adv)],
            dtype=np.float32,
        )
        adv = adv * weights
    return adv


def should_update_group(scores: list[dict], *, filter_outcome: bool = True) -> bool:
    """Outcome-based dynamic sampling filter (DAPO / phantom-advantage guard).

    Skips all-fail groups (where penalty-only variance would otherwise drive
    spurious length-reduction updates) and zero-contrast outcome groups.
    """
    if not scores:
        return False
    if not filter_outcome:
        rewards = [s["reward"] for s in scores]
        return min(rewards) != max(rewards)
    if max(s["n_valid_unique"] for s in scores) == 0:
        return False
    outcomes = {(s["n_valid_unique"], s["list_max"], s["list_sum"]) for s in scores}
    return len(outcomes) > 1
