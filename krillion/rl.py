"""Group-relative advantages for offline list-reward training."""

import numpy as np


def group_advantages(rewards):
    rewards = np.asarray(rewards, dtype=np.float32)
    if rewards.min() == rewards.max():
        return np.zeros_like(rewards)
    centered = rewards - rewards.mean()
    return centered / (rewards.std() + 1e-4)
