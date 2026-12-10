"""Print a side-by-side table of every results/*.summary.json."""

import json
import sys

from krillion.data import ROOT


def fmt(v):
    if isinstance(v, list):
        return f"{v[0]:.3g} [{v[1]:.3g}, {v[2]:.3g}]"
    return f"{v:.3g}" if isinstance(v, float) else str(v)


def main():
    names = sys.argv[1:]
    files = sorted((ROOT / "results").glob("*.summary.json"))
    runs = [json.loads(f.read_text()) for f in files]
    if names:
        runs = [r for n in names for r in runs if r["name"] == n]
    metrics = ["valid_rate", "points_per_guess", "points_per_valid_guess", "high_tier_share_of_valid",
               "unique_rate", "game_points_5_guesses", "greedy_valid_rate", "greedy_points"]
    if any("list_max" in r for r in runs):
        metrics += ["list_max", "list_sum", "hit_deepcut_or_better", "hit_krillion",
                    "n_valid_unique", "list_valid_rate", "list_slot_valid_rate",
                    "multi_answer_rate", "list_pcmd", "list_answer_diversity"]
    width = max(len(m) for m in metrics) + 2
    print("".ljust(width) + "".join(r["name"].ljust(26) for r in runs))
    for m in metrics:
        print(m.ljust(width) + "".join(fmt(r.get(m, "-")).ljust(26) for r in runs))


if __name__ == "__main__":
    main()
