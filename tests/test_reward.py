import numpy as np
import pytest

from krillion.match import SheetMatcher
from krillion.prompts import parse_final_list
from krillion.reward import (
    RewardConfig, pairwise_correct_mode_diversity, score_list, score_list_prompt,
)
from krillion.rl import group_advantages, should_update_group


@pytest.fixture
def matcher():
    return SheetMatcher({
        "Sea Monkey": ("krillion", 100),
        "Sea cucumber": ("deepcut", 85),
        "Tuna": ("plankton", 10),
    })


@pytest.mark.parametrize(("text", "expected"), [
    ("Sea monkey\nSea cucumber", ["Sea monkey", "Sea cucumber"]),
    ("```text\n1. Tuna\n2) Sea cucumber\n```", ["Tuna", "Sea cucumber"]),
    ("<think>- tuna</think><answer>\n- Sea monkey\n* Sea cucumber\n</answer>ignore",
     ["Sea monkey", "Sea cucumber"]),
    ("<answer>Tuna</answer><answer>Sea monkey", ["Tuna", "Sea monkey"]),
    ("<answer>Tuna</answer>\n<answer>Sea monkey</answer>\n<answer>Sea cucumber</answer>",
     ["Tuna", "Sea monkey", "Sea cucumber"]),
    ("<think>Unfinished reasoning", []),
])
def test_parse_final_list(text, expected):
    assert parse_final_list(text) == expected


def test_strict_reward_rejects_fuzzy_matches_and_empty_lists(matcher):
    assert matcher.lookup("sea monke")
    result = score_list(matcher, ["sea monke", "imaginary fish"])
    assert result["reward"] == pytest.approx(-0.4)
    assert result["n_invalid"] == 2
    assert result["list_max"] == result["n_valid_unique"] == 0
    assert score_list(matcher, [])["reward"] == pytest.approx(-0.2)


def test_mixed_list_counts_duplicates_and_applies_bonus(matcher):
    result = score_list(
        matcher, ["Sea Monkey", "SEA MONKEY!", "fake fish", "sea cucumber", "tuna"],
        RewardConfig(max_guesses=3, krillion_bonus=0.3),
    )
    assert result["reward"] == pytest.approx(1.85 - 0.2 - 0.1 + 0.3)
    assert result["tiers"] == ["krillion", None, "deepcut"]
    assert result["n_duplicates"] == result["n_invalid"] == 1
    assert result["n_valid_unique"] == 2
    assert result["hit_krillion"]
    assert (result["list_max"], result["list_sum"]) == (100, 185)


def test_logp_ranking_keeps_misses_and_oracle_filters_them(matcher):
    samples = [("Tuna", -1), ("invented", -5), ("Sea cucumber", -3)]
    config = RewardConfig(max_guesses=2)
    ranked, _ = score_list_prompt(matcher, "Tuna", samples, config, "logp")
    oracle, _ = score_list_prompt(matcher, "Tuna", samples, config, "sheet-oracle")
    assert ranked[0]["guesses"] == ["invented", "Sea cucumber"]
    assert oracle[0]["guesses"] == ["Sea cucumber", "Tuna"]


def test_group_advantages():
    np.testing.assert_array_equal(group_advantages([-0.2] * 7), 0)
    values = group_advantages([0.2, 0.4, 0.6])
    assert values.mean() == pytest.approx(0.0, abs=1e-6)
    assert values[0] < values[1] < values[2]


def test_dr_grpo_and_uniqueness_advantages():
    # Dr. GRPO preserves natural reward scale without dividing by std.
    adv = group_advantages([-0.2, -0.1, 0.0], normalize_std=False)
    np.testing.assert_allclose(adv, [-0.1, 0.0, 0.1], atol=1e-6)

    # Uniqueness weighting downweights repeated positive modes but not negative rollouts.
    adv_u = group_advantages(
        [0.0, 0.0, 1.0, 1.0, 1.0],
        normalize_std=False,
        signatures=["__none__", "__none__", "common", "common", "unique"],
        uniqueness_alpha=0.5,
    )
    assert adv_u[4] > adv_u[2]
    assert adv_u[2] == pytest.approx(adv_u[3])
    assert adv_u[0] == pytest.approx(adv_u[1])
    assert adv_u[0] < 0


def test_convex_reward_prevents_single_plankton_collapse(matcher):
    cfg = RewardConfig(max_guesses=5, invalid_penalty=0.2, duplicate_penalty=0.15,
                       match_mode="semi_strict", reward_mode="convex")
    empty = score_list(matcher, [], cfg)
    five_bad = score_list(matcher, ["a", "b", "c", "d", "e"], cfg)
    one_plankton = score_list(matcher, ["Tuna"], cfg)
    one_deepcut_four_bad = score_list(matcher, ["Sea cucumbers", "a", "b", "c", "d"], cfg)
    assert empty["reward"] == pytest.approx(five_bad["reward"]) == pytest.approx(-0.2)
    assert one_deepcut_four_bad["reward"] > one_plankton["reward"] + 0.5
    assert one_deepcut_four_bad["n_valid_unique"] == 1  # plural matched in semi_strict


def test_outcome_filter_skips_all_fail_penalty_groups(matcher):
    cfg = RewardConfig(reward_mode="linear")
    all_fail = [score_list(matcher, ["x"], cfg), score_list(matcher, ["x", "y"], cfg)]
    assert not should_update_group(all_fail, filter_outcome=True)
    assert should_update_group(all_fail, filter_outcome=False)

    mixed = [score_list(matcher, ["Tuna"], cfg), score_list(matcher, ["x"], cfg)]
    assert should_update_group(mixed, filter_outcome=True)


def test_pcmd():
    assert pairwise_correct_mode_diversity(["tuna"]) is None
    assert pairwise_correct_mode_diversity(["tuna", "tuna"]) == pytest.approx(0.0)
    assert pairwise_correct_mode_diversity(["tuna", "cod"]) == pytest.approx(0.5)
