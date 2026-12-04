import numpy as np
import pytest

from krillion.match import SheetMatcher
from krillion.prompts import parse_final_list
from krillion.reward import RewardConfig, score_list, score_list_prompt
from krillion.rl import group_advantages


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
