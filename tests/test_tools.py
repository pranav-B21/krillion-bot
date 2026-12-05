"""Offline unit tests for Wikipedia toolbox and multi-turn KrillionToolEnv."""

import json
import urllib.parse

import pytest

from krillion.agent_env import KrillionToolEnv, parse_tool_calls
from krillion.data import Sheet
from krillion.tools import WikiToolBox, phrase_zipf


def _fake_fetcher(url: str) -> dict:
    params = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(url).query))
    if params.get("list") == "search":
        return {
            "query": {
                "search": [
                    {"title": "Night of the Radishes", "snippet": "Annual <span>Oaxaca</span> festival on Dec 23."},
                    {"title": "Christmas", "snippet": "Annual festival on Dec 25."},
                ]
            }
        }
    if params.get("prop") == "links":
        return {
            "query": {
                "pages": [{
                    "title": params["titles"],
                    "links": [
                        {"title": "Christmas"},
                        {"title": "Night of the Radishes"},
                        {"title": "List of winter festivals"},
                        {"title": "Wikipedia:Citation needed"},
                        {"title": "Tió de Nadal"},
                    ],
                }]
            }
        }
    if "extracts" in params.get("prop", ""):
        return {
            "query": {
                "pages": [{
                    "title": "Night of the Radishes",
                    "extract": "Night of the Radishes is an annual event on December 23 in Oaxaca, Mexico.",
                    "pageviews": {"20261101": 120, "20261102": 130},
                    "langlinks": [{"lang": "es"}, {"lang": "fr"}],
                    "categories": [{"title": "Category:December observances"}],
                }]
            }
        }
    # Metadata batch query
    pages = []
    for title in params.get("titles", "").split("|"):
        if title == "Night of the Radishes":
            pages.append({
                "title": "Night of the Radishes",
                "pageviews": {"20261101": 120, "20261102": 130},
                "langlinks": [{"lang": "es"}, {"lang": "fr"}],
                "categories": [{"title": "Category:December observances"}],
            })
        elif title == "Christmas":
            pages.append({
                "title": "Christmas",
                "pageviews": {"20261101": 500000},
                "langlinks": [{"lang": f"l{i}"} for i in range(150)],
                "categories": [{"title": "Category:Christian festivals"}],
            })
        elif title == "Tió de Nadal":
            pages.append({
                "title": "Tió de Nadal",
                "pageviews": {"20261101": 600},
                "langlinks": [{"lang": "ca"}],
                "categories": [{"title": "Category:Christmas traditions"}],
            })
        else:
            pages.append({"title": title, "missing": True})
    return {"query": {"pages": pages}}


def test_toolbox_search_list_read_familiarity_and_cache(tmp_path):
    calls = []

    def counting_fetcher(url):
        calls.append(url)
        return _fake_fetcher(url)

    tb = WikiToolBox(cache_path=tmp_path / "cache.sqlite", fetcher=counting_fetcher)
    try:
        res = tb.wiki_search("December holiday Oaxaca")
        assert len(res["results"]) == 2
        assert res["results"][0]["title"] == "Night of the Radishes"
        assert res["results"][0]["views_bucket"] == "very_low"
        assert res["results"][1]["views_bucket"] == "very_high"

        n_calls_after_first = len(calls)
        # Second identical search must hit SQLite cache with zero network fetches.
        res2 = tb.wiki_search("December holiday Oaxaca")
        assert res2 == res
        assert len(calls) == n_calls_after_first

        lst = tb.wiki_list("List of December holidays", sort_by="obscure")
        titles = [item["title"] for item in lst["items"]]
        assert "Wikipedia:Citation needed" not in titles
        assert "List of winter festivals" not in titles
        # Obscure sorting puts low-wordfreq items before "Christmas"
        assert titles[-1] == "Christmas"

        rd = tb.wiki_read("Night of the Radishes")
        assert rd["exists"] and "December 23" in rd["extract"]

        fam = tb.check_familiarity(["Christmas", "Night of the Radishes", "Madeupia"])
        by_name = {row["candidate"]: row for row in fam["candidates"]}
        assert "Plankton" in by_name["Christmas"]["hint"]
        assert "obscure" in by_name["Night of the Radishes"]["hint"]
        assert not by_name["Madeupia"]["exists_on_wiki"]
    finally:
        tb.close()


def test_phrase_zipf_orders_common_above_obscure():
    assert phrase_zipf("Christmas") > phrase_zipf("Olinguito")
    assert phrase_zipf("Blood") > phrase_zipf("Lubricin")


def test_parse_tool_calls():
    txt = '<think>search</think><tool_call>{"name": "wiki_search", "arguments": {"query": "radish"}}</tool_call>'
    assert parse_tool_calls(txt) == [("wiki_search", {"query": "radish"})]


def test_parse_tool_calls_without_closing_tag():
    """Qwen often stops before </tool_call> when max_tokens is tight."""
    from krillion.agent_env import has_submitted_answer, parse_tool_calls

    txt = (
        '<think>Put answers in <answer> tags eventually.</think>\n'
        '<tool_call>{"name": "wiki_list", "arguments": {"title": "List of toy brands"}}'
    )
    assert parse_tool_calls(txt) == [("wiki_list", {"title": "List of toy brands"})]
    assert not has_submitted_answer(txt)


def test_krillion_tool_env_episode_and_groundedness(tmp_path):
    tb = WikiToolBox(cache_path=tmp_path / "cache.sqlite", fetcher=_fake_fetcher)
    sheet = Sheet(
        key="2026-11-01#1",
        date="2026-11-01",
        round=1,
        prompt="Name a holiday celebrated in Oct, Nov or Dec",
        category="Work, Money & Society",
        answers={
            "Christmas": ("plankton", 10),
            "Night of the Radishes": ("krillion", 100),
        },
    )
    env = KrillionToolEnv(tb, max_turns=3, max_guesses=3)
    turns = iter([
        '<think>Look up holidays</think><tool_call>{"name": "wiki_list", "arguments": {"title": "List of December holidays"}}</tool_call>',
        '<think>Found Night of the Radishes and Tió de Nadal</think><answer>\n- Night of the Radishes\n- Tió de Nadal\n- Fake Holiday\n</answer>',
    ])
    try:
        ep = env.run_episode(sheet, lambda _msgs: next(turns))
        assert ep.tool_calls == 1
        assert ep.score["hit_krillion"]
        # Tió de Nadal was grounded in tool output (missing from sheet), Fake Holiday was not.
        assert ep.grounded_invalid == 1
        assert ep.ungrounded_invalid == 1
        assert ep.episode_reward > 1.0
    finally:
        tb.close()


def test_tool_budget_exhaustion_prompts_final_answer(tmp_path):
    tb = WikiToolBox(cache_path=tmp_path / "cache.sqlite", fetcher=_fake_fetcher)
    sheet = Sheet(
        key="2026-11-01#1",
        date="2026-11-01",
        round=1,
        prompt="Name a holiday celebrated in Oct, Nov or Dec",
        category="Work, Money & Society",
        answers={"Night of the Radishes": ("krillion", 100)},
    )
    env = KrillionToolEnv(tb, max_turns=1, max_guesses=3)
    turns = iter([
        '<tool_call>{"name": "wiki_search", "arguments": {"query": "radish"}}</tool_call>',
        '<tool_call>{"name": "wiki_read", "arguments": {"title": "Night of the Radishes"}}</tool_call>',
        '<answer>\n- Night of the Radishes\n</answer>',
    ])
    try:
        ep = env.run_episode(sheet, lambda _msgs: next(turns))
        assert ep.tool_calls == 1
        assert ep.score["hit_krillion"]
    finally:
        tb.close()
