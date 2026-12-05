"""Multi-turn retrieval & reasoning agent environment for Krillion (trainer-agnostic)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from krillion.data import Sheet
from krillion.match import SheetMatcher, normalize
from krillion.prompts import parse_final_list
from krillion.reward import CONVEX_TIER_REWARDS, RewardConfig, score_list
from krillion.tools import TOOL_SCHEMAS, WikiToolBox

# Models often omit </tool_call> when generation hits max_tokens; allow end-of-string.
TOOL_CALL_RE = re.compile(
    r"<tool_call\s*>(.*?)(?:</tool_call\s*>|\Z)",
    flags=re.I | re.S,
)
_THINKING_RE = re.compile(r"<think\b[^>]*>.*?(?:</think\s*>|\Z)", flags=re.I | re.S)
_REDACTED_THINKING_RE = re.compile(
    r"<redacted_thinking\b[^>]*>.*?(?:</redacted_thinking\s*>|\Z)",
    flags=re.I | re.S,
)

AGENT_SYSTEM_PROMPT = """You are playing Krillion, where rarer valid answers score much higher:
Plankton (10) < Too Clever (15) < Schooler (30) < Rare (60) < Deep Cut (85) < One in a Krillion (100).
- Plankton = the obvious answer everyone says.
- Too Clever = the famous cliché people reach for when trying to be clever.
- Deep Cut = genuinely obscure, specific, real, and strictly fits the prompt.
- One in a Krillion = a standout, quirky, memorable obscure gem.

You have access to Wikipedia search, list/category browsing, article reading, and familiarity checking tools:
- wiki_search(query, limit=8)
- wiki_list(title, sort_by="obscure", limit=20)
- wiki_read(title, max_chars=1200)
- check_familiarity(candidates)

To call a tool, emit:
<tool_call>{{"name": "tool_name", "arguments": {{...}}}}</tool_call>

Strategy:
1. Think briefly inside <think>...</think> about obvious Plankton & Too Clever answers to avoid.
2. Search for a relevant Wikipedia "List of ..." or Category page, inspect obscure candidates, and verify exact prompt constraints with wiki_read or check_familiarity.
3. Never invent fake entities. Prefer real, specific, memorable obscure answers grounded in tool results.
4. When ready (at most 5 tool calls), output your final list of up to {max_guesses} distinct answers inside <answer>...</answer>, one per line, best gem first."""


def agent_messages(prompt: str, max_guesses: int = 5) -> list[dict]:
    return [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT.format(max_guesses=max_guesses)},
        {"role": "user", "content": prompt},
    ]


def _strip_thinking_blocks(text: str) -> str:
    text = _REDACTED_THINKING_RE.sub("", text)
    return _THINKING_RE.sub("", text)


def _parse_tool_call_payload(raw: str) -> tuple[str, dict] | None:
    payload = raw.strip()
    if not payload:
        return None
    try:
        obj = json.loads(payload)
    except json.JSONDecodeError:
        # Truncated JSON: close dangling braces/brackets once.
        repaired = payload
        for ch, close in (("{", "}"), ("[", "]")):
            missing = repaired.count(ch) - repaired.count(close)
            if missing > 0:
                repaired += close * missing
        try:
            obj = json.loads(repaired)
        except json.JSONDecodeError:
            return None
    name = obj.get("name")
    args = obj.get("arguments", {})
    if isinstance(name, str) and isinstance(args, dict):
        return name, args
    return None


def parse_tool_calls(text: str) -> list[tuple[str, dict]]:
    """Parse <tool_call>{...}</tool_call> blocks from an assistant message."""
    calls = []
    for raw in TOOL_CALL_RE.findall(text):
        if parsed := _parse_tool_call_payload(raw):
            calls.append(parsed)
    return calls


def has_submitted_answer(text: str) -> bool:
    """True when the model emitted a scorable <answer> list (ignore tool-only turns)."""
    body = TOOL_CALL_RE.sub("", _strip_thinking_blocks(text))
    if not re.search(r"<answer\s*>", body, flags=re.I):
        return False
    guesses = parse_final_list(body)
    return bool(guesses)


def extract_grounded_titles(tool_result: dict) -> set[str]:
    """Collect normalized entity strings returned by tools to distinguish grounded vs hallucinated misses."""
    found = set()
    for key in ("title", "wiki_title", "source"):
        val = tool_result.get(key)
        if isinstance(val, str) and (n := normalize(val)):
            found.add(n)
    for list_key in ("results", "items", "candidates"):
        for row in tool_result.get(list_key, []):
            if not isinstance(row, dict):
                continue
            for field_name in ("title", "wiki_title"):
                val = row.get(field_name)
                if isinstance(val, str) and (n := normalize(val)):
                    found.add(n)
    return found


@dataclass
class EpisodeResult:
    key: str
    prompt: str
    messages: list[dict]
    tool_calls: int
    grounded_titles: set[str] = field(default_factory=set)
    score: dict = field(default_factory=dict)
    grounded_invalid: int = 0
    ungrounded_invalid: int = 0
    episode_reward: float = 0.0


class KrillionToolEnv:
    """Multi-turn Krillion environment with local Wikipedia retrieval + groundedness-aware reward."""

    def __init__(
        self,
        toolbox: WikiToolBox,
        *,
        max_turns: int = 5,
        max_guesses: int = 5,
        step_penalty: float = 0.03,
        free_turns: int = 2,
        grounded_invalid_penalty: float = 0.10,
        ungrounded_invalid_penalty: float = 0.30,
        duplicate_penalty: float = 0.15,
        krillion_bonus: float = 0.0,
        match_mode: str = "semi_strict",
    ):
        self.toolbox = toolbox
        self.max_turns = max_turns
        self.max_guesses = max_guesses
        self.step_penalty = step_penalty
        self.free_turns = free_turns
        self.grounded_invalid_penalty = grounded_invalid_penalty
        self.ungrounded_invalid_penalty = ungrounded_invalid_penalty
        self.duplicate_penalty = duplicate_penalty
        self.krillion_bonus = krillion_bonus
        self.match_mode = match_mode
        self.tool_schemas = TOOL_SCHEMAS

    def run_episode(self, sheet: Sheet, generate_fn) -> EpisodeResult:
        """Run one multi-turn episode.

        generate_fn(messages: list[dict]) -> str returns the assistant's next text turn.
        """
        msgs = agent_messages(sheet.prompt, max_guesses=self.max_guesses)
        grounded: set[str] = set()
        tool_calls_used = 0
        final_text = ""

        for turn in range(self.max_turns + 1):
            reply = generate_fn(msgs)
            msgs.append({"role": "assistant", "content": reply})
            if has_submitted_answer(reply):
                final_text = reply
                break

            calls = parse_tool_calls(reply)
            if not calls:
                final_text = reply
                break

            if turn == self.max_turns:
                # Tool budget exhausted — prompt once for a final <answer> list.
                msgs.append({
                    "role": "user",
                    "content": (
                        "Tool limit reached. Do not call any more tools. "
                        f"Output your final list of up to {self.max_guesses} distinct answers "
                        "inside <answer> and </answer> tags now, one per line."
                    ),
                })
                final_text = generate_fn(msgs)
                msgs.append({"role": "assistant", "content": final_text})
                break

            responses = []
            for name, args in calls[:3]:
                tool_calls_used += 1
                try:
                    res = self.toolbox.call(name, args)
                    grounded.update(extract_grounded_titles(res))
                except Exception as exc:
                    res = {"error": str(exc)}
                responses.append({"tool": name, "result": res})

            obs = "\n".join(
                f"<tool_response>\n{json.dumps(r, ensure_ascii=False)}\n</tool_response>"
                for r in responses
            )
            msgs.append({"role": "user", "content": obs})

        return self.score_episode(sheet, msgs, final_text, tool_calls_used, grounded)

    def score_episode(
        self,
        sheet: Sheet,
        messages: list[dict],
        final_text: str,
        tool_calls_used: int,
        grounded: set[str],
    ) -> EpisodeResult:
        matcher = SheetMatcher(sheet.answers)
        cfg = RewardConfig(
            max_guesses=self.max_guesses,
            invalid_penalty=self.ungrounded_invalid_penalty,
            duplicate_penalty=self.duplicate_penalty,
            krillion_bonus=self.krillion_bonus,
            match_mode=self.match_mode,
            reward_mode="convex",
        )
        cleaned_final = TOOL_CALL_RE.sub("", _strip_thinking_blocks(final_text))
        guesses = parse_final_list(cleaned_final)
        base_score = score_list(matcher, guesses, cfg)

        # Distinguish grounded misses (likely missing sheet alias) from hallucinated misses.
        slot_vals = []
        grounded_invalid = 0
        ungrounded_invalid = 0
        for g, t in zip(base_score["guesses"], base_score["tiers"]):
            if t is not None:
                val = CONVEX_TIER_REWARDS[t] + (self.krillion_bonus if t == "krillion" else 0.0)
                slot_vals.append(val)
            else:
                if normalize(g) in grounded:
                    grounded_invalid += 1
                    slot_vals.append(-self.grounded_invalid_penalty)
                else:
                    ungrounded_invalid += 1
                    slot_vals.append(-self.ungrounded_invalid_penalty)
        # Missing slots pay the ungrounded penalty so shrinking to 1 guess never wins.
        slot_vals.extend([-self.ungrounded_invalid_penalty] * (self.max_guesses - len(slot_vals)))

        valid_vals = [
            CONVEX_TIER_REWARDS[t] + (self.krillion_bonus if t == "krillion" else 0.0)
            for t in base_score["tiers"] if t is not None
        ]
        best = max(valid_vals, default=-self.ungrounded_invalid_penalty)
        mean_slot = sum(slot_vals) / self.max_guesses
        extra_turns = max(0, tool_calls_used - self.free_turns)
        episode_reward = (
            0.7 * best
            + 0.3 * mean_slot
            - self.duplicate_penalty * base_score["n_duplicates"]
            - self.step_penalty * extra_turns
        )
        return EpisodeResult(
            key=sheet.key,
            prompt=sheet.prompt,
            messages=messages,
            tool_calls=tool_calls_used,
            grounded_titles=grounded,
            score=base_score,
            grounded_invalid=grounded_invalid,
            ungrounded_invalid=ungrounded_invalid,
            episode_reward=round(float(episode_reward), 4),
        )
