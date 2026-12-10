"""Local, disk-cached Wikipedia + familiarity tools for Krillion retrieval agents."""

from __future__ import annotations

import json
import re
import sqlite3
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable

from wordfreq import zipf_frequency

from krillion.data import ROOT

DEFAULT_CACHE = ROOT / "data" / "cache" / "wiki_cache.sqlite"
WIKI_API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "KrillionBotResearch/0.1 (https://github.com/pranavbelligundu/krillion-bot; local-rl-research)"

_SKIP_PREFIXES = (
    "wikipedia:", "help:", "portal:", "template:", "template talk:", "talk:",
    "file:", "image:", "special:", "module:", "mediawiki:", "category:",
    "draft:", "book:", "user:", "timedtext:",
)
_SKIP_EXACT = {
    "isbn", "issn", "doi", "pmid", "pmc", "oclc", "s2cid", "bibcode",
    "wayback machine", "encyclopaedia britannica", "oxford english dictionary",
    "merriam-webster", "international standard book number",
}
_HTML_TAG = re.compile(r"<[^>]+>")


def _http_get_json(url: str, timeout: float = 15.0, max_retries: int = 4) -> dict:
    for attempt in range(max_retries):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 503) and attempt + 1 < max_retries:
                retry_after = exc.headers.get("Retry-After")
                delay = float(retry_after) if retry_after and retry_after.isdigit() else 1.5 * (2 ** attempt)
                time.sleep(min(delay, 12.0))
                continue
            raise


def phrase_zipf(text: str) -> float:
    """Wordfreq Zipf score (0..8) for a word or multi-word phrase."""
    clean = re.sub(r"[^a-zA-Z0-9\s'-]+", " ", text).strip().lower()
    if not clean:
        return 0.0
    full = zipf_frequency(clean, "en")
    if full > 0:
        return round(float(full), 2)
    tokens = [t for t in clean.split() if len(t) >= 2]
    if not tokens:
        return 0.0
    # For multi-word entities not in wordfreq's n-gram table, the rarest content token
    # is a reliable proxy for entity obscurity.
    scores = [zipf_frequency(t, "en") for t in tokens]
    return round(float(min(scores)), 2)


def views_bucket(views_30d: int | None) -> str:
    if views_30d is None:
        return "unknown"
    if views_30d >= 200_000:
        return "very_high"
    if views_30d >= 30_000:
        return "high"
    if views_30d >= 5_000:
        return "medium"
    if views_30d >= 500:
        return "low"
    return "very_low"


def familiarity_hint(zipf: float, views_30d: int | None, exists: bool) -> str:
    if not exists:
        return "unverified (no exact Wikipedia page; verify spelling/existence)"
    if (views_30d is not None and views_30d >= 60_000) or zipf >= 4.7:
        return "very_common (likely Plankton)"
    if (views_30d is not None and views_30d >= 15_000) or zipf >= 3.8:
        return "common (Schooler or Too Clever risk)"
    if views_30d is not None and views_30d < 300 and zipf == 0.0:
        return "ultra_obscure (may be technical/Latin or unlisted; prefer notable common name)"
    if (views_30d is not None and views_30d >= 4_000) or zipf >= 2.8:
        return "uncommon (Rare / Deep Cut zone)"
    return "obscure (Deep Cut / Krillion gem sweet spot)"


def _is_entity_link(title: str) -> bool:
    low = title.strip().lower()
    if not low or low in _SKIP_EXACT:
        return False
    if any(low.startswith(p) for p in _SKIP_PREFIXES):
        return False
    if low.startswith("list of ") or low.startswith("outline of ") or low.startswith("index of "):
        return False
    if "(identifier)" in low or "(disambiguation)" in low:
        return False
    return True


class WikiToolBox:
    """Disk-cached Wikipedia + wordfreq tool suite for Krillion retrieval agents."""

    def __init__(
        self,
        cache_path: Path | str = DEFAULT_CACHE,
        fetcher: Callable[[str], dict] | None = None,
        offline_only: bool = False,
        min_interval: float = 0.25,
    ):
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._fetcher = fetcher or _http_get_json
        self.offline_only = offline_only
        self._min_interval = min_interval if fetcher is None else 0.0
        self._last_net_call = 0.0
        self._conn = sqlite3.connect(str(self.cache_path))
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS api_cache (cache_key TEXT PRIMARY KEY, payload TEXT NOT NULL)"
        )
        self._conn.commit()

    def close(self):
        self._conn.close()

    def _api(self, params: dict) -> dict:
        full_params = {"format": "json", "formatversion": "2", **params}
        query = urllib.parse.urlencode(sorted(full_params.items()))
        row = self._conn.execute(
            "SELECT payload FROM api_cache WHERE cache_key = ?", (query,)
        ).fetchone()
        if row is not None:
            return json.loads(row[0])
        if self.offline_only:
            raise RuntimeError(f"Offline cache miss for query: {query[:120]}")
        if self._min_interval > 0:
            wait = self._min_interval - (time.monotonic() - self._last_net_call)
            if wait > 0:
                time.sleep(wait)
        data = self._fetcher(f"{WIKI_API}?{query}")
        self._last_net_call = time.monotonic()
        self._conn.execute(
            "INSERT OR REPLACE INTO api_cache (cache_key, payload) VALUES (?, ?)",
            (query, json.dumps(data)),
        )
        self._conn.commit()
        return data

    def _fetch_page_meta(self, titles: list[str]) -> dict[str, dict]:
        if not titles:
            return {}
        clean_titles = list(dict.fromkeys(t.strip() for t in titles if t.strip()))[:20]
        data = self._api({
            "action": "query",
            "titles": "|".join(clean_titles),
            "redirects": "1",
            "prop": "pageviews|langlinks|categories",
            "pvipdays": "30",
            "lllimit": "500",
            "cllimit": "10",
            "clshow": "!hidden",
        })
        redirects = {
            r["from"].lower(): r["to"]
            for r in data.get("query", {}).get("redirects", [])
        }
        normalized = {
            n["from"].lower(): n["to"]
            for n in data.get("query", {}).get("normalized", [])
        }
        pages_by_title = {}
        for page in data.get("query", {}).get("pages", []):
            if page.get("missing"):
                continue
            pv_map = page.get("pageviews") or {}
            views = [v for v in pv_map.values() if isinstance(v, int)]
            views_30d = sum(views) if views else None
            cats = [
                c["title"].removeprefix("Category:")
                for c in page.get("categories", [])
            ]
            pages_by_title[page["title"].lower()] = {
                "title": page["title"],
                "views_30d": views_30d,
                "views_bucket": views_bucket(views_30d),
                "sitelinks": len(page.get("langlinks", [])),
                "categories": cats[:6],
            }
        out = {}
        for raw in clean_titles:
            key = raw.lower()
            key = normalized.get(key, raw).lower()
            key = redirects.get(key, key).lower()
            if key in pages_by_title:
                out[raw] = pages_by_title[key]
        return out

    def wiki_search(self, query: str, limit: int = 8) -> dict:
        """Search Wikipedia articles and annotate each result with obscurity metadata."""
        limit = max(1, min(int(limit), 15))
        data = self._api({
            "action": "query",
            "list": "search",
            "srsearch": query.strip(),
            "srlimit": str(limit),
        })
        hits = data.get("query", {}).get("search", [])
        titles = [h["title"] for h in hits]
        meta = self._fetch_page_meta(titles)
        results = []
        for h in hits:
            title = h["title"]
            snippet = _HTML_TAG.sub("", h.get("snippet", "")).strip()
            info = meta.get(title, {})
            results.append({
                "title": title,
                "snippet": snippet,
                "views_30d": info.get("views_30d"),
                "views_bucket": info.get("views_bucket", "unknown"),
                "sitelinks": info.get("sitelinks"),
                "wordfreq_zipf": phrase_zipf(title),
            })
        return {"query": query, "results": results}

    def _fetch_list_items(self, title: str) -> list[str]:
        if title.lower().startswith("category:"):
            data = self._api({
                "action": "query",
                "list": "categorymembers",
                "cmtitle": title,
                "cmtype": "page",
                "cmlimit": "200",
            })
            return [
                m["title"]
                for m in data.get("query", {}).get("categorymembers", [])
                if _is_entity_link(m["title"])
            ]
        data = self._api({
            "action": "query",
            "titles": title,
            "redirects": "1",
            "prop": "links",
            "plnamespace": "0",
            "pllimit": "500",
        })
        for page in data.get("query", {}).get("pages", []):
            if page.get("missing"):
                continue
            return [
                lnk["title"]
                for lnk in page.get("links", [])
                if _is_entity_link(lnk["title"])
            ]
        return []

    def wiki_list(self, title: str, sort_by: str = "obscure", limit: int = 20, with_meta: bool = False) -> dict:
        """Extract candidate items from a Wikipedia 'List of ...' or 'Category:...' page.

        If the exact title is missing or has very few links, automatically resolves via
        Wikipedia search so slight title mismatches still return useful candidates.
        """
        limit = max(1, min(int(limit), 40))
        requested = title.strip()
        resolved = requested
        suggested: list[str] = []
        items = self._fetch_list_items(requested)

        if len(items) < 3:
            search_data = self._api({
                "action": "query",
                "list": "search",
                "srsearch": requested,
                "srlimit": "5",
            })
            hits = [h["title"] for h in search_data.get("query", {}).get("search", [])]
            suggested = hits
            # Prefer a "List of ..." hit when available, else the top search hit.
            ordered = sorted(hits, key=lambda t: (0 if t.lower().startswith("list of ") else 1))
            for cand_title in ordered:
                if cand_title.lower() == requested.lower():
                    continue
                cand_items = self._fetch_list_items(cand_title)
                if len(cand_items) > len(items):
                    resolved = cand_title
                    items = cand_items
                    if len(items) >= 5:
                        break

        deduped = list(dict.fromkeys(items))
        scored = [{"title": t, "wordfreq_zipf": phrase_zipf(t)} for t in deduped]
        if sort_by == "obscure":
            # Prefer genuinely obscure English-readable terms (0 < Zipf <= 3.5 first, then 0.0, then common).
            scored.sort(key=lambda x: (
                0 if 0.0 < x["wordfreq_zipf"] <= 3.5 else (1 if x["wordfreq_zipf"] == 0.0 else 2),
                x["wordfreq_zipf"],
                len(x["title"]),
            ))
        selected = scored[:limit]
        if with_meta:
            meta = self._fetch_page_meta([s["title"] for s in selected])
            for entry in selected:
                info = meta.get(entry["title"], {})
                entry["views_30d"] = info.get("views_30d")
                entry["views_bucket"] = info.get("views_bucket", "unknown")
        out = {
            "source": resolved,
            "total_candidates_found": len(deduped),
            "sort_by": sort_by,
            "items": selected,
        }
        if resolved != requested:
            out["resolved_from"] = requested
        if suggested and len(deduped) < 5:
            out["suggested_pages"] = suggested
        return out

    def wiki_read(self, title: str, max_chars: int = 1200) -> dict:
        """Read the lead summary, categories, and popularity of a Wikipedia page."""
        max_chars = max(200, min(int(max_chars), 3000))
        data = self._api({
            "action": "query",
            "titles": title.strip(),
            "redirects": "1",
            "prop": "extracts|pageviews|langlinks|categories",
            "exintro": "1",
            "explaintext": "1",
            "pvipdays": "30",
            "lllimit": "500",
            "cllimit": "10",
            "clshow": "!hidden",
        })
        pages = data.get("query", {}).get("pages", [])
        if not pages or pages[0].get("missing"):
            return {"title": title, "exists": False, "extract": ""}
        page = pages[0]
        pv_map = page.get("pageviews") or {}
        views = [v for v in pv_map.values() if isinstance(v, int)]
        views_30d = sum(views) if views else None
        extract = (page.get("extract") or "").strip()[:max_chars]
        cats = [c["title"].removeprefix("Category:") for c in page.get("categories", [])]
        return {
            "title": page["title"],
            "exists": True,
            "views_30d": views_30d,
            "views_bucket": views_bucket(views_30d),
            "sitelinks": len(page.get("langlinks", [])),
            "wordfreq_zipf": phrase_zipf(page["title"]),
            "categories": cats[:8],
            "extract": extract,
        }

    def check_familiarity(self, candidates: list[str]) -> dict:
        """Estimate realness and obscurity for a list of candidate answers."""
        cleaned = [str(c).strip() for c in candidates if str(c).strip()][:15]
        meta = self._fetch_page_meta(cleaned)
        rows = []
        for cand in cleaned:
            info = meta.get(cand)
            exists = info is not None
            zipf = phrase_zipf(cand)
            views_30d = info.get("views_30d") if info else None
            rows.append({
                "candidate": cand,
                "wiki_title": info["title"] if info else None,
                "exists_on_wiki": exists,
                "wordfreq_zipf": zipf,
                "views_30d": views_30d,
                "views_bucket": views_bucket(views_30d),
                "sitelinks": info.get("sitelinks") if info else None,
                "hint": familiarity_hint(zipf, views_30d, exists),
            })
        return {"candidates": rows}

    def call(self, name: str, arguments: dict) -> dict:
        if name == "wiki_search":
            return self.wiki_search(**arguments)
        if name == "wiki_list":
            return self.wiki_list(**arguments)
        if name == "wiki_read":
            return self.wiki_read(**arguments)
        if name == "check_familiarity":
            return self.check_familiarity(**arguments)
        raise ValueError(f"Unknown tool: {name}")


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "wiki_search",
            "description": "Search Wikipedia articles and get obscurity metadata (pageviews bucket, sitelinks, wordfreq Zipf).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query (e.g. 'List of South American mammals' or topic keywords)."},
                    "limit": {"type": "integer", "default": 8},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "wiki_list",
            "description": "Extract entity links from a Wikipedia 'List of ...' or 'Category:...' page, optionally sorted toward obscure items.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Exact Wikipedia list or category page title."},
                    "sort_by": {"type": "string", "enum": ["obscure", "default"], "default": "obscure"},
                    "limit": {"type": "integer", "default": 20},
                },
                "required": ["title"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "wiki_read",
            "description": "Read the lead summary, categories, and popularity of a Wikipedia page to verify exact prompt constraints.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Wikipedia article title."},
                    "max_chars": {"type": "integer", "default": 1200},
                },
                "required": ["title"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_familiarity",
            "description": "Check whether candidate answers exist on Wikipedia and estimate how common or obscure they are (to avoid Plankton and Too Clever traps).",
            "parameters": {
                "type": "object",
                "properties": {
                    "candidates": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Up to 15 candidate answer names.",
                    }
                },
                "required": ["candidates"],
            },
        },
    },
]
