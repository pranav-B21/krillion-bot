import re
import unicodedata

from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

_ARTICLE = re.compile(r"^(the|a|an) ")
_NON_ALNUM = re.compile(r"[^a-z0-9 ]+")
_PAREN = re.compile(r"\(([^)]*)\)")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = text.replace("&", " and ")
    text = _NON_ALNUM.sub(" ", text)
    text = " ".join(text.split())
    return _ARTICLE.sub("", text)


def _short_forms(text: str, inner: bool) -> list[str]:
    """Shorter names an answer is likely known by: "PUBG: Battlegrounds" -> "PUBG", "X (Y)" -> "X" (and "Y" if inner)."""
    out = []
    if ":" in text:
        out.append(text.split(":", 1)[0])
    if "(" in text:
        out.append(_PAREN.sub("", text))
        if inner:
            out.extend(_PAREN.findall(text))
    return [n for n in map(normalize, out) if len(n) >= 3]


def _variants(norm: str) -> list[str]:
    out = [norm]
    if norm.endswith("es") and len(norm) > 4:
        out.append(norm[:-2])
    if norm.endswith("s") and len(norm) > 3:
        out.append(norm[:-1])
    else:
        out.append(norm + "s")
    return out


class SheetMatcher:
    """Looks up a guess in one prompt's answer sheet the way the game's autocorrect roughly does.

    Exact match after normalization first, then singular/plural variants, then a
    small edit-distance allowance (1 edit from 5 chars, 2 from 12). Short forms
    (before a colon, without a parenthetical) stand in for some aliases. The real
    game matches hidden aliases the public data doesn't include, so this still
    undercounts valid answers somewhat.
    """

    def __init__(self, answers: dict[str, tuple[str, int]]):
        self.sheet_size = len(answers)
        self.exact: dict[str, tuple[str, str, int]] = {}
        for ans, (tier, score) in answers.items():
            n = normalize(ans)
            prev = self.exact.get(n)
            if prev is None or score > prev[2]:
                self.exact[n] = (ans, tier, score)
        self.short: dict[str, tuple[str, str, int]] = {}
        for ans, (tier, score) in answers.items():
            for s in _short_forms(ans, inner=False):
                if s not in self.exact and s not in self.short:
                    self.short[s] = (ans, tier, score)
        self.keys = list(self.exact)

    def lookup(self, guess: str, *, strict: bool = False) -> tuple[str, str, int] | None:
        n = normalize(guess)
        if not n:
            return None
        if strict:
            return self.exact.get(n)
        for v in _variants(n):
            if v in self.exact:
                return self.exact[v]
        for v in _short_forms(guess, inner=True) + [n]:
            if v in self.exact:
                return self.exact[v]
            if v in self.short:
                return self.short[v]
        if len(n) < 5:
            return None
        max_edits = 1 if len(n) < 12 else 2
        hit = process.extractOne(n, self.keys, scorer=Levenshtein.distance, score_cutoff=max_edits)
        return self.exact[hit[0]] if hit else None
