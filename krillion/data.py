import gzip
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from krillion.match import normalize

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "krillion-answers.jsonl.gz"
SPLITS = ROOT / "data" / "splits.json"

TIERS = ["plankton", "tooclever", "schooler", "rare", "deepcut", "krillion"]
HIGH_TIERS = {"deepcut", "krillion"}


@dataclass
class Sheet:
    key: str
    date: str
    round: int
    prompt: str
    category: str | None
    answers: dict[str, tuple[str, int]] = field(default_factory=dict)


def load_sheets(path: Path = RAW) -> dict[str, Sheet]:
    sheets: dict[str, Sheet] = {}
    with gzip.open(path, "rt") as f:
        for line in f:
            r = json.loads(line)
            if r["mode"] != "daily":
                continue
            key = f"{r['game_id']}#{r['round']}"
            s = sheets.get(key)
            if s is None:
                s = sheets[key] = Sheet(key, r["game_id"], r["round"], r["prompt"], r["category"])
            s.answers[r["answer"]] = (r["tier"], r["score"])
    return sheets


def make_splits(
    sheets: dict[str, Sheet], n_test_days: int = 20, n_val_days: int = 10, max_overlap: float = 0.5
) -> dict:
    """Split by date so evaluation prompts are newer than every training prompt.

    A held-out prompt is dropped when most of its answer sheet already appears
    under a single training prompt (a repeated or near-identical question), since
    the model could then just recall that sheet. Prompt wording alone is a poor
    signal: "toy brand" vs "boy band" read alike and share nothing.
    """
    dates = sorted({s.date for s in sheets.values()})
    test_days = set(dates[-n_test_days:])
    val_days = set(dates[-(n_test_days + n_val_days):-n_test_days])
    split = defaultdict(list)
    for s in sheets.values():
        name = "test" if s.date in test_days else "val" if s.date in val_days else "train"
        split[name].append(s.key)

    train_sets = [{normalize(a) for a in sheets[k].answers} for k in split["train"]]
    dropped = []
    for name in ("val", "test"):
        kept = []
        for k in split[name]:
            held = {normalize(a) for a in sheets[k].answers}
            if any(len(held & t) / len(held) >= max_overlap for t in train_sets):
                dropped.append(k)
            else:
                kept.append(k)
        split[name] = kept
    out = {name: sorted(keys) for name, keys in split.items()}
    out["dropped_near_duplicates"] = sorted(dropped)
    return out


def load_splits() -> dict:
    return json.loads(SPLITS.read_text())
