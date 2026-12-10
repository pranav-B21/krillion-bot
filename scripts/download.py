"""Fetch the community Krillion answer dataset (github.com/Microhx/krillion-answers).

Rows come from Krillion's public reveal data. Read that repo's DATA-NOTICE.md
before redistributing anything derived from it.
"""

import hashlib
import json
import urllib.request

from krillion.data import RAW

BASE = "https://raw.githubusercontent.com/Microhx/krillion-answers/main/data/"


def main():
    RAW.parent.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(urllib.request.urlopen(BASE + "manifest.json").read())
    urllib.request.urlretrieve(BASE + "krillion-answers.jsonl.gz", RAW)
    digest = hashlib.sha256(RAW.read_bytes()).hexdigest()
    expected = manifest["files"]["jsonl_gz"]["sha256"]
    if digest != expected:
        raise SystemExit(f"sha256 mismatch: got {digest}, manifest says {expected}")
    (RAW.parent / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"saved {RAW} ({manifest['totals']['answers']:,} answers, generated {manifest['generated_at']})")


if __name__ == "__main__":
    main()
