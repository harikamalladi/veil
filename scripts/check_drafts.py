"""Parse every draft file in data/testset/drafts/, validate it, and print counts.

Exits with an error (and the full list of problems) if anything is wrong.
Usage: uv run python scripts/check_drafts.py
"""

import sys
from collections import Counter
from pathlib import Path

from veil.labels import LABEL_NAMES
from veil.testset import KINDS, parse_drafts, validate_all

DRAFTS = Path("data/testset/drafts")


def main():
    files = sorted(DRAFTS.glob("*.txt"))
    if not files:
        sys.exit(f"no draft files in {DRAFTS}")
    docs = [d for f in files for d in parse_drafts(f.read_text(encoding="utf-8"))]

    problems = validate_all(docs)
    if problems:
        print(f"{len(problems)} problem(s):")
        print("\n".join(problems))
        sys.exit(1)

    kinds = Counter(d.kind for d in docs)
    labels = Counter(s.label for d in docs for s in d.spans)
    empty = sum(1 for d in docs if not d.spans)
    print(f"{len(docs)} documents in {len(files)} file(s), all valid. {empty} have nothing sensitive.\n")
    print("documents per kind:")
    for k in KINDS:
        print(f"  {k:14s}{kinds.get(k, 0):>4}")
    print(f"\nmarked items per label (total {sum(labels.values())}):")
    for name in LABEL_NAMES:
        print(f"  {name:14s}{labels.get(name, 0):>4}")


if __name__ == "__main__":
    main()
