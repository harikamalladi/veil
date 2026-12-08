"""Convert Nemotron-PII (both files) to our labels and print a sanity report.

Usage: uv run python scripts/inspect_nemotron.py [--examples 5]
"""

import argparse
import random
from collections import Counter

import pandas as pd

from veil.data.nemotron import convert, overlaps, parse_spans
from veil.labels import LABEL_NAMES

FILES = {
    "train": "data/raw/nemotron/data/train-00000-of-00001.parquet",
    "test": "data/raw/nemotron/data/test-00000-of-00001.parquet",
}


def show(conv, max_chars=600):
    """Print the text with each span shown as [value]LABEL."""
    out, pos = [], 0
    for s in conv.spans:
        out.append(conv.text[pos:s.start])
        out.append(f"\033[1;33m[{conv.text[s.start:s.end]}]{s.label}\033[0m")
        pos = s.end
    out.append(conv.text[pos:])
    text = "".join(out)
    print(text[:max_chars] + ("…" if len(text) > max_chars else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", type=int, default=5)
    args = ap.parse_args()

    counts, docs, overlap_docs, total_overlaps = Counter(), 0, 0, 0
    samples = []
    rng = random.Random(0)
    for split, path in FILES.items():
        df = pd.read_parquet(path, columns=["text", "spans", "locale"])
        for text, raw in zip(df.text, df.spans):
            conv = convert(text, parse_spans(raw))
            docs += 1
            n = overlaps(conv.spans)
            total_overlaps += n
            overlap_docs += n > 0
            counts.update(s.label for s in conv.spans)
            if rng.random() < 0.0005:
                samples.append(conv)

    print(f"documents converted: {docs}")
    print(f"documents with overlapping spans: {overlap_docs} ({total_overlaps} overlaps)")
    print("\nspans per Veil label:")
    for name in LABEL_NAMES:
        print(f"  {name:14s}{counts.get(name, 0):>9}")
    for conv in rng.sample(samples, min(args.examples, len(samples))):
        print("\n" + "-" * 80)
        show(conv)


if __name__ == "__main__":
    main()
