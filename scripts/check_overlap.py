"""Check that the frozen test set does not overlap with training data (D-004, D-012).

Three checks against every training document:
  1. exact copies: a test document's whole text appears in a training document
  2. shared passages: runs of 8 words in a row that appear in both
  3. shared sensitive values: a marked value from the test set (a name, number, key...) that
     also appears in training text. Common values (first names, published test card numbers)
     are expected; long unique values (keys, Aadhaar numbers) appearing would be a red flag.

Usage:
  uv run python scripts/check_overlap.py                      checks Nemotron-PII
  uv run python scripts/check_overlap.py --against generated  checks the Gemini-generated Indian data
"""

import argparse
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from veil.testset import load

TESTSET = Path("data/testset/test.jsonl")
NEMOTRON = [Path("data/raw/nemotron/data/train-00000-of-00001.parquet"),
            Path("data/raw/nemotron/data/test-00000-of-00001.parquet")]
GENERATED = Path("data/generated/gemini_indian.jsonl")
N = 8   # words per passage


def training_texts(source: str):
    if source == "generated":
        if not GENERATED.exists():
            raise SystemExit(f"missing {GENERATED}: run scripts/generate_indian.py first")
        yield from (d.text for d in load(GENERATED))
        return
    for path in NEMOTRON:
        if not path.exists():
            raise SystemExit(f"missing {path}: download Nemotron-PII first from https://huggingface.co/datasets/nvidia/Nemotron-PII")
        yield from pd.read_parquet(path, columns=["text"]).text


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def passages(text: str) -> set[tuple[str, ...]]:
    w = words(text)
    return {tuple(w[i:i + N]) for i in range(len(w) - N + 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--against", choices=["nemotron", "generated"], default="nemotron")
    args = ap.parse_args()
    docs = load(TESTSET)
    test_passages: dict[tuple[str, ...], str] = {}
    for d in docs:
        for p in passages(d.text):
            test_passages.setdefault(p, d.id)
    values = {d.text[s.start:s.end]: s.label for d in docs for s in d.spans}
    # Only values long enough to be searched for meaningfully (skip "Ravi", "731"...).
    long_values = {v: lab for v, lab in values.items() if len(v) >= 8}

    exact, shared_passages, value_hits, n_train = 0, Counter(), Counter(), 0
    texts_to_check = {d.text for d in docs}
    for text in training_texts(args.against):
        n_train += 1
        if any(t in text for t in texts_to_check):
            exact += 1
        for p in passages(text) & test_passages.keys():
            shared_passages[test_passages[p]] += 1
        for v in long_values:
            if v in text:
                value_hits[v] += 1

    print(f"training data: {args.against}, documents checked: {n_train}")
    print(f"test documents: {len(docs)}\n")
    print(f"1. exact copies of a test document in training data: {exact}")
    print(f"2. test documents sharing an {N}-word passage with training data: {len(shared_passages)}")
    for doc_id, n in shared_passages.most_common(10):
        print(f"     {doc_id:18s} {n} shared passage(s)")
    print(f"3. test values (8+ characters) also found in training text: {len(value_hits)} of {len(long_values)}")
    for v, n in value_hits.most_common(15):
        print(f"     {long_values[v]:12s} {v!r} in {n} training document(s)")


if __name__ == "__main__":
    main()
