"""Build the training mix: Nemotron-PII sample + Gemini Indian documents, split into train and validation (D-015).

Steps:
  1. Convert all 200,000 Nemotron documents to our labels (Day 1 mapping).
  2. Drop any document containing an ID-type value from the frozen test set (D-012).
  3. Sample NEMOTRON_N of them, favouring documents with rare labels ("balancing").
  4. Split into train / validation BEFORE repeating anything, so no document is in both.
     Gemini documents are split by request (job): the 15 documents of one request are similar,
     so they all go to the same side.
  5. Repeat the Gemini training documents GEMINI_REPEAT times.
  6. Save data/mix/train.jsonl and val.jsonl and print counts per label.

Usage: uv run python scripts/build_mix.py      (about 2 minutes, fixed seed, same result every time)
"""

import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from veil.data.nemotron import convert, parse_spans
from veil.labels import LABEL_NAMES
from veil.testset import load

SEED = 2026
NEMOTRON_N = 40_000
VAL_SHARE = 0.05
GEMINI_VAL_SHARE = 0.10        # larger: the Indian labels are rare, and a tiny validation slice gives noisy scores
GEMINI_REPEAT = 3
NEMOTRON = [Path("data/raw/nemotron/data/train-00000-of-00001.parquet"),
            Path("data/raw/nemotron/data/test-00000-of-00001.parquet")]
GEMINI = Path("data/generated/gemini_indian.jsonl")
TESTSET = Path("data/testset/test.jsonl")
OUT = Path("data/mix")


def _strip(text, s):
    """Some Nemotron labels include a space at the edge (' Wanderlust Adventures'). Trim it."""
    start, end = s.start, s.end
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return [start, end, s.label]


def record(id_, source, text, spans, ignore=()):
    return {"id": id_, "source": source, "text": text,
            "spans": [_strip(text, s) for s in spans if text[s.start:s.end].strip()],
            "ignore": [[s.start, s.end] for s in ignore]}


def exam_id_pattern() -> re.Pattern:
    values = {d.text[s.start:s.end] for d in load(TESTSET) for s in d.spans
              if s.label not in ("PERSON", "ORG", "ADDRESS") and s.end - s.start >= 8}
    return re.compile("|".join(re.escape(v) for v in sorted(values, key=len, reverse=True)))


def main():
    rng = random.Random(SEED)
    exam_ids = exam_id_pattern()

    # 1-2. convert Nemotron, drop documents containing test-set ID values
    nemo, dropped = [], 0
    for path in NEMOTRON:
        df = pd.read_parquet(path, columns=["uid", "text", "spans"])
        for uid, text, raw in zip(df.uid, df.text, df.spans):
            if exam_ids.search(text):
                dropped += 1
                continue
            c = convert(text, parse_spans(raw))
            nemo.append(record(f"nemo-{uid}", "nemotron", c.text, c.spans, c.ignore))
    print(f"Nemotron: {len(nemo) + dropped} documents, {dropped} dropped for containing a test-set ID value")

    # 3. balanced sample: a document's weight comes from its rarest label (rare labels -> picked more often)
    freq = Counter(lab for r in nemo for lab in {s[2] for s in r["spans"]})
    weights = np.array([max((1 / freq[lab]) ** 0.5 for lab in {s[2] for s in r["spans"]})
                        if r["spans"] else (1 / max(freq.values())) ** 0.5 for r in nemo])
    picked = np.random.default_rng(SEED).choice(len(nemo), size=NEMOTRON_N, replace=False, p=weights / weights.sum())
    sample = [nemo[i] for i in sorted(picked)]

    # 4. split (before repeating anything)
    rng.shuffle(sample)
    n_val = int(len(sample) * VAL_SHARE)
    nemo_val, nemo_train = sample[:n_val], sample[n_val:]

    gemini = [record(d.id, "gemini", d.text, d.spans) for d in load(GEMINI)]
    jobs = sorted({r["id"].rsplit("-", 1)[0] for r in gemini})          # gen-v5-0012-7 -> gen-v5-0012
    rng.shuffle(jobs)
    val_jobs = set(jobs[:max(1, int(len(jobs) * GEMINI_VAL_SHARE))])
    gem_val = [r for r in gemini if r["id"].rsplit("-", 1)[0] in val_jobs]
    gem_train = [r for r in gemini if r["id"].rsplit("-", 1)[0] not in val_jobs]

    # 5. repeat the Indian training documents so the model sees enough of them
    train = nemo_train + gem_train * GEMINI_REPEAT
    val = nemo_val + gem_val
    rng.shuffle(train)

    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("val", val)):
        with (OUT / f"{name}.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 6. report
    def counts(rows):
        return Counter(s[2] for r in rows for s in r["spans"])
    print(f"\n{'':14s}{'train':>9s}{'val':>8s}   (train = {len(nemo_train)} Nemotron + {len(gem_train)} Gemini x{GEMINI_REPEAT};"
          f" val = {len(nemo_val)} Nemotron + {len(gem_val)} Gemini)")
    print(f"{'documents':14s}{len(train):9d}{len(val):8d}")
    ct, cv = counts(train), counts(val)
    for lab in LABEL_NAMES:
        print(f"{lab:14s}{ct[lab]:9d}{cv[lab]:8d}")
    print(f"{'no items':14s}{sum(1 for r in train if not r['spans']):9d}{sum(1 for r in val if not r['spans']):8d}")
    print(f"\nsaved {OUT}/train.jsonl and val.jsonl")


if __name__ == "__main__":
    main()
