"""The test set is frozen (D-012). These tests fail if the file changes in any way."""

import hashlib
from collections import Counter
from pathlib import Path

from veil.testset import KINDS, load

TESTSET = Path(__file__).resolve().parents[1] / "data" / "testset" / "test.jsonl"
RECORDED_HASH = (TESTSET.parent / "test.jsonl.sha256").read_text().strip()


def test_file_is_unchanged():
    # SHA-256 is a fingerprint of the file's bytes: change one character and it changes completely.
    assert hashlib.sha256(TESTSET.read_bytes()).hexdigest() == RECORDED_HASH, (
        "data/testset/test.jsonl has changed. The test set is frozen (D-012): never edit it."
    )


def test_contents_are_valid_and_complete():
    docs = load(TESTSET)          # load() also runs the validator on every document
    assert len(docs) == 150
    assert Counter(d.kind for d in docs) == {k: 25 for k in KINDS}
