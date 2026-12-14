"""Tests for the Presidio adapter's own logic (not for Presidio itself)."""

from presidio_analyzer import RecognizerResult

from veil.baselines.presidio import TO_VEIL, keep_best
from veil.labels import LABEL_NAMES


def r(entity, start, end, score):
    return RecognizerResult(entity_type=entity, start=start, end=end, score=score)


def test_overlaps_keep_the_highest_score_then_the_longest():
    results = [r("DATE_TIME", 5, 16, 0.85), r("PHONE_NUMBER", 0, 16, 0.4),   # overlap: score wins
               r("PERSON", 20, 30, 0.85), r("LOCATION", 20, 25, 0.85)]       # tie: longer wins
    kept = keep_best(results)
    assert [(k.entity_type, k.start, k.end) for k in kept] == [("DATE_TIME", 5, 16), ("PERSON", 20, 30)]


def test_every_mapped_type_becomes_a_real_veil_label():
    assert set(TO_VEIL.values()) <= set(LABEL_NAMES)
