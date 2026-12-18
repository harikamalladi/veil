"""Tests for combining model and rules (D-017), plus a smoke test of the trained model if it exists."""

from pathlib import Path

import pytest

from veil.detector import CHECKPOINT, combine, longest_wins
from veil.spans import Span


def test_longest_wins_merges_window_duplicates_and_cut_off_items():
    # the same name found in two overlapping windows, once cut off at a window edge
    spans = [Span(10, 21, "PERSON"), Span(10, 21, "PERSON"), Span(10, 15, "PERSON"), Span(30, 35, "PHONE")]
    assert longest_wins(spans) == [Span(10, 21, "PERSON"), Span(30, 35, "PHONE")]


def test_checksum_confirmed_rule_replaces_the_model_label_on_the_same_digits():
    model = [Span(5, 19, "BANK_ACCOUNT")]           # model thinks these 12 digits are an account number
    rules = [Span(5, 19, "AADHAAR")]                # rules: the same digits pass Verhoeff
    assert combine(model, rules) == [Span(5, 19, "AADHAAR")]


def test_checksum_rule_never_cuts_a_longer_model_span_short():
    # "ccpay.5555555555554444@kestrel": the digits pass Luhn, but the whole thing is a UPI ID
    model = [Span(0, 30, "UPI_ID")]
    rules = [Span(6, 22, "CARD_NUMBER")]
    assert combine(model, rules) == [Span(0, 30, "UPI_ID")]


def test_combined_hides_at_least_what_the_model_hides():
    model = [Span(0, 30, "UPI_ID"), Span(40, 52, "BANK_ACCOUNT"), Span(60, 70, "PERSON"), Span(100, 108, "PERSON")]
    rules = [Span(6, 22, "CARD_NUMBER"), Span(40, 52, "AADHAAR"), Span(80, 90, "EMAIL"), Span(104, 120, "PHONE")]
    out = combine(model, rules)
    hidden = {i for s in out for i in range(s.start, s.end)}
    assert all(i in hidden for s in model + rules for i in range(s.start, s.end))


def test_union_keeps_what_either_detector_finds():
    model = [Span(0, 10, "PERSON")]
    rules = [Span(20, 35, "EMAIL")]
    assert combine(model, rules) == [Span(0, 10, "PERSON"), Span(20, 35, "EMAIL")]


def test_overlap_without_checksum_keeps_the_longer_span():
    model = [Span(0, 12, "PHONE")]                  # "+91 98765 4321"
    rules = [Span(4, 12, "PHONE")]
    assert combine(model, rules) == [Span(0, 12, "PHONE")]


@pytest.mark.skipif(not Path(CHECKPOINT).exists(), reason="no trained model yet")
def test_trained_model_finds_items_in_a_sentence():
    from veil.detector import ModelDetector
    det = ModelDetector()
    text = "Hi, I'm Kavya Reddy. My PAN is BQRPK4821M and you can reach me at kavya.r@okhdfcbank via UPI."
    found = {(text[s.start:s.end], s.label) for s in det.detect(text)}
    assert ("Kavya Reddy", "PERSON") in found
    assert ("BQRPK4821M", "PAN") in found
    assert ("kavya.r@okhdfcbank", "UPI_ID") in found
