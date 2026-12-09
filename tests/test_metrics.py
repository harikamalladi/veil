"""Metric tests on tiny examples whose right answers were worked out by hand."""

import pytest

from veil.eval.metrics import ALL, evaluate
from veil.spans import Span


def sp(text, value, label):
    i = text.index(value)
    return Span(i, i + len(value), label)


def test_perfect_detector():
    t = "Call Ravi at 9876543210."
    gold = [sp(t, "Ravi", "PERSON"), sp(t, "9876543210", "PHONE")]
    r = evaluate([t], [gold], [list(gold)])
    a = r.per_label[ALL]
    assert (a.precision, a.recall, a.f1) == (1.0, 1.0, 1.0)
    assert a.char_leak == 0.0 and a.item_leak == 0.0
    assert r.doc_leak == 0.0 and r.over_mask == 0.0


def test_detector_that_finds_nothing_leaks_everything():
    t = "Call Ravi at 9876543210."
    gold = [sp(t, "Ravi", "PERSON"), sp(t, "9876543210", "PHONE")]
    r = evaluate([t], [gold], [[]])
    a = r.per_label[ALL]
    assert a.precision is None          # no predictions: precision undefined, not 0
    assert a.recall == 0.0
    assert a.char_leak == 1.0 and a.item_leak == 1.0 and r.doc_leak == 1.0


def test_partial_name_is_a_leak_but_a_partial_match():
    # Only "Jason" of "Jason Smith" is masked: "Smith" (5 of 10 non-space chars) still reaches the LLM.
    t = "Hi Jason Smith"
    gold = [sp(t, "Jason Smith", "PERSON")]
    pred = [sp(t, "Jason", "PERSON")]
    s = evaluate([t], [gold], [pred]).per_label["PERSON"]
    assert s.precision == 0.0 and s.recall == 0.0            # not exact
    assert s.precision_partial == 1.0 and s.recall_partial == 1.0
    assert s.char_leak == pytest.approx(5 / 10)               # the space is not counted
    assert s.item_leak == 1.0


def test_wrong_label_still_hides_the_data():
    # The name is masked as ORG: wrong label (precision/recall 0), but nothing leaks.
    t = "Hi Jason Smith"
    gold = [sp(t, "Jason Smith", "PERSON")]
    pred = [sp(t, "Jason Smith", "ORG")]
    r = evaluate([t], [gold], [pred])
    assert r.per_label["PERSON"].recall == 0.0
    assert r.per_label["ORG"].precision == 0.0
    assert r.per_label["PERSON"].char_leak == 0.0
    assert r.doc_leak == 0.0


def test_over_masking_counts_normal_characters():
    # Gold: nothing sensitive. Detector masks "Monday" (6 of 16 non-space chars).
    t = "See you on Monday ok"
    r = evaluate([t], [[]], [[sp(t, "Monday", "DOB")]])
    assert r.over_mask == pytest.approx(6 / 16)   # "Seeyouon" 8 + "Monday" 6 + "ok" 2 = 16
    assert r.per_label["DOB"].precision == 0.0
    assert r.doc_leak == 0.0


def test_mixed_two_documents():
    t1 = "PAN ABCPE1234F, mail a@b.co"
    t2 = "Card 4111 1111 1111 1111"
    gold1 = [sp(t1, "ABCPE1234F", "PAN"), sp(t1, "a@b.co", "EMAIL")]
    gold2 = [sp(t2, "4111 1111 1111 1111", "CARD_NUMBER")]
    pred1 = [sp(t1, "ABCPE1234F", "PAN"), sp(t1, "mail", "PERSON")]   # 1 right, 1 wrong, email missed
    pred2 = [sp(t2, "4111 1111 1111 1111", "CARD_NUMBER")]
    r = evaluate([t1, t2], [gold1, gold2], [pred1, pred2])
    a = r.per_label[ALL]
    assert (a.gold, a.pred) == (3, 3)
    assert a.precision == pytest.approx(2 / 3)
    assert a.recall == pytest.approx(2 / 3)
    assert a.item_leak == pytest.approx(1 / 3)          # only the email leaked
    assert r.doc_leak == pytest.approx(1 / 2)           # doc 1 leaks, doc 2 does not
    assert r.per_label["EMAIL"].recall == 0.0


def test_span_outside_text_is_an_error():
    with pytest.raises(ValueError):
        evaluate(["short"], [[Span(0, 99, "PERSON")]], [[]])


def test_mismatched_lengths_is_an_error():
    with pytest.raises(ValueError):
        evaluate(["a", "b"], [[]], [[], []])
