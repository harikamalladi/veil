"""Test-set format tests. All values are fake."""

import pytest

from veil.spans import Span
from veil.testset import (Doc, InvalidTestSet, load, parse_drafts, parse_tagged, save, to_tagged,
                          validate, validate_all)


def values(text, spans):
    return [(text[s.start:s.end], s.label) for s in spans]


# ---------- parsing tags ----------

def test_parse_tagged_gives_exact_positions():
    text, spans = parse_tagged("Hi ⟦PERSON|Ravi⟧, call ⟦PHONE|+91 98765 43210⟧.")
    assert text == "Hi Ravi, call +91 98765 43210."
    assert spans == [Span(3, 7, "PERSON"), Span(14, 29, "PHONE")]
    assert values(text, spans) == [("Ravi", "PERSON"), ("+91 98765 43210", "PHONE")]


def test_no_tags_means_no_spans():
    assert parse_tagged("Meeting moved to Monday.") == ("Meeting moved to Monday.", [])


def test_tagging_round_trip():
    tagged = "Card ⟦CARD_NUMBER|4111 1111 1111 1111⟧ for ⟦PERSON|Ananya Iyer⟧"
    text, spans = parse_tagged(tagged)
    assert to_tagged(Doc("d1", "mixed", text, spans)) == tagged


@pytest.mark.parametrize("bad", ["Hi ⟦PERSON|Ravi", "Hi ⟦PERSON Ravi⟧", "Hi Ravi⟧"])
def test_broken_tag_fails_loudly(bad):
    with pytest.raises(InvalidTestSet):
        parse_tagged(bad)


def test_parse_drafts_splits_documents():
    source = (
        "Comments before the first header are skipped.\n"
        "### chat-001 chat\n"
        "hey ⟦PERSON|Ravi⟧\n"
        "\n"
        "### code-001 code\n"
        "KEY = \"⟦API_KEY|sk-proj-FAKE0000fake0000FAKE0000⟧\"\n"
    )
    docs = parse_drafts(source)
    assert [(d.id, d.kind, d.text) for d in docs] == [
        ("chat-001", "chat", "hey Ravi"),
        ("code-001", "code", 'KEY = "sk-proj-FAKE0000fake0000FAKE0000"'),
    ]
    assert values(docs[1].text, docs[1].spans) == [("sk-proj-FAKE0000fake0000FAKE0000", "API_KEY")]


# ---------- validation ----------

def doc_from(tagged, kind="mixed", id="d1"):
    text, spans = parse_tagged(tagged)
    return Doc(id, kind, text, spans)


def test_good_document_has_no_problems():
    d = doc_from("⟦PERSON|Ananya Iyer⟧, Aadhaar ⟦AADHAAR|2345 6789 0124⟧, PAN ⟦PAN|ABCPE1234F⟧, "
                 "card ⟦CARD_NUMBER|4111 1111 1111 1111⟧, UPI ⟦UPI_ID|ananya.iyer@okaxis⟧, "
                 "IP ⟦IP_ADDRESS|203.0.113.42⟧, mail ⟦EMAIL|ananya@example.com⟧")
    assert validate(d) == []


@pytest.mark.parametrize("tagged, expected", [
    ("⟦SALARY|50000⟧", "unknown label"),
    ("Aadhaar ⟦AADHAAR|2345 6789 0125⟧", "Verhoeff"),         # last digit changed
    ("card ⟦CARD_NUMBER|4111 1111 1111 1112⟧", "Luhn"),
    ("PAN ⟦PAN|ABCDE1234F⟧", "holder type"),                  # E is not a valid 4th letter
    ("pay ⟦UPI_ID|ravi@okaxis.com⟧", "no dot after @"),       # that's an email
    ("ip ⟦IP_ADDRESS|999.1.1.1⟧", "IP address"),
    ("hi ⟦PERSON| Ravi⟧", "spaces or quotes"),
    ("key ⟦API_KEY|\"sk-proj-FAKE0000fake0000FAKE0000\"⟧", "spaces or quotes"),
])
def test_validator_catches_mistakes(tagged, expected):
    problems = validate(doc_from(tagged))
    assert len(problems) == 1 and expected in problems[0], problems


def test_overlapping_spans_are_a_problem():
    d = Doc("d1", "mixed", "Ananya Iyer", [Span(0, 11, "PERSON"), Span(7, 11, "PERSON")])
    assert any("overlaps" in p for p in validate(d))


def test_unknown_kind_and_duplicate_ids():
    docs = [doc_from("a", kind="poem"), doc_from("b")]
    problems = validate_all(docs)
    assert any("kind 'poem'" in p for p in problems)
    assert any("duplicate id" in p for p in problems)


# ---------- saving and loading ----------

def test_save_and_load_round_trip(tmp_path):
    docs = [doc_from("Hi ⟦PERSON|Ravi⟧", id="a"), doc_from("No secrets here.", id="b")]
    path = tmp_path / "t.jsonl"
    save(docs, path)
    assert load(path) == docs


def test_save_refuses_bad_documents(tmp_path):
    path = tmp_path / "t.jsonl"
    with pytest.raises(InvalidTestSet):
        save([doc_from("card ⟦CARD_NUMBER|4111 1111 1111 1112⟧")], path)
    assert not path.exists()     # nothing half-written


def test_load_catches_a_hand_edited_file(tmp_path):
    # Someone edits the text but forgets to move the span: the stored value no longer matches.
    path = tmp_path / "t.jsonl"
    path.write_text('{"id": "a", "kind": "chat", "text": "Hi Ravi", '
                    '"spans": [{"start": 0, "end": 2, "label": "PERSON", "text": "Ravi"}]}\n')
    with pytest.raises(InvalidTestSet):
        load(path)
