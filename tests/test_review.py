"""Review-tool logic tests. All values are fake."""

import pytest

from veil.review import CommandError, edit, mark_list, render
from veil.testset import Doc, parse_tagged


def doc(tagged):
    text, spans = parse_tagged(tagged)
    return Doc("d1", "chat", text, spans)


def tagged(d):
    from veil.testset import to_tagged
    return to_tagged(d)


D = doc("Hi ⟦PERSON|Ravi⟧, Ravi here. Call ⟦PHONE|98765 43210⟧. Ravindra says hi.")


def test_render_numbers_marks_in_reading_order():
    assert render(D, color=False) == "Hi Ravi[1], Ravi here. Call 98765 43210[2]. Ravindra says hi."
    assert "PHONE" in mark_list(D, color=False)


def test_delete():
    d, msg = edit(D, "d 2")
    assert tagged(d) == "Hi ⟦PERSON|Ravi⟧, Ravi here. Call 98765 43210. Ravindra says hi."
    assert "deleted 2" in msg


def test_relabel_any_capitals():
    d, _ = edit(D, "l 1 org")
    assert tagged(d).startswith("Hi ⟦ORG|Ravi⟧")


def test_add_marks_every_unmarked_whole_word_occurrence():
    # The first "Ravi" is already marked; "Ravindra" must not be cut.
    d, msg = edit(D, "+ PERSON Ravi")
    assert tagged(d) == "Hi ⟦PERSON|Ravi⟧, ⟦PERSON|Ravi⟧ here. Call ⟦PHONE|98765 43210⟧. Ravindra says hi."
    assert "added 1" in msg


def test_add_text_with_spaces():
    d0 = doc("Mrs. Lakshmi Narayanan called.")
    d, _ = edit(d0, "+ PERSON Lakshmi Narayanan")
    assert tagged(d) == "Mrs. ⟦PERSON|Lakshmi Narayanan⟧ called."


def test_change_what_a_mark_covers():
    d0 = doc("Dear ⟦PERSON|Mrs. Iyer⟧,")
    d, _ = edit(d0, "x 1 Iyer")
    assert tagged(d) == "Dear Mrs. ⟦PERSON|Iyer⟧,"
    d2, _ = edit(d, "x 1 Mrs. Iyer")          # and back again: new text overlaps the old mark
    assert tagged(d2) == "Dear ⟦PERSON|Mrs. Iyer⟧,"


def test_original_document_is_never_changed():
    before = tagged(D)
    edit(D, "d 1")
    edit(D, "+ PERSON Ravi")
    assert tagged(D) == before


@pytest.mark.parametrize("line, expected", [
    ("d 9", "not a mark number"),
    ("d x", "not a mark number"),
    ("l 1 SALARY", "unknown label"),
    ("+ PERSON Priya", "not in the document"),
    ("+ PERSON Ravindr", "not in the document"),     # only part of a word
    ("+ PHONE 98765 43210", "already inside a mark"),
    ("x 1 Call", "does not overlap"),
    ("x 1 Ravi, Ravi here. Call 98765", "overlap another mark"),
    ("z", "unknown command"),
])
def test_bad_commands_explain_what_went_wrong(line, expected):
    with pytest.raises(CommandError, match=expected):
        edit(D, line)
