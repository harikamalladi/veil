"""Masker tests (D-011, D-018): consistent stand-ins, safe fakes, switches, and exact round trips."""

import random
import re
from pathlib import Path

import pytest

from veil.labels import LABEL_NAMES
from veil.masking import MaskSettings, make_stand_in, mask_texts, restore_exact
from veil.rules.checksums import digits_only, luhn_valid, verhoeff_valid
from veil.spans import Span


def spans_for(text: str, items: list[tuple[str, str]]) -> list[Span]:
    """Mark every occurrence of each (value, label) in text."""
    out = []
    for value, label in items:
        out += [Span(m.start(), m.end(), label) for m in re.finditer(re.escape(value), text)]
    return out


ALL_ON = MaskSettings()


def test_same_value_same_stand_in_across_messages():
    msgs = ["I'm Ravi Kumar from Kestrel Bank.", "Ravi Kumar again. Please email Meera.", "Meera and Ravi Kumar"]
    items = [("Ravi Kumar", "PERSON"), ("Kestrel Bank", "ORG"), ("Meera", "PERSON")]
    masked, mapping = mask_texts(msgs, [spans_for(m, items) for m in msgs], ALL_ON)
    assert masked == ["I'm Person_1 from Org_1.", "Person_1 again. Please email Person_2.", "Person_2 and Person_1"]
    assert mapping.to_real == {"Person_1": "Ravi Kumar", "Org_1": "Kestrel Bank", "Person_2": "Meera"}


def test_numbering_is_stable_when_the_conversation_grows():
    """The gateway stores nothing: turn 2 re-masks the whole history and must reuse turn 1's stand-ins."""
    items = [("Ravi", "PERSON"), ("Meera", "PERSON")]
    turn1 = ["Ravi called."]
    turn2 = ["Ravi called.", "Ravi? Never heard of him.", "Meera wants to know."]
    m1, _ = mask_texts(turn1, [spans_for(m, items) for m in turn1], ALL_ON)
    m2, _ = mask_texts(turn2, [spans_for(m, items) for m in turn2], ALL_ON)
    assert m2[0] == m1[0] == "Person_1 called."
    assert m2[2] == "Person_2 wants to know."


def test_number_fakes_keep_the_shape_and_pass_checksums():
    real_card, real_aadhaar = "4111 1111 1111 1111", "2345-6789-0124"
    card = make_stand_in("CARD_NUMBER", 1, real_card)
    aadhaar = make_stand_in("AADHAAR", 1, real_aadhaar)
    assert re.fullmatch(r"4\d{3} \d{4} \d{4} \d{4}", card) and luhn_valid(digits_only(card)) and card != real_card
    assert re.fullmatch(r"[2-9]\d{3}-\d{4}-\d{4}", aadhaar) and verhoeff_valid(digits_only(aadhaar))
    phone = make_stand_in("PHONE", 1, "+91 98765 43210")
    assert re.fullmatch(r"\+91 9\d{4} \d{5}", phone) and phone != "+91 98765 43210"
    pan = make_stand_in("PAN", 1, "ABCPE1234F")
    assert re.fullmatch(r"[A-Z]{3}P[A-Z]\d{4}[A-Z]", pan)
    assert make_stand_in("IP_ADDRESS", 1, "10.1.2.3") == "192.0.2.1"
    assert make_stand_in("IP_ADDRESS", 1, "fe80::1") == "2001:db8::1"
    assert make_stand_in("EMAIL", 3, "a@b.com") == "email3@example.com"


def test_fakes_do_not_depend_on_the_real_digits():
    """Two different real cards in the same position get the same fake apart from the kept last 4 (D-021):
    nothing else of the real value leaks."""
    a = make_stand_in("CARD_NUMBER", 1, "4111 1111 1111 1111")
    b = make_stand_in("CARD_NUMBER", 1, "4999 2222 3333 1111")
    assert a == b


def test_card_and_account_fakes_keep_the_real_last_4_digits():
    card = make_stand_in("CARD_NUMBER", 1, "5105 1051 0510 5100")
    assert card.endswith("5100") and card != "5105 1051 0510 5100" and luhn_valid(digits_only(card))
    assert make_stand_in("BANK_ACCOUNT", 1, "50100234567812").endswith("7812")
    aadhaar = make_stand_in("AADHAAR", 1, "2345 6789 0124")
    assert not aadhaar.endswith("0124")        # Aadhaar stays fully fake: its last 4 are used for verification


def test_switched_off_label_passes_through_unchanged():
    msg = ["Ravi Kumar works at Kestrel Bank."]
    items = [("Ravi Kumar", "PERSON"), ("Kestrel Bank", "ORG")]
    settings = MaskSettings(masked=frozenset(LABEL_NAMES) - {"ORG"})
    masked, mapping = mask_texts(msg, [spans_for(msg[0], items)], settings)
    assert masked == ["Person_1 works at Kestrel Bank."]
    assert "Kestrel Bank" not in mapping.to_stand_in


def test_settings_from_environment(monkeypatch):
    monkeypatch.setenv("VEIL_DONT_MASK", "org, dob")
    s = MaskSettings.from_env()
    assert s.unmasked == ["ORG", "DOB"]
    monkeypatch.setenv("VEIL_DONT_MASK", "ORG,NAMES")
    with pytest.raises(ValueError, match="NAMES"):
        MaskSettings.from_env()
    monkeypatch.delenv("VEIL_DONT_MASK")
    assert MaskSettings.from_env().unmasked == []


def test_restore_does_not_confuse_person_1_and_person_10():
    msgs = [" ".join(f"N{i}x" for i in range(1, 12))]
    items = [(f"N{i}x", "PERSON") for i in range(1, 12)]
    masked, mapping = mask_texts(msgs, [spans_for(msgs[0], items)], ALL_ON)
    assert "Person_10" in masked[0] and "Person_1 " in masked[0]
    assert restore_exact(masked[0], mapping) == msgs[0]


def test_round_trip_on_the_generated_documents():
    """Mask then restore 300 real-looking documents: every one must come back exactly."""
    from veil.testset import load
    path = Path("data/generated/gemini_indian.jsonl")
    if not path.exists():
        pytest.skip("generated data not built")
    docs = random.Random(1).sample(load(path), 300)
    for d in docs:
        masked, mapping = mask_texts([d.text], [d.spans], ALL_ON)
        assert restore_exact(masked[0], mapping) == d.text, d.id


def test_masked_text_contains_no_masked_value():
    from veil.testset import load
    path = Path("data/generated/gemini_indian.jsonl")
    if not path.exists():
        pytest.skip("generated data not built")
    leaks = 0
    for d in random.Random(2).sample(load(path), 300):
        masked, mapping = mask_texts([d.text], [d.spans], ALL_ON)
        for real in mapping.to_stand_in:
            if len(real) >= 4 and re.search(r"(?<![\w])" + re.escape(real) + r"(?![\w])", masked[0]):
                leaks += 1
    assert leaks == 0


def test_a_value_detected_once_is_hidden_everywhere():
    msgs = ["Agreement between Gulab Mansukhani and the bank.", "Signed: *Gulab Mansukhani*  PIN 9021, amount 9021.50"]
    spans = [spans_for(msgs[0], [("Gulab Mansukhani", "PERSON")]), spans_for(msgs[1], [("9021", "PASSWORD")])[:1]]
    masked, _ = mask_texts(msgs, spans, ALL_ON)
    assert masked[0] == "Agreement between Person_1 and the bank."
    assert masked[1].startswith("Signed: *Person_1*  PIN PASSWORD_1")
    assert masked[1].endswith("amount 9021.50")      # "9021" inside an amount is part of a longer number: left alone


# ---------- restorer (D-019) ----------

from veil.masking import restore  # noqa: E402


def masked_one(text, items):
    masked, mapping = mask_texts([text], [spans_for(text, items)], ALL_ON)
    return masked[0], mapping


def test_restore_tolerates_how_llms_rewrite_name_stand_ins():
    _, m = masked_one("Ravi Kumar and Kestrel Bank", [("Ravi Kumar", "PERSON"), ("Kestrel Bank", "ORG")])
    for variant in ["Person_1", "person_1", "PERSON_1", "Person 1", "Person-1", "Person1", "Person\\_1", "**Person_1**"]:
        out, rep = restore(f"Hello {variant}!", m)
        assert "Ravi Kumar" in out and rep.restored == 1, variant
    out, _ = restore("Org_1's office", m)
    assert out == "Kestrel Bank's office"


def test_restore_never_reads_person_1_inside_person_12():
    _, m = masked_one("Ravi", [("Ravi", "PERSON")])
    out, rep = restore("Person_12 and Person_1", m)
    assert out == "Person_12 and Ravi"
    assert rep.unknown == ["Person_12"]


def test_restore_finds_regrouped_numbers():
    text = "card 4111 1111 1111 1111, aadhaar 2345 6789 0124, phone +91 98765 43210"
    masked, m = masked_one(text, [("4111 1111 1111 1111", "CARD_NUMBER"), ("2345 6789 0124", "AADHAAR"),
                                  ("+91 98765 43210", "PHONE")])
    fake = {m.labels[k]: k for k in m.to_real}
    reply = (f"{fake['CARD_NUMBER'].replace(' ', '')} / {fake['AADHAAR'].replace(' ', '-')} / "
             f"{fake['PHONE'][4:].replace(' ', '')}")                 # no spaces, dashes, no country code
    out, rep = restore(reply, m)
    assert out == "4111 1111 1111 1111 / 2345 6789 0124 / +91 98765 43210"
    assert rep.restored == 3 and rep.unknown == []


def test_restore_reports_invented_stand_ins_and_leaves_them():
    _, m = masked_one("Ravi", [("Ravi", "PERSON")])
    out, rep = restore("Person_1 met Person_7 and wrote to email9@example.com", m)
    assert out == "Ravi met Person_7 and wrote to email9@example.com"
    assert rep.unknown == ["Person_7", "email9@example.com"]


def test_restore_is_a_single_pass():
    # A real value that looks like a stand-in must not be restored a second time.
    _, m = masked_one("Org_2 is our code name; Ravi leads it", [("Org_2 is our code name", "OTHER_ID"), ("Ravi", "PERSON")])
    out, _ = restore("ID_1 / Person_1", m)
    assert out == "Org_2 is our code name / Ravi"


def test_round_trip_survives_llm_style_rewrites_on_generated_documents():
    """Mask 300 documents, rewrite stand-ins the way LLMs do (case, spacing, number grouping), restore."""
    from veil.testset import load
    path = Path("data/generated/gemini_indian.jsonl")
    if not path.exists():
        pytest.skip("generated data not built")
    rng = random.Random(3)
    for d in rng.sample(load(path), 300):
        masked, mapping = mask_texts([d.text], [d.spans], ALL_ON)
        text = masked[0]
        for s_in, label in mapping.labels.items():
            if s_in not in text:
                continue
            if "_" in s_in and label not in ("API_KEY", "PASSWORD"):
                text = text.replace(s_in, rng.choice([s_in.lower(), s_in.upper(), s_in.replace("_", " ")]))
            elif label in ("CARD_NUMBER", "AADHAAR", "BANK_ACCOUNT") and " " in s_in:
                text = text.replace(s_in, s_in.replace(" ", ""))
        restored, report = restore(text, mapping)
        assert restored == d.text, d.id


# ---------- streaming restorer (D-022) ----------

from veil.masking import StreamRestorer  # noqa: E402


def streamed(reply, mapping, pieces):
    sr = StreamRestorer(mapping)
    return "".join([sr.feed(p) for p in pieces] + [sr.flush()]), sr


def tricky_reply():
    text = "Ravi Kumar (card 4111 1111 1111 1111, phone +91 98765 43210, ravi@x.in) and Meera"
    _, m = masked_one(text, [("Ravi Kumar", "PERSON"), ("Meera", "PERSON"), ("4111 1111 1111 1111", "CARD_NUMBER"),
                             ("+91 98765 43210", "PHONE"), ("ravi@x.in", "EMAIL")])
    fake = {m.labels[k] + str(i): k for i, k in enumerate(m.to_real)}
    card = next(k for k in m.to_real if m.labels[k] == "CARD_NUMBER")
    phone = next(k for k in m.to_real if m.labels[k] == "PHONE")
    reply = (f"Dear **person_1**, card {card.replace(' ', '')} and {phone[4:]} noted; EMAIL1@example.com. "
             f"Also Person\\_2, xPerson_1 (not a stand-in), Person_12, and Person_2.")
    return reply, m


def test_stream_equals_full_restore_at_every_two_piece_split():
    reply, m = tricky_reply()
    expected = restore(reply, m)[0]
    for i in range(len(reply) + 1):
        assert streamed(reply, m, [reply[:i], reply[i:]])[0] == expected, i


def test_stream_equals_full_restore_character_by_character_and_random_pieces():
    reply, m = tricky_reply()
    expected = restore(reply, m)[0]
    assert streamed(reply, m, list(reply))[0] == expected
    rng = random.Random(4)
    for _ in range(300):
        cuts = sorted(rng.sample(range(1, len(reply)), rng.randint(1, 12)))
        pieces = [reply[a:b] for a, b in zip([0] + cuts, cuts + [len(reply)])]
        assert streamed(reply, m, pieces)[0] == expected


def test_stream_never_sends_half_a_stand_in():
    """At every moment, what has been sent is the beginning of the correct final text:
    if half a stand-in (or a wrongly restored value) ever went out, this would fail."""
    reply, m = tricky_reply()
    expected = restore(reply, m)[0]
    sr, sent = StreamRestorer(m), ""
    for ch in reply:
        sent += sr.feed(ch)
        assert expected.startswith(sent)
    assert sent + sr.flush() == expected


def test_stream_report_counts_and_lists_unknown():
    reply, m = tricky_reply()
    _, sr = streamed(reply, m, [reply[i:i + 5] for i in range(0, len(reply), 5)])
    full = restore(reply, m)[1]
    assert sr.report().restored == full.restored and sr.report().unknown == full.unknown == ["Person_12"]


def test_stream_with_nothing_masked_passes_text_straight_through():
    _, m = masked_one("nothing here", [])
    sr = StreamRestorer(m)
    assert sr.feed("Hello") == "Hello" and sr.feed(" world") == " world" and sr.flush() == ""


# ---------- badly cut spans, as a real model produces them (D-026) ----------

def test_a_partly_marked_word_is_masked_whole_and_restored():
    text = "GURPREET SINGH AULAKH, a/c 3091029384716"
    masked, m = mask_texts([text], [[Span(0, 19, "PERSON"), Span(30, 38, "BANK_ACCOUNT")]], ALL_ON)
    assert masked[0].startswith("Person_1, a/c ") and "3091" not in masked[0]
    assert restore(masked[0], m)[0] == text


def test_two_labels_inside_one_word_become_one_stand_in():
    text = "IFSC AMBL0002341, thanks"
    masked, m = mask_texts([text], [[Span(5, 9, "ORG"), Span(9, 16, "OTHER_ID")]], ALL_ON)
    assert masked[0] == "IFSC ID_1, thanks" and restore(masked[0], m)[0] == text


def test_short_values_get_a_readable_stand_in_not_a_short_number():
    text = "Old PAN and a/c 37"
    masked, m = mask_texts([text], [[Span(4, 7, "PAN"), Span(16, 18, "BANK_ACCOUNT")]], ALL_ON)
    assert masked[0] == "Old PAN_1 and a/c BANK_ACCOUNT_1"
    assert restore("In 42 days, bank_account 1 closes", m)[0] == "In 42 days, 37 closes"


def test_stray_edges_and_touching_spans_do_not_run_stand_ins_together():
    text = "Phone: (587) 392-8755\nDOB: 14-08-1992 [11:49]"
    spans = [Span(6, 22, "PHONE"), Span(27, 38, "DOB"), Span(38, 40, "API_KEY")]
    masked, m = mask_texts([text], [spans], ALL_ON)
    assert masked[0].startswith("Phone: (") and "\nDOB: DOB_1 " in masked[0]
    assert restore(masked[0], m)[0] == text
    digits = "".join(c for c in next(k for k in m.to_real if m.labels[k] == "PHONE") if c.isdigit())
    assert restore(f"Call {digits}.", m)[0] == "Call (587) 392-8755."


def test_round_trip_with_random_badly_cut_spans():
    """Any spans at all, cut anywhere and with any label, must come back exactly, streamed or not."""
    from veil.testset import load
    path = Path("data/generated/gemini_indian.jsonl")
    if not path.exists():
        pytest.skip("generated data not built")
    rng = random.Random(6)
    for d in rng.sample(load(path), 400):
        spans = []
        for _ in range(rng.randint(1, 12)):
            a = rng.randrange(len(d.text) - 1)
            spans.append(Span(a, min(len(d.text), a + rng.randint(1, 25)), rng.choice(LABEL_NAMES)))
        masked, m = mask_texts([d.text], [spans], ALL_ON)
        assert restore(masked[0], m)[0] == d.text, d.id
        pieces = [masked[0][i:i + 7] for i in range(0, len(masked[0]), 7)]
        assert streamed(masked[0], m, pieces)[0] == d.text, d.id


def test_report_never_contains_part_of_a_real_value():
    """The word before a restored number used to make "Aadhaar 3588" look like a leftover stand-in, and it was logged."""
    from veil.masking import Mapping
    m = Mapping()
    fake = m.stand_in_for("AADHAAR", "3588 1399 8697")
    reply = f"Aadhaar {fake} is noted. Ask Person_9."
    text, rep = restore(reply, m)
    assert text == "Aadhaar 3588 1399 8697 is noted. Ask Person_9."
    assert rep.unknown == ["Person_9"]
    _, sr = streamed(reply, m, [reply[i:i + 4] for i in range(0, len(reply), 4)])
    assert sr.report().unknown == ["Person_9"]
