import pytest

from veil.data.nemotron import KNOWN, UnknownLabelError, convert


def span(text, value, label):
    """Build a Nemotron-style span for the first occurrence of `value` in `text`."""
    start = text.index(value)
    return {"start": start, "end": start + len(value), "text": value, "label": label}


def as_tuples(conv):
    return [(conv.text[s.start:s.end], s.label) for s in conv.spans]


def test_first_and_last_name_merge_into_one_person():
    t = "I, Jason Smith, apply."
    c = convert(t, [span(t, "Jason", "first_name"), span(t, "Smith", "last_name")])
    assert as_tuples(c) == [("Jason Smith", "PERSON")]


def test_names_separated_by_a_comma_stay_separate():
    t = "Jason, Smith"
    c = convert(t, [span(t, "Jason", "first_name"), span(t, "Smith", "last_name")])
    assert as_tuples(c) == [("Jason", "PERSON"), ("Smith", "PERSON")]


def test_city_next_to_street_joins_the_address():
    t = "Address: 139 Lombard St, San Jacinto, CA."
    c = convert(t, [span(t, "139 Lombard St", "street_address"),
                    span(t, "San Jacinto", "city"), span(t, "CA", "state")])
    assert as_tuples(c) == [("139 Lombard St, San Jacinto, CA", "ADDRESS")]


def test_lone_city_is_not_sensitive():
    t = "Local ordinances in Seaford apply."
    c = convert(t, [span(t, "Seaford", "city")])
    assert c.spans == []


def test_dates_are_not_sensitive_but_dob_is():
    t = "Born 1987-05-22, meeting on 2024-01-03."
    c = convert(t, [span(t, "1987-05-22", "date_of_birth"), span(t, "2024-01-03", "date")])
    assert as_tuples(c) == [("1987-05-22", "DOB")]


def test_ids_become_other_id_and_urls_are_ignored():
    t = "SSN 236-48-791, see https://example.com"
    c = convert(t, [span(t, "236-48-791", "ssn"), span(t, "https://example.com", "url")])
    assert as_tuples(c) == [("236-48-791", "OTHER_ID")]
    assert [(t[s.start:s.end]) for s in c.ignore] == ["https://example.com"]


def test_unknown_label_fails_loudly():
    t = "hello"
    with pytest.raises(UnknownLabelError):
        convert(t, [{"start": 0, "end": 5, "text": "hello", "label": "brand_new_label"}])


def test_all_55_nemotron_labels_are_mapped():
    assert len(KNOWN) == 55
