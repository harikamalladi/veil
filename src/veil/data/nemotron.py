"""Convert nvidia/Nemotron-PII documents to Veil's label set (decisions D-006, D-007).

Every Nemotron label is listed in exactly one of four groups below. An unknown label raises an
error instead of being silently dropped, so a dataset update can never quietly change our data.
"""

import ast
import re
from dataclasses import dataclass, field

from veil.labels import LABEL_NAMES

# 1) Nemotron label -> our label.
TO_OURS: dict[str, str] = {
    "first_name": "PERSON",
    "last_name": "PERSON",
    "company_name": "ORG",
    "street_address": "ADDRESS",
    "postcode": "ADDRESS",
    "coordinate": "ADDRESS",
    "phone_number": "PHONE",
    "fax_number": "PHONE",
    "email": "EMAIL",
    "date_of_birth": "DOB",
    "account_number": "BANK_ACCOUNT",
    "credit_debit_card": "CARD_NUMBER",
    "ipv4": "IP_ADDRESS",
    "ipv6": "IP_ADDRESS",
    "api_key": "API_KEY",
    "password": "PASSWORD",
    "pin": "PASSWORD",
    "cvv": "PASSWORD",
    "ssn": "OTHER_ID",
    "national_id": "OTHER_ID",
    "tax_id": "OTHER_ID",
    "medical_record_number": "OTHER_ID",
    "health_plan_beneficiary_number": "OTHER_ID",
    "certificate_license_number": "OTHER_ID",
    "customer_id": "OTHER_ID",
    "employee_id": "OTHER_ID",
    "unique_id": "OTHER_ID",
    "biometric_identifier": "OTHER_ID",
    "device_identifier": "OTHER_ID",
    "vehicle_identifier": "OTHER_ID",
    "license_plate": "OTHER_ID",
    "user_name": "OTHER_ID",
    "mac_address": "OTHER_ID",
}

# 2) Address parts: part of an ADDRESS only when touching another address span, otherwise not sensitive.
ADDRESS_PARTS: frozenset[str] = frozenset({"city", "state", "county"})

# 3) Ignored: the model is taught neither "sensitive" nor "safe" for these characters.
IGNORE: frozenset[str] = frozenset({"url", "http_cookie"})

# 4) Not sensitive in Veil's scope (treated like normal text).
NOT_SENSITIVE: frozenset[str] = frozenset({
    "date", "time", "date_time", "occupation", "country", "education_level", "employment_status",
    "language", "gender", "age", "blood_type", "race_ethnicity", "religious_belief",
    "political_view", "sexuality", "bank_routing_number", "swift_bic",
})

KNOWN: frozenset[str] = frozenset(TO_OURS) | ADDRESS_PARTS | IGNORE | NOT_SENSITIVE

# Gaps allowed between two spans that get merged into one.
_PERSON_GAP = re.compile(r"^[ \t]{1,2}$")              # "Jason Smith"
_ADDRESS_GAP = re.compile(r"^[ \t]*[,\n]?[ \t]*$")     # "47 Main St, Springfield"


@dataclass
class Span:
    start: int
    end: int
    label: str


@dataclass
class Converted:
    text: str
    spans: list[Span] = field(default_factory=list)    # sensitive items, our labels
    ignore: list[Span] = field(default_factory=list)   # character ranges excluded from training loss


class UnknownLabelError(ValueError):
    pass


def parse_spans(raw: str) -> list[dict]:
    """Nemotron stores spans as a Python-literal string. literal_eval only reads values, never runs code."""
    return ast.literal_eval(raw)


def _merge(spans: list[Span], text: str, label: str, gap: re.Pattern) -> list[Span]:
    """Merge neighbouring spans of `label` whose in-between text matches `gap`."""
    out: list[Span] = []
    for s in spans:
        prev = out[-1] if out else None
        if (prev and prev.label == label and s.label == label
                and gap.match(text[prev.end:s.start])):
            prev.end = s.end
        else:
            out.append(Span(s.start, s.end, s.label))
    return out


def convert(text: str, raw_spans: list[dict]) -> Converted:
    unknown = {s["label"] for s in raw_spans} - KNOWN
    if unknown:
        raise UnknownLabelError(f"Nemotron labels not in our mapping: {sorted(unknown)}")

    keep: list[Span] = []
    ignore: list[Span] = []
    for s in sorted(raw_spans, key=lambda s: (s["start"], s["end"])):
        name = s["label"]
        if name in TO_OURS:
            keep.append(Span(s["start"], s["end"], TO_OURS[name]))
        elif name in ADDRESS_PARTS:
            keep.append(Span(s["start"], s["end"], "_ADDRESS_PART"))
        elif name in IGNORE:
            ignore.append(Span(s["start"], s["end"], "IGNORE"))
        # NOT_SENSITIVE: simply not kept.

    # Address parts touching a real address become one ADDRESS span; lone parts are dropped.
    as_address = [Span(s.start, s.end, "ADDRESS" if s.label == "_ADDRESS_PART" else s.label) for s in keep]
    merged = _merge(as_address, text, "ADDRESS", _ADDRESS_GAP)
    result: list[Span] = []
    for m in merged:
        if m.label == "ADDRESS":
            inside = [k for k in keep if m.start <= k.start and k.end <= m.end]
            if all(k.label == "_ADDRESS_PART" for k in inside):
                continue  # e.g. "Seaford" on its own: a place name, not an address
        result.append(m)

    result = _merge(result, text, "PERSON", _PERSON_GAP)

    for s in result:
        assert s.label in LABEL_NAMES, s.label
    return Converted(text=text, spans=result, ignore=ignore)


def overlaps(spans: list[Span]) -> int:
    """Number of spans that overlap the previous one (spans sorted by start)."""
    return sum(1 for a, b in zip(spans, spans[1:]) if b.start < a.end)
