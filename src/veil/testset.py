"""The hand-checked test set: file format, draft parser and validator (decisions D-004, D-010).

Drafts are written with inline tags, ⟦LABEL|value⟧, and turned into plain text plus spans here.
The saved file is JSON Lines: one document per line.
"""

import ipaddress
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from veil.labels import LABEL_NAMES
from veil.rules.checksums import digits_only, luhn_valid, verhoeff_valid
from veil.spans import Span

KINDS: tuple[str, ...] = ("resume", "bank_email", "support_email", "chat", "code", "mixed")

# ⟦LABEL|value⟧ : the label is capital letters/underscores, the value is anything except the brackets.
TAG = re.compile(r"⟦([A-Z_]+)\|([^⟦⟧]*)⟧")
# A draft file: each document starts with a header line "### <id> <kind>".
HEADER = re.compile(r"^### (\S+) (\S+)\s*$", re.MULTILINE)


@dataclass
class Doc:
    id: str
    kind: str
    text: str
    spans: list[Span] = field(default_factory=list)


class InvalidTestSet(ValueError):
    pass


# ---------- drafts (tagged text) ----------

def parse_tagged(tagged: str) -> tuple[str, list[Span]]:
    """'Hi ⟦PERSON|Ravi⟧!' -> ('Hi Ravi!', [Span(3, 7, 'PERSON')])."""
    parts: list[str] = []
    spans: list[Span] = []
    length = 0          # length of the plain text built so far
    pos = 0             # where we are in the tagged text
    for m in TAG.finditer(tagged):
        before = tagged[pos:m.start()]
        parts.append(before)
        length += len(before)
        label, value = m.group(1), m.group(2)
        spans.append(Span(length, length + len(value), label))
        parts.append(value)
        length += len(value)
        pos = m.end()
    parts.append(tagged[pos:])
    text = "".join(parts)
    if "⟦" in text or "⟧" in text:
        raise InvalidTestSet(f"broken tag (unmatched ⟦ or ⟧, or no '|') near: {text[max(0, text.find('⟦') - 20):][:60]!r}")
    return text, spans


def to_tagged(doc: Doc) -> str:
    """The reverse of parse_tagged: put the tags back into the text."""
    out, pos = [], 0
    for s in sorted(doc.spans, key=lambda s: s.start):
        out.append(doc.text[pos:s.start])
        out.append(f"⟦{s.label}|{doc.text[s.start:s.end]}⟧")
        pos = s.end
    out.append(doc.text[pos:])
    return "".join(out)


def parse_drafts(source: str) -> list[Doc]:
    """Split a draft file into documents. Text before the first header is a comment and is skipped."""
    headers = list(HEADER.finditer(source))
    if not headers:
        raise InvalidTestSet("no '### <id> <kind>' header found")
    docs = []
    for i, h in enumerate(headers):
        end = headers[i + 1].start() if i + 1 < len(headers) else len(source)
        body = source[h.end():end].strip("\n")
        text, spans = parse_tagged(body)
        docs.append(Doc(id=h.group(1), kind=h.group(2), text=text, spans=spans))
    return docs


# ---------- validation ----------

PAN_FORMAT = re.compile(r"[A-Z]{3}[ABCFGHJLPT][A-Z]\d{4}[A-Z]")
EMAIL_FORMAT = re.compile(r"[^@\s]+@[^@\s]+\.[A-Za-z]{2,}")
UPI_FORMAT = re.compile(r"[^@\s]+@[A-Za-z][A-Za-z0-9]*")


def _format_problem(label: str, value: str) -> str | None:
    """Fixed-format labels must look like the real thing. Returns a reason, or None if fine."""
    digits = digits_only(value)
    if label == "AADHAAR":
        if len(digits) != 12 or digits[0] in "01" or not verhoeff_valid(digits):
            return "Aadhaar must be 12 digits, start with 2-9 and pass Verhoeff"
    elif label == "CARD_NUMBER":
        if not (13 <= len(digits) <= 19) or not luhn_valid(digits):
            return "card number must be 13-19 digits and pass Luhn"
    elif label == "PAN":
        if not PAN_FORMAT.fullmatch(value):
            return "PAN must be 5 letters (4th one a holder type), 4 digits, 1 letter"
    elif label == "EMAIL":
        if not EMAIL_FORMAT.fullmatch(value):
            return "not an email address"
    elif label == "UPI_ID":
        if not UPI_FORMAT.fullmatch(value):
            return "UPI ID must be name@handle (no dot after @)"
    elif label == "IP_ADDRESS":
        try:
            ipaddress.ip_address(value)
        except ValueError:
            return "not a valid IP address"
    elif label == "PHONE":
        if not (7 <= len(digits) <= 15):
            return "phone number must have 7-15 digits"
    return None


def validate(doc: Doc) -> list[str]:
    """Every problem with one document, as readable messages. An empty list means it's fine."""
    problems = []
    if not doc.id:
        problems.append("missing id")
    if doc.kind not in KINDS:
        problems.append(f"kind {doc.kind!r} is not one of {KINDS}")
    n = len(doc.text)
    prev = None
    for s in sorted(doc.spans, key=lambda s: (s.start, s.end)):
        where = f"span {s.start}-{s.end} {s.label}"
        if s.label not in LABEL_NAMES:
            problems.append(f"{where}: unknown label")
        if not (0 <= s.start < s.end <= n):
            problems.append(f"{where}: outside the text (length {n})")
            continue
        value = doc.text[s.start:s.end]
        where += f" {value!r}"
        if value != value.strip() or value[0] in "\"'`" or value[-1] in "\"'`":
            problems.append(f"{where}: has spaces or quotes at the edge")
        reason = _format_problem(s.label, value)
        if reason:
            problems.append(f"{where}: {reason}")
        if prev and s.start < prev.end:
            problems.append(f"{where}: overlaps the span before it")
        prev = s
    return [f"[{doc.id}] {p}" for p in problems]


def validate_all(docs: list[Doc]) -> list[str]:
    problems = []
    seen: set[str] = set()
    for d in docs:
        if d.id in seen:
            problems.append(f"[{d.id}] duplicate id")
        seen.add(d.id)
        problems.extend(validate(d))
    return problems


# ---------- JSON Lines file ----------

def to_json(doc: Doc) -> str:
    spans = [{"start": s.start, "end": s.end, "label": s.label, "text": doc.text[s.start:s.end]}
             for s in sorted(doc.spans, key=lambda s: s.start)]
    return json.dumps({"id": doc.id, "kind": doc.kind, "text": doc.text, "spans": spans}, ensure_ascii=False)


def from_json(line: str) -> Doc:
    d = json.loads(line)
    doc = Doc(d["id"], d["kind"], d["text"], [Span(s["start"], s["end"], s["label"]) for s in d["spans"]])
    for s, raw in zip(doc.spans, d["spans"]):
        if doc.text[s.start:s.end] != raw["text"]:
            raise InvalidTestSet(f"[{doc.id}] span {s.start}-{s.end} says {raw['text']!r} "
                               f"but the text there is {doc.text[s.start:s.end]!r}")
    return doc


def save(docs: list[Doc], path: Path) -> None:
    problems = validate_all(docs)
    if problems:
        raise InvalidTestSet("refusing to save, problems found:\n" + "\n".join(problems))
    # Write to a temporary file first, then swap it in: if the program dies halfway,
    # the old file is still whole.
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(to_json(d) + "\n" for d in docs), encoding="utf-8")
    os.replace(tmp, path)


def load(path: Path) -> list[Doc]:
    docs = [from_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    problems = validate_all(docs)
    if problems:
        raise InvalidTestSet(f"{path} has problems:\n" + "\n".join(problems))
    return docs
