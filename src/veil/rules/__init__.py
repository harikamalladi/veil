"""Rule-based detector: regex patterns + checksums + context words.

Covers the fixed-format types. Names, organisations and addresses have no fixed format,
so they are left to the model.

Usage:
    from veil.rules import detect
    detect("My PAN is ABCPE1234F")  ->  [Span(start=10, end=20, label='PAN')]
"""

import ipaddress
import re
from collections.abc import Callable, Iterator

from veil.rules.checksums import digits_only, luhn_valid, verhoeff_valid
from veil.spans import Span

# Lookarounds that stop a match from being a slice of a longer number, e.g. the last 12 digits
# of a 16-digit card. "(?<!\d)(?<!\d[ -])" = "not right after a digit, or a digit plus one separator".
_NO_DIGIT_BEFORE = r"(?<![\w])(?<!\d[ -])"
_NO_DIGIT_AFTER = r"(?![ -]?\d)(?!\w)"


def _context_before(text: str, start: int, words: re.Pattern, window: int = 40) -> bool:
    """True if one of `words` appears in the `window` characters before `start`."""
    return bool(words.search(text[max(0, start - window):start]))


# ---------- patterns ----------

EMAIL = re.compile(r"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")

# UPI ID: name@handle, where the handle has no dot (unlike an email domain).
UPI = re.compile(r"(?<![\w.+-])[A-Za-z0-9][A-Za-z0-9._-]{1,255}@[A-Za-z][A-Za-z0-9]{1,63}(?![\w.@-])")
UPI_HANDLES = frozenset({
    "upi", "ybl", "ibl", "axl", "paytm", "apl", "okaxis", "okhdfcbank", "okicici", "oksbi", "icici",
    "sbi", "hdfcbank", "axisbank", "kotak", "barodampay", "aubank", "idfcbank", "indus", "yesbank",
    "pnb", "boi", "cnrb", "unionbankofindia", "freecharge", "jupiteraxis", "slice", "fbl", "waicici",
    "wahdfcbank", "waaxis", "wasbi", "postbank", "rbl", "federal", "dbs", "citi", "hsbc", "jio", "airtel",
})
UPI_CONTEXT = re.compile(r"\b(upi|vpa|gpay|google pay|phonepe|paytm|bhim)\b", re.I)

PAN = re.compile(r"\b[A-Z]{3}[ABCFGHJLPT][A-Z]\d{4}[A-Z]\b")

# Either neatly grouped "2345 6789 0124" / "2345-6789-0124" (same separator twice), or 12 plain digits.
AADHAAR = re.compile(_NO_DIGIT_BEFORE + r"[2-9]\d{3}(?:(?P<sep>[ -])\d{4}(?P=sep)\d{4}|\d{8})" + _NO_DIGIT_AFTER)
AADHAAR_CONTEXT = re.compile(r"(?i)\b(aadhaa?r|uidai|uid)\b")

CARD = re.compile(_NO_DIGIT_BEFORE + r"[2-8](?:[ -]?\d){12,18}" + _NO_DIGIT_AFTER)

# Indian mobile (+91 / 0 prefix optional), international "+CC ...", US "(555) 123-4567".
PHONE = re.compile(
    _NO_DIGIT_BEFORE + r"(?:"
    r"(?:\+91[ -]?|0)?[6-9]\d{4}[ -]?\d{5}"
    r"|\+\d{1,3}[ -]?\(?\d{1,4}\)?(?:[ -]?\d{2,4}){2,4}"
    r"|\(\d{3}\)[ -]?\d{3}-\d{4}"
    r"|\d{3}-\d{3}-\d{4}"
    r")" + _NO_DIGIT_AFTER
)

IPV4 = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.]|\.\d)")
IPV6 = re.compile(r"(?<![\w:])(?:[0-9A-Fa-f]{0,4}:){2,7}[0-9A-Fa-f]{0,4}(?![\w:])")

API_KEY = re.compile(
    r"\b(?:"
    r"sk-ant-[A-Za-z0-9_-]{20,}"               # Anthropic
    r"|sk-(?:proj-)?[A-Za-z0-9_-]{20,}"        # OpenAI
    r"|AIza[0-9A-Za-z_-]{30,45}"               # Google (real keys: 35 chars after AIza)
    r"|(?:AKIA|ASIA)[0-9A-Z]{16}"              # AWS access key ID
    r"|gh[pousr]_[A-Za-z0-9]{36,}"             # GitHub token
    r"|github_pat_[A-Za-z0-9_]{22,}"           # GitHub fine-grained token
    r"|xox[abprs]-[A-Za-z0-9-]{10,}"           # Slack
    r"|(?:sk|pk|rk)_(?:live|test)_[0-9A-Za-z]{16,}"  # Stripe
    r"|hf_[A-Za-z0-9]{30,}"                    # Hugging Face
    r"|eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"  # JWT
    r")(?![A-Za-z0-9_-])"   # must end where the token ends: never mask only part of a key
)
# "api_key = '...'", "SECRET_TOKEN: ..." -> label only the value (group "value").
API_KEY_ASSIGN = re.compile(
    r"(?i)\b[\w-]*(?:api[_-]?key|secret|token|access[_-]?key)[\w-]*[\"']?\s*[:=]\s*[\"']?"
    r"(?P<value>[A-Za-z0-9_\-/+=.]{16,})"
)

# "password: hunter2", "PIN is 4321", "OTP 556677" -> label only the value.
# After ":" or "=" any token counts. After "is"/nothing, the token must contain a digit or symbol,
# so "password must be changed" or "password is required" are not matched.
PASSWORD = re.compile(
    r"(?i)\b(?:password|passwd|pwd|passcode|pass phrase|passphrase)\b[\"']?\s*"
    r"(?:(?P<sep>[:=])\s*[\"']?(?P<value>[^\s\"',;]{4,64})"
    r"|(?<=\s)(?:is\s+)?[\"']?(?P<value2>(?=[^\s\"',;]*(?:\d|_|[^\s\w\"',;]))[^\s\"',;]{4,64}))"
)
_HAS_DIGIT_OR_SYMBOL = re.compile(r"[\d_]|[^\s\w]")
PIN_OTP = re.compile(r"(?i)\b(?:pin|otp|cvv|cvc|mpin|upi pin)\b\s*(?:is|:|=|-)?\s*(?P<value>\d{3,8})\b")

PASSPORT = re.compile(r"\b[A-Z][0-9]{7}\b|\b[A-Z]{2}[0-9]{7}\b")
PASSPORT_CONTEXT = re.compile(r"passport", re.I)

BANK_ACCOUNT = re.compile(_NO_DIGIT_BEFORE + r"\d{9,18}" + _NO_DIGIT_AFTER)
BANK_CONTEXT = re.compile(r"(?i)(\ba/c|\bacct\b|\baccount\b|\bsavings\b)")
ROUTING_CONTEXT = re.compile(r"(?i)\b(routing|aba|swift|ifsc|sort code)\b")

_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
DATE = re.compile(
    r"(?i)\b(?:"
    r"\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}"
    r"|\d{4}-\d{2}-\d{2}"
    r"|\d{1,2}(?:st|nd|rd|th)?\s+" + _MONTH + r",?\s+\d{4}"
    r"|" + _MONTH + r"\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}"
    r")\b"
)
DOB_CONTEXT = re.compile(r"(?i)\b(dob|d\.o\.b\.?|date of birth|birth ?date|born( on)?|birthday)\b")


# ---------- individual detectors ----------

def _emails(text: str) -> Iterator[Span]:
    for m in EMAIL.finditer(text):
        yield Span(m.start(), m.end(), "EMAIL")


def _upi(text: str) -> Iterator[Span]:
    for m in UPI.finditer(text):
        handle = m.group().rsplit("@", 1)[1].lower()
        if handle in UPI_HANDLES or _context_before(text, m.start(), UPI_CONTEXT):
            yield Span(m.start(), m.end(), "UPI_ID")


def _pan(text: str) -> Iterator[Span]:
    for m in PAN.finditer(text):
        yield Span(m.start(), m.end(), "PAN")


def _aadhaar(text: str) -> Iterator[Span]:
    for m in AADHAAR.finditer(text):
        grouped = m.group("sep") is not None
        if verhoeff_valid(m.group()) and (grouped or _context_before(text, m.start(), AADHAAR_CONTEXT)):
            yield Span(m.start(), m.end(), "AADHAAR")


def _cards(text: str) -> Iterator[Span]:
    for m in CARD.finditer(text):
        if 13 <= len(digits_only(m.group())) <= 19 and luhn_valid(m.group()):
            yield Span(m.start(), m.end(), "CARD_NUMBER")


def _phones(text: str) -> Iterator[Span]:
    for m in PHONE.finditer(text):
        if 8 <= len(digits_only(m.group())) <= 15:
            yield Span(m.start(), m.end(), "PHONE")


def _ips(text: str) -> Iterator[Span]:
    for pattern in (IPV4, IPV6):
        for m in pattern.finditer(text):
            try:
                ipaddress.ip_address(m.group())
            except ValueError:
                continue  # e.g. "999.1.1.1" or a time like "10:30:45"
            yield Span(m.start(), m.end(), "IP_ADDRESS")


def _api_keys(text: str) -> Iterator[Span]:
    for m in API_KEY.finditer(text):
        yield Span(m.start(), m.end(), "API_KEY")
    for m in API_KEY_ASSIGN.finditer(text):
        yield Span(m.start("value"), m.end("value"), "API_KEY")


def _passwords(text: str) -> Iterator[Span]:
    for m in PASSWORD.finditer(text):
        group = "value" if m.group("value") is not None else "value2"
        start, end = m.start(group), m.end(group)
        while end > start and text[end - 1] in ".*)":   # sentence full stop, markdown stars
            end -= 1
        value = text[start:end]
        if group == "value2" and not _HAS_DIGIT_OR_SYMBOL.search(value):
            continue  # e.g. "Password Notification**" -> "Notification" is just a word
        if len(value) >= 4:
            yield Span(start, end, "PASSWORD")
    for m in PIN_OTP.finditer(text):
        yield Span(m.start("value"), m.end("value"), "PASSWORD")


def _passports(text: str) -> Iterator[Span]:
    for m in PASSPORT.finditer(text):
        if _context_before(text, m.start(), PASSPORT_CONTEXT):
            yield Span(m.start(), m.end(), "PASSPORT")


def _bank_accounts(text: str) -> Iterator[Span]:
    for m in BANK_ACCOUNT.finditer(text):
        if (_context_before(text, m.start(), BANK_CONTEXT, window=30)
                and not _context_before(text, m.start(), ROUTING_CONTEXT, window=30)):
            yield Span(m.start(), m.end(), "BANK_ACCOUNT")


def _dobs(text: str) -> Iterator[Span]:
    for m in DATE.finditer(text):
        if _context_before(text, m.start(), DOB_CONTEXT, window=30):
            yield Span(m.start(), m.end(), "DOB")


# Order = priority when two rules match exactly the same characters
# (checksum-backed rules first, weak context-only rules last).
DETECTORS: tuple[Callable[[str], Iterator[Span]], ...] = (
    _api_keys, _aadhaar, _cards, _pan, _emails, _upi, _ips, _passports, _dobs, _passwords,
    _bank_accounts, _phones,
)


def resolve_overlaps(spans: list[tuple[int, Span]]) -> list[Span]:
    """Keep non-overlapping spans: longer wins; on equal length, higher priority (lower number) wins."""
    ordered = sorted(spans, key=lambda ps: (-(ps[1].end - ps[1].start), ps[0], ps[1].start))
    kept: list[Span] = []
    for _, s in ordered:
        if all(s.end <= k.start or s.start >= k.end for k in kept):
            kept.append(s)
    return sorted(kept, key=lambda s: s.start)


def detect(text: str) -> list[Span]:
    found = [(priority, span) for priority, fn in enumerate(DETECTORS) for span in fn(text)]
    return resolve_overlaps(found)
