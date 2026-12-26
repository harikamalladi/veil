"""Masking and restoring (Day 3 steps 1-2, decisions D-011 and D-018).

mask:    "Hi, I'm Ravi Kumar, card 4111 1111 1111 1111"
      -> "Hi, I'm Person_1, card 4385 2091 7730 6412"    (sent to the LLM)
restore: the LLM's reply with stand-ins -> the same reply with the real values back.

Rules:
  - The same real value always gets the same stand-in, across every message of a conversation.
    Messages are masked in order and stand-ins are numbered by first appearance, so as long as the
    client resends the conversation (as OpenAI-style clients do), Person_1 stays Person_1 without
    the gateway storing anything.
  - Name-like values get a readable stand-in (Person_1, Org_1, ...). Number-like values get a fake
    with the same shape (length, spaces, dashes), so the LLM can still treat it as that kind of number.
    Cards and Aadhaar fakes pass their checksums. Fakes are made from a fixed seed per (label, number),
    not from the real digits. One exception (D-021): card and bank-account fakes keep the real LAST 4
    digits, so "card ending in 5100" in a reply is right; the last 4 alone are not treated as sensitive.
  - Every label has a switch (D-011). A switched-off label is still detected but left as it is.
"""

import ipaddress
import os
import random
import re
import string
from dataclasses import dataclass, field

from veil.labels import LABEL_NAMES
from veil.rules.checksums import luhn_valid, verhoeff_check_digit
from veil.spans import Span

# Name-like labels: readable stand-ins "<Prefix>_<n>".
WORD_PREFIX = {"PERSON": "Person", "ORG": "Org", "ADDRESS": "Address", "DOB": "DOB",
               "API_KEY": "API_KEY", "PASSWORD": "PASSWORD", "OTHER_ID": "ID"}


# ---------- settings (D-011) ----------

@dataclass
class MaskSettings:
    """Which labels are masked. All on by default."""
    masked: frozenset[str] = frozenset(LABEL_NAMES)

    @classmethod
    def from_env(cls, var: str = "VEIL_DONT_MASK") -> "MaskSettings":
        """VEIL_DONT_MASK=ORG,DOB switches those labels off. An unknown name is an error, never ignored."""
        raw = os.environ.get(var, "")
        off = {x.strip().upper() for x in raw.split(",") if x.strip()}
        unknown = off - set(LABEL_NAMES)
        if unknown:
            raise ValueError(f"{var} names unknown labels {sorted(unknown)}; known labels: {', '.join(LABEL_NAMES)}")
        return cls(masked=frozenset(LABEL_NAMES) - off)

    @property
    def unmasked(self) -> list[str]:
        return [lab for lab in LABEL_NAMES if lab not in self.masked]


# ---------- stand-ins ----------

def _same_shape(real: str, rng: random.Random, keep: set[int] = frozenset()) -> str:
    """Replace every digit with a random digit and every letter with a random letter of the same case.
    Spaces, dashes, + and other characters stay, as do positions listed in `keep`."""
    out = []
    for i, ch in enumerate(real):
        if i in keep:
            out.append(ch)
        elif ch.isdigit():
            out.append(rng.choice(string.digits))
        elif ch.isalpha() and ch.isascii():
            out.append(rng.choice(string.ascii_uppercase if ch.isupper() else string.ascii_lowercase))
        else:
            out.append(ch)
    return "".join(out)


def _set_digits(shape: str, digits: str) -> str:
    """Write `digits` into the digit positions of `shape`, keeping its separators."""
    it = iter(digits)
    return "".join(next(it) if ch.isdigit() else ch for ch in shape)


def _digit_positions(s: str) -> list[int]:
    return [i for i, ch in enumerate(s) if ch.isdigit()]


LOOKS_LIKE_A_NUMBER = re.compile(r"[A-Za-z0-9 ()+./_-]+")
SHAPE_MIN_LEN = 6      # shorter number-like values get a readable stand-in instead of a same-shape fake (D-026)


def make_stand_in(label: str, n: int, real: str) -> str:
    """The n-th stand-in (1, 2, ...) for a value of this label. Depends only on (label, n, shape of real)."""
    rng = random.Random(f"veil-{label}-{n}")
    if label in WORD_PREFIX:
        return f"{WORD_PREFIX[label]}_{n}"
    if label not in ("EMAIL", "UPI_ID", "IP_ADDRESS") and (
            sum(c.isalnum() for c in real) < SHAPE_MIN_LEN or not LOOKS_LIKE_A_NUMBER.fullmatch(real)):
        # e.g. PAN_1. A 2-digit fake could match any number in a reply, and a value that runs over a line break
        # or holds odd symbols is not one number, so copying its shape makes no sense.
        return f"{label}_{n}"
    if label == "EMAIL":
        return f"email{n}@example.com"                  # example.com is reserved for examples: it belongs to no one
    if label == "UPI_ID":
        return f"upi{n}@okexample"
    if label == "IP_ADDRESS":
        try:
            if ipaddress.ip_address(real).version == 6:
                return f"2001:db8::{n:x}"               # 2001:db8::/32 is reserved for documentation
        except ValueError:
            pass
        block = ["192.0.2", "198.51.100", "203.0.113"][(n - 1) // 254 % 3]   # documentation ranges
        return f"{block}.{(n - 1) % 254 + 1}"
    if label == "CARD_NUMBER":
        digits = [real[i] for i in _digit_positions(real)]
        if len(digits) >= 9:
            # keep the network digit (first) and the real last 4; random in between; then fix one middle digit
            # so the whole number passes Luhn (any one digit can be chosen to make the Luhn sum work)
            fake = [digits[0]] + [rng.choice(string.digits) for _ in digits[1:-4]] + digits[-4:]
            fix = len(fake) - 5
            for d in string.digits:
                fake[fix] = d
                if luhn_valid("".join(fake)):
                    break
            return _set_digits(real, "".join(fake))
    if label == "AADHAAR":
        pos = _digit_positions(real)
        if len(pos) == 12:
            body = rng.choice("23456789") + "".join(rng.choice(string.digits) for _ in range(10))
            return _set_digits(real, body + verhoeff_check_digit(body))
    if label == "PHONE":
        keep = set()
        m = re.match(r"\s*(\+\d{1,3}|00\d{1,3}|0)", real)   # keep the country code or trunk 0
        if m:
            keep |= set(range(m.end()))
        nxt = next((i for i in _digit_positions(real) if i not in keep), None)
        if nxt is not None:
            keep.add(nxt)                                      # keep the first digit (e.g. 9 for an Indian mobile)
        return _same_shape(real, rng, keep)
    if label == "PAN" and len(real) == 10:
        return _same_shape(real, rng, keep={3})                # the 4th letter says the holder type (P = person)
    if label == "BANK_ACCOUNT":
        keep = set(_digit_positions(real)[-4:])                # the real last 4 digits (D-021)
        if re.match(r"[A-Z]{2}\d{2}", real):
            keep |= {0, 1}                                     # IBAN: keep the country code
        return _same_shape(real, rng, keep=keep)
    return _same_shape(real, rng)                              # passports, account numbers, anything else


# ---------- masking ----------

@dataclass
class Mapping:
    """What one request replaced: stand-in -> real value, and real value -> stand-in."""
    to_real: dict[str, str] = field(default_factory=dict)
    to_stand_in: dict[str, str] = field(default_factory=dict)
    labels: dict[str, str] = field(default_factory=dict)       # stand-in -> label
    counts: dict[str, int] = field(default_factory=dict)       # label -> how many stand-ins so far

    def stand_in_for(self, label: str, real: str) -> str:
        if real in self.to_stand_in:
            return self.to_stand_in[real]
        n = self.counts.get(label, 0)
        while True:
            n += 1
            s = make_stand_in(label, n, real)
            # Skip a fake that equals the real value or another stand-in. Deliberately NOT skipped: a stand-in
            # that a user typed literally (e.g. "Person_1"), because skipping would shift the numbering of
            # earlier messages and break consistency across turns (D-018).
            if s != real and s not in self.to_real:
                break
        self.counts[label] = n
        self.to_real[s], self.to_stand_in[real], self.labels[s] = real, s, label
        return s


def apply(text: str, spans: list[Span], mapping: Mapping, settings: MaskSettings) -> str:
    """Replace the masked spans of one text, working from the end so earlier positions stay valid."""
    out = text
    for s in sorted(spans, key=lambda s: s.start, reverse=True):
        if s.label not in settings.masked:
            continue
        real = text[s.start:s.end]
        out = out[:s.start] + mapping.stand_in_for(s.label, real) + out[s.end:]
    return out


def _is_word(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def whole_words(text: str, spans: list[Span], settings: MaskSettings) -> list[Span]:
    """Stretch every span to whole words, and merge spans that then touch or overlap (D-026).

    The model sometimes marks only part of a word. Replacing just that part would leak the rest and glue the
    stand-in into the word ("AULAKH" -> "APerson_1KH"), where the restorer rightly refuses to touch it."""
    out: list[Span] = []
    wide = []
    for s in spans:
        if s.label not in settings.masked or s.end <= s.start:
            continue
        start, end = s.start, s.end
        # Trim edges that are not part of a value: spaces always; punctuation too for number-like labels, except
        # "+" and "(" in front or ")" behind. (A password may really end in "$", so names and secrets keep theirs.)
        shape = s.label not in WORD_PREFIX
        while start < end and (text[start].isspace() or shape and not _is_word(text[start]) and text[start] not in "+("):
            start += 1
        while end > start and (text[end - 1].isspace() or shape and not _is_word(text[end - 1]) and text[end - 1] != ")"):
            end -= 1
        if not any(ch.isalnum() for ch in text[start:end]):      # e.g. "=====": nothing to hide
            continue
        while start > 0 and _is_word(text[start - 1]):
            start -= 1
        while end < len(text) and _is_word(text[end]):
            end += 1
        wide.append((start, end, s.label, s.end - s.start))
    size = 0
    for start, end, label, n in sorted(wide):
        if out and start <= out[-1].end:                # touching counts: two stand-ins must never run together
            if n > size:                                # the longer original span names the merged one
                out[-1].label, size = label, n
            out[-1].end = max(out[-1].end, end)
        else:
            out.append(Span(start, end, label))
            size = n
    return out


SWEEP_MIN_LEN = 4      # shorter values (PINs like "902") are not swept: they would hit amounts and other numbers


def add_repeats(texts: list[str], spans: list[list[Span]], settings: MaskSettings) -> list[list[Span]]:
    """A value detected anywhere is hidden everywhere: add spans for its other whole-word occurrences
    that the detector missed (e.g. a name tagged in a letter but not in its signature line)."""
    known: dict[str, str] = {}
    for t, sp in zip(texts, spans):
        for s in sp:
            v = t[s.start:s.end]
            if s.label in settings.masked and len(v) >= SWEEP_MIN_LEN:
                known.setdefault(v, s.label)
    if not known:
        return spans
    pattern = re.compile(r"(?<![\w@.-])(?:" + "|".join(re.escape(v) for v in sorted(known, key=len, reverse=True))
                         + r")(?![\w@-]|\.\w)")     # not part of a longer word, email or number (9021 in 9021.50)
    out = []
    for t, sp in zip(texts, spans):
        extra = [Span(m.start(), m.end(), known[m.group(0)]) for m in pattern.finditer(t)
                 if all(m.end() <= s.start or m.start() >= s.end for s in sp)]
        out.append(sorted(sp + extra, key=lambda s: s.start))
    return out


def mask_texts(texts: list[str], spans: list[list[Span]], settings: MaskSettings) -> tuple[list[str], Mapping]:
    """Mask several texts (the messages of one conversation, in order) with one shared mapping."""
    spans = [whole_words(t, sp, settings) for t, sp in zip(texts, spans)]
    spans = add_repeats(texts, spans, settings)
    mapping = Mapping()
    # Number stand-ins by first appearance: go through the texts in order, spans left to right.
    for t, sp in zip(texts, spans):
        for s in sorted(sp, key=lambda s: s.start):
            if s.label in settings.masked:
                mapping.stand_in_for(s.label, t[s.start:s.end])
    return [apply(t, sp, mapping, settings) for t, sp in zip(texts, spans)], mapping


def restore_exact(text: str, mapping: Mapping) -> str:
    """Put real values back where stand-ins appear exactly as sent. (Day 3 step 2 adds tolerant matching.)"""
    if not mapping.to_real:
        return text
    # Longest first, so Person_10 is never read as Person_1 followed by "0".
    keys = sorted(mapping.to_real, key=len, reverse=True)
    # Not inside a longer word or number: "Person_1" must not match inside "Person_12".
    pattern = re.compile(r"(?<![A-Za-z0-9_])(?:" + "|".join(re.escape(k) for k in keys) + r")(?![A-Za-z0-9_])")
    return pattern.sub(lambda m: mapping.to_real[m.group(0)], text)


# ---------- restoring (Day 3 step 2, D-019) ----------

_EDGE_BEFORE = r"(?<![A-Za-z0-9])"
_EDGE_AFTER = r"(?![A-Za-z0-9])"


def _word_pattern(stand_in: str) -> str:
    """Person_12 also matches person_12, PERSON 12, Person-12, Person12 and Markdown's escaped Person\\_12.
    The number must match exactly: Person_1 never matches inside Person_12."""
    prefix, n = stand_in.rsplit("_", 1)
    sep = r"(?:\\?_|[ \-])?"
    parts = [re.escape(p) for p in prefix.split("_")]
    return "(?i:" + sep.join(parts) + sep + re.escape(n) + r")(?!\d)"


def _number_pattern(stand_in: str, label: str) -> str:
    """The fake's letters and digits in order, with any (or no) separators between them: "(597) 671-5500"
    also matches 5976715500. Brackets or signs around the fake belong to the value, so they are matched too."""
    first = next(i for i, c in enumerate(stand_in) if c.isalnum())
    last = max(i for i, c in enumerate(stand_in) if c.isalnum())
    lead, core, tail = stand_in[:first], stand_in[first:last + 1], stand_in[last + 1:]
    own = {c for c in core if not c.isalnum()}                         # e.g. "/" in VL/2021/44910
    run = max((len(r) for r in re.findall(r"[^A-Za-z0-9]+", core)), default=1)    # ") " is two in a row
    sep = "[" + re.escape("".join(sorted(own | {" ", "-", "."}))) + "]{0," + str(run) + "}"

    def optional(s: str) -> str:
        return "(?:" + re.escape(s) + ")?" if s else ""
    chars = [c for c in core if c.isalnum()]
    m = re.match(r"\s*(\+\d{1,3}|00\d{1,3}|0)", stand_in) if label == "PHONE" else None
    n = sum(c.isalnum() for c in m.group(1)) if m else 0
    # The reply may drop the country code, so it is optional, but only if a full phone number (7+) remains:
    # otherwise the last digits of an odd value like 00301 would match any "01" in the reply.
    if m and len(chars) - n >= 7:
        return (optional(lead) + "(?:" + sep.join(map(re.escape, chars[:n])) + sep + ")?"
                + sep.join(map(re.escape, chars[n:])) + optional(tail))
    return optional(lead) + "(?i:" + sep.join(map(re.escape, chars)) + ")" + optional(tail)


def _pattern_for(stand_in: str, label: str) -> str:
    if label in WORD_PREFIX or re.fullmatch(re.escape(label) + r"_\d+", stand_in):
        return _word_pattern(stand_in)
    if label in ("EMAIL", "UPI_ID", "IP_ADDRESS"):
        return "(?i:" + re.escape(stand_in) + ")"
    return _number_pattern(stand_in, label)


# Anything that looks like a stand-in, to spot ones the LLM invented or mangled beyond recognition.
_LOOKS_LIKE_STAND_IN = re.compile(
    r"(?i)" + _EDGE_BEFORE + r"(?:" + "|".join(re.escape(p).replace("_", "[_ ]?") for p in sorted({*WORD_PREFIX.values(), *LABEL_NAMES} - {"EMAIL", "UPI_ID", "IP_ADDRESS"}, key=len, reverse=True))
    + r")\\?[_ ]?\d+" + _EDGE_AFTER + r"|\bemail\d+@example\.com\b|\bupi\d+@okexample\b")

_BLANK = "\x00"      # stands where a value was restored, when looking for leftover stand-ins


@dataclass
class RestoreReport:
    restored: int = 0                     # stand-ins put back
    unknown: list[str] = field(default_factory=list)   # stand-in-like text with no real value behind it


def _restore_pattern(mapping: Mapping) -> tuple[re.Pattern, list[str]]:
    """One combined pattern for all of this request's stand-ins (longest first), and the stand-in per group."""
    keys = sorted(mapping.to_real, key=len, reverse=True)
    alts = [f"(?P<g{i}>{_pattern_for(k, mapping.labels[k])})" for i, k in enumerate(keys)]
    return re.compile(_EDGE_BEFORE + "(?:" + "|".join(alts) + ")" + _EDGE_AFTER), keys


def restore(text: str, mapping: Mapping) -> tuple[str, RestoreReport]:
    """Put the real values back, tolerating the small changes LLMs make to stand-ins.

    One pass with one combined pattern, so a restored value is never itself scanned again.
    Stand-in-like text that matches nothing (e.g. 'Person_7' when only 3 people exist) is left as it is
    and listed in the report, never silently guessed."""
    report = RestoreReport()
    scan = text                                 # what the LLM itself wrote, with the restored places blanked out
    if mapping.to_real:
        pattern, keys = _restore_pattern(mapping)

        def put_back(m: re.Match) -> str:
            report.restored += 1
            return mapping.to_real[keys[int(m.lastgroup[1:])]]
        scan = pattern.sub(_BLANK, text)
        text = pattern.sub(put_back, text)
    # Never look at restored text: "Aadhaar 3588 ..." would match, and part of a real value would be reported.
    report.unknown = [m.group(0) for m in _LOOKS_LIKE_STAND_IN.finditer(scan)]
    return text, report


def split_stand_ins(text: str, mapping: Mapping) -> list[str | list[str]]:
    """The text as parts, for showing both versions side by side: plain text, or [stand-in as written, real value].
    Finds exactly what restore() puts back (tested)."""
    if not mapping.to_real:
        return [text] if text else []
    pattern, keys = _restore_pattern(mapping)
    parts, pos = [], 0
    for m in pattern.finditer(text):
        if m.start() > pos:
            parts.append(text[pos:m.start()])
        parts.append([m.group(0), mapping.to_real[keys[int(m.lastgroup[1:])]]])
        pos = m.end()
    if pos < len(text):
        parts.append(text[pos:])
    return parts


# ---------- restoring a streamed reply (Day 3 step 4, D-022) ----------

class StreamRestorer:
    """Restores a reply that arrives in pieces, where a stand-in can be split across pieces ("Pers" + "on_12").

    It holds back the last `hold` characters of what has arrived: longer than any written form of any stand-in
    in this request, so a stand-in can never be cut in two. Everything before that is restored and sent on.
    A match that crosses the cut moves the cut back to its start. The text just before the held part is kept
    as context, so the "not inside a longer word" checks see the same characters they would in the full text.
    feed() returns the text that is safe to send now; flush() returns the rest at the end.
    The output, joined, is exactly restore(full reply) (tested for every split point)."""

    CONTEXT = 1                        # characters of already-sent text the edge checks need to see

    def __init__(self, mapping: Mapping):
        self.mapping = mapping
        self.buf = ""                  # received but not yet sent
        self.ctx = ""                  # the last characters already sent (raw), for the edge checks
        self.scan: list[str] = []      # sent text with restored values blanked out, for report()
        self.restored = 0
        if mapping.to_real:
            self.pattern, self.keys = _restore_pattern(mapping)
            # worst case: a separator between every character, plus a country code or escape
            self.hold = 2 * max(len(k) for k in mapping.to_real) + 8
        else:
            self.pattern, self.hold = None, 0

    def feed(self, piece: str) -> str:
        self.buf += piece
        return self._release(final=False)

    def flush(self) -> str:
        return self._release(final=True)

    def report(self) -> RestoreReport:
        text = "".join(self.scan)
        return RestoreReport(self.restored, [m.group(0) for m in _LOOKS_LIKE_STAND_IN.finditer(text)])

    def _release(self, final: bool) -> str:
        if self.pattern is None:
            out, self.buf = self.buf, ""
            self.scan.append(out)
            return out
        cut = len(self.buf) if final else len(self.buf) - self.hold
        if cut <= 0:
            return ""
        text, base = self.ctx + self.buf, len(self.ctx)
        out, scan, pos = [], [], base
        for m in self.pattern.finditer(text, base):
            if m.start() >= base + cut:
                break
            if m.end() > base + cut:            # a stand-in crosses the cut: keep all of it for next time
                cut = m.start() - base
                break
            out.append(text[pos:m.start()])
            out.append(self.mapping.to_real[self.keys[int(m.lastgroup[1:])]])
            scan += [text[pos:m.start()], _BLANK]
            self.restored += 1
            pos = m.end()
        out.append(text[pos:base + cut])
        scan.append(text[pos:base + cut])
        released = text[base:base + cut]
        self.ctx = (self.ctx + released)[-self.CONTEXT:]
        self.buf = self.buf[cut:]
        self.scan += scan
        return "".join(out)
