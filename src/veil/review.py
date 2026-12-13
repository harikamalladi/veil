"""Logic for the test-set review tool (scripts/review.py).

Kept separate from the keyboard and screen code so every editing command can be tested.
"""

from veil.labels import LABEL_NAMES
from veil.spans import Span
from veil.testset import Doc

HELP = """commands:
  a              accept this document (saved straight away)
  d 3            delete mark 3
  l 3 ORG        change mark 3's label to ORG
  x 3 Mrs. Iyer  make mark 3 cover different text (the new text must overlap the old mark)
  + PERSON Ravi  mark every unmarked "Ravi" in the document as PERSON
  r              reset this document to the draft (undo all your edits)
  n some note    save a note for Claude about this document
  s              skip for now (it comes back next time)
  q              quit (everything accepted so far is saved)
  ?              show this help"""

# One colour per group of labels, so the screen isn't a rainbow.
_COLOR = {
    "PERSON": "33", "ORG": "33", "ADDRESS": "33",                       # people and places: yellow
    "PHONE": "36", "EMAIL": "36", "IP_ADDRESS": "36",                   # contact and network: cyan
    "DOB": "35", "AADHAAR": "35", "PAN": "35", "PASSPORT": "35",         # identity: magenta
    "BANK_ACCOUNT": "32", "CARD_NUMBER": "32", "UPI_ID": "32",          # money: green
    "API_KEY": "31", "PASSWORD": "31",                                   # secrets: red
    "OTHER_ID": "34",                                                    # other IDs: blue
}


class CommandError(ValueError):
    pass


def marks(doc: Doc) -> list[Span]:
    """The document's spans in reading order. Mark numbers shown on screen are positions in this list, from 1."""
    return sorted(doc.spans, key=lambda s: (s.start, s.end))


def _paint(text: str, label: str, color: bool) -> str:
    return f"\033[1;{_COLOR.get(label, '37')}m{text}\033[0m" if color else text


def render(doc: Doc, color: bool = True) -> str:
    """The document text with every mark highlighted and followed by its number, e.g. Ravi[1]."""
    out, pos = [], 0
    for i, s in enumerate(marks(doc), start=1):
        out.append(doc.text[pos:s.start])
        out.append(_paint(doc.text[s.start:s.end], s.label, color))
        out.append(f"\033[2m[{i}]\033[0m" if color else f"[{i}]")
        pos = s.end
    out.append(doc.text[pos:])
    return "".join(out)


def mark_list(doc: Doc, color: bool = True) -> str:
    rows = [f"  {i:>2}  {_paint(s.label.ljust(13), s.label, color)} {doc.text[s.start:s.end]!r}"
            for i, s in enumerate(marks(doc), start=1)]
    return "\n".join(rows) if rows else "  (no marks: nothing sensitive in this document)"


# ---------- editing ----------

def _label(name: str) -> str:
    label = name.upper()
    if label not in LABEL_NAMES:
        raise CommandError(f"unknown label {name!r}. Labels: {', '.join(LABEL_NAMES)}")
    return label


def _pick(doc: Doc, token: str) -> int:
    """Mark number as typed (from 1) -> index into marks(doc)."""
    if not token.isdigit() or not (1 <= int(token) <= len(doc.spans)):
        raise CommandError(f"{token!r} is not a mark number (this document has marks 1-{len(doc.spans)})")
    return int(token) - 1


def _overlaps(a: Span, b: Span) -> bool:
    return a.start < b.end and b.start < a.end


def _occurrences(text: str, needle: str) -> list[int]:
    """Start positions of `needle` that are whole words: 'Ravi' is not found inside 'Ravindra'."""
    found, i = [], text.find(needle)
    while i != -1:
        end = i + len(needle)
        cut_before = i > 0 and needle[0].isalnum() and text[i - 1].isalnum()
        cut_after = end < len(text) and needle[-1].isalnum() and text[end].isalnum()
        if not (cut_before or cut_after):
            found.append(i)
        i = text.find(needle, i + 1)
    return found


def _show(doc: Doc, s: Span) -> str:
    return f"{s.label} {doc.text[s.start:s.end]!r}"


def edit(doc: Doc, line: str) -> tuple[Doc, str]:
    """Apply one editing command (d, l, x or +). Returns the changed document and a short message.

    The original document is never changed; a bad command raises CommandError and changes nothing.
    """
    cmd, _, rest = line.strip().partition(" ")
    rest = rest.strip()
    spans = marks(doc)

    if cmd == "d":
        i = _pick(doc, rest)
        gone = spans.pop(i)
        return Doc(doc.id, doc.kind, doc.text, spans), f"deleted {i + 1}: {_show(doc, gone)}"

    if cmd == "l":
        num, _, name = rest.partition(" ")
        i = _pick(doc, num)
        old = spans[i]
        spans[i] = Span(old.start, old.end, _label(name.strip()))
        return Doc(doc.id, doc.kind, doc.text, spans), f"mark {i + 1} is now {_show(doc, spans[i])}"

    if cmd == "x":
        num, _, new_text = rest.partition(" ")
        i = _pick(doc, num)
        if not new_text:
            raise CommandError("say which text the mark should cover, e.g.  x 3 Mrs. Iyer")
        old = spans[i]
        hits = [Span(p, p + len(new_text), old.label) for p in _occurrences(doc.text, new_text)]
        hits = [h for h in hits if _overlaps(h, old)]
        if not hits:
            raise CommandError(f"{new_text!r} does not overlap mark {i + 1} ({_show(doc, old)})")
        new = hits[0]
        others = spans[:i] + spans[i + 1:]
        if any(_overlaps(new, o) for o in others):
            raise CommandError(f"{new_text!r} would overlap another mark; delete that one first")
        return Doc(doc.id, doc.kind, doc.text, others + [new]), f"mark {i + 1} now covers {_show(doc, new)}"

    if cmd == "+":
        name, _, value = rest.partition(" ")
        label = _label(name)
        if not value:
            raise CommandError("say what to mark, e.g.  + PERSON Ravi")
        found = [Span(p, p + len(value), label) for p in _occurrences(doc.text, value)]
        if not found:
            raise CommandError(f"{value!r} is not in the document (as a whole word, exact capitals)")
        new = [f for f in found if not any(_overlaps(f, s) for s in spans)]
        if not new:
            raise CommandError(f"every {value!r} is already inside a mark")
        return Doc(doc.id, doc.kind, doc.text, spans + new), f"added {len(new)} × {label} {value!r}"

    raise CommandError(f"unknown command {cmd!r}. Type ? for help.")
