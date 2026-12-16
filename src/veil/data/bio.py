"""Turn (text, character spans) into what the model trains on: tokens plus one BIO tag per token (D-015).

BIO: each token gets B-LABEL (the first token of an item), I-LABEL (a later token of the same item) or O (not sensitive).
Special tokens ([CLS], [SEP]) and ignored ranges get -100, which tells PyTorch "don't score this token".
Documents longer than the model's limit are cut into overlapping windows.
"""

from veil.labels import LABEL_NAMES
from veil.spans import Span

TAGS: list[str] = ["O"] + [f"{p}-{label}" for label in LABEL_NAMES for p in ("B", "I")]
TAG2ID: dict[str, int] = {t: i for i, t in enumerate(TAGS)}
IGNORE_ID = -100        # PyTorch's standard "skip this position" value

MAX_LEN = 256           # DeBERTa can read 512, but 256 (about 180 words) is plenty of context, uses less memory
                        # and trains about 50% faster on this Mac (D-016)
STRIDE = 64             # neighbouring windows share this many tokens, so no item is only ever seen cut off


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    """A token like '▁Krishnan' may report the space before it as part of its range. Drop that space."""
    while start < end and text[start].isspace():
        start += 1
    return start, end


def token_tags(text: str, offsets: list[tuple[int, int]], spans: list[Span],
               ignore: list[Span] = ()) -> list[int]:
    """One tag id per token.

    offsets[i] = (first char, char after last) of token i in `text`; (0, 0) means a special token.
    Rules:
      - a token touching an ignored range -> -100
      - a token containing the first character of a span -> B-LABEL
      - a token overlapping a span anywhere else -> I-LABEL (also when a window starts in the middle of an item)
      - anything else -> O
    A token only partly inside a span counts as inside: masking a little too much is safer than leaking.
    """
    tags = []
    for tok_start, tok_end in offsets:
        if tok_start == tok_end:                    # special token such as [CLS] or [SEP]
            tags.append(IGNORE_ID)
            continue
        s, e = _trim(text, tok_start, tok_end)
        if s == e:                                  # a token that is only whitespace
            tags.append(TAG2ID["O"])
            continue
        if any(s < ig.end and ig.start < e for ig in ignore):
            tags.append(IGNORE_ID)
            continue
        tag = "O"
        for sp in spans:
            if s < sp.end and sp.start < e:
                tag = ("B-" if s <= sp.start < e else "I-") + sp.label
                break
        tags.append(TAG2ID[tag])
    return tags


def encode(tokenizer, text: str, spans: list[Span], ignore: list[Span] = (),
           max_len: int = MAX_LEN, stride: int = STRIDE) -> list[dict]:
    """Tokenize one document into one or more windows, each with input_ids, attention_mask and labels."""
    enc = tokenizer(text, truncation=True, max_length=max_len, stride=stride,
                    return_overflowing_tokens=True, return_offsets_mapping=True)
    windows = []
    for i in range(len(enc["input_ids"])):
        windows.append({
            "input_ids": enc["input_ids"][i],
            "attention_mask": enc["attention_mask"][i],
            "labels": token_tags(text, enc["offset_mapping"][i], spans, ignore),
        })
    return windows


def decode(text: str, offsets: list[tuple[int, int]], tag_ids: list[int]) -> list[Span]:
    """The reverse: tags per token -> character spans. Used to check alignment, and later to read predictions."""
    spans: list[Span] = []
    for (tok_start, tok_end), t in zip(offsets, tag_ids):
        if t == IGNORE_ID or tok_start == tok_end or TAGS[t] == "O":
            continue
        s, e = _trim(text, tok_start, tok_end)
        prefix, label = TAGS[t].split("-", 1)
        prev = spans[-1] if spans else None
        if prefix == "I" and prev and prev.label == label and not text[prev.end:s].strip():
            prev.end = e
        else:
            spans.append(Span(s, e, label))
    return spans
