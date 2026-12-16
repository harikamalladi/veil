"""BIO alignment tests (D-015). They use the real DeBERTa tokenizer from the local Hugging Face cache."""

import random
from pathlib import Path

import pytest

from veil.data.bio import IGNORE_ID, TAGS, TAG2ID, decode, encode, token_tags
from veil.labels import LABEL_NAMES
from veil.spans import Span

transformers = pytest.importorskip("transformers")
try:
    TOK = transformers.AutoTokenizer.from_pretrained("microsoft/deberta-v3-small", local_files_only=True)
except OSError:
    pytest.skip("DeBERTa tokenizer not downloaded yet", allow_module_level=True)


def tagged(text, spans, ignore=()):
    """[(token, tag)] for a short text (one window), without [CLS]/[SEP]."""
    enc = TOK(text, return_offsets_mapping=True)
    tags = token_tags(text, enc["offset_mapping"], spans, ignore)
    toks = TOK.convert_ids_to_tokens(enc["input_ids"])
    return [(t, TAGS[g] if g != IGNORE_ID else "-100") for t, g in zip(toks, tags)][1:-1]


def test_tag_list_has_O_plus_B_and_I_for_every_label():
    assert len(TAGS) == 1 + 2 * len(LABEL_NAMES) == 33
    assert TAGS[0] == "O"


def test_name_and_pan_get_B_then_I():
    text = "Meera Krishnan's PAN is ABCPE1234F"
    spans = [Span(0, 14, "PERSON"), Span(24, 34, "PAN")]
    assert tagged(text, spans) == [
        ("▁Meera", "B-PERSON"), ("▁Krishnan", "I-PERSON"), ("'", "O"), ("s", "O"),
        ("▁PAN", "O"), ("▁is", "O"),
        ("▁ABC", "B-PAN"), ("PE", "I-PAN"), ("1234", "I-PAN"), ("F", "I-PAN"),
    ]


def test_two_names_side_by_side_are_two_items():
    text = "Ravi Meera"
    tags = [t for _, t in tagged(text, [Span(0, 4, "PERSON"), Span(5, 10, "PERSON")])]
    assert tags == ["B-PERSON", "B-PERSON"]


def test_special_tokens_and_ignored_ranges_are_not_scored():
    text = "See https://x.example/a for Ravi"
    url = Span(4, 23, "IGNORE")
    enc = TOK(text, return_offsets_mapping=True)
    tags = token_tags(text, enc["offset_mapping"], [Span(28, 32, "PERSON")], [url])
    assert tags[0] == IGNORE_ID and tags[-1] == IGNORE_ID          # [CLS] and [SEP]
    for (s, e), t in zip(enc["offset_mapping"][1:-1], tags[1:-1]):
        if s < url.end and url.start < e and text[s:e].strip():
            assert t == IGNORE_ID
    assert TAGS[tags[-2]] == "B-PERSON"


def test_value_ending_in_the_middle_of_a_token_is_fully_covered():
    # "ravi@okaxis." : whatever the tokenizer does with the full stop, every character of the value is tagged
    text = "Pay ravi@okaxis.Thanks"
    span = Span(4, 15, "UPI_ID")
    enc = TOK(text, return_offsets_mapping=True)
    out = decode(text, enc["offset_mapping"], token_tags(text, enc["offset_mapping"], [span]))
    assert len(out) == 1 and out[0].start <= span.start and out[0].end >= span.end


def test_long_document_is_cut_into_overlapping_windows():
    words = [f"word{i}" for i in range(900)]
    name_at = 480                                     # near the end of window 1, so it is also in window 2
    words[name_at:name_at + 2] = ["Ananya", "Iyer"]
    text = " ".join(words)
    start = text.index("Ananya")
    span = Span(start, start + len("Ananya Iyer"), "PERSON")
    windows = encode(TOK, text, [span])
    assert len(windows) >= 2
    assert all(len(w["input_ids"]) <= 512 for w in windows)
    seen = [w for w in windows if TAG2ID["B-PERSON"] in w["labels"]]
    assert len(seen) >= 1                              # the name is fully inside at least one window


def test_window_starting_inside_an_item_begins_with_I():
    text = "Address: 12 Long Road, Kochi"
    span = Span(9, 28, "ADDRESS")
    enc = TOK(text, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    cut = [(0, 0)] + offsets[4:]                     # pretend the window starts after "12"
    tags = token_tags(text, cut, [span])
    first_real = next(t for t in tags if t != IGNORE_ID)
    assert TAGS[first_real] == "I-ADDRESS"


def test_round_trip_on_real_generated_documents():
    """Encode then decode 300 generated documents: every gold span must come back, covering at least its text."""
    from veil.testset import load
    path = Path("data/generated/gemini_indian.jsonl")
    if not path.exists():
        pytest.skip("generated data not built")
    docs = random.Random(0).sample(load(path), 300)
    for d in docs:
        enc = TOK(d.text, return_offsets_mapping=True, truncation=False)
        back = decode(d.text, enc["offset_mapping"], token_tags(d.text, enc["offset_mapping"], d.spans))
        for g in d.spans:
            covering = [b for b in back if b.start <= g.start and g.end <= b.end and b.label == g.label]
            assert covering, (d.id, d.text[g.start:g.end], g.label)
