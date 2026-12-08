import re
from pathlib import Path

from veil.labels import BY_NAME, LABEL_NAMES, LABELS

DECISIONS = Path(__file__).resolve().parents[1] / "DECISIONS.md"


def test_fifteen_unique_labels():
    assert len(LABELS) == 15
    assert len(set(LABEL_NAMES)) == 15


def test_labels_match_decisions_md():
    # Read the "**Labels:** A, B, C." line under D-005 and compare it with the code.
    text = DECISIONS.read_text()
    match = re.search(r"\*\*Labels:\*\*\s*(.+?)\.\s*$", text, re.MULTILINE)
    assert match, "Could not find the '**Labels:**' line in DECISIONS.md"
    documented = [name.strip() for name in match.group(1).split(",")]
    assert documented == list(LABEL_NAMES)


def test_ifsc_is_not_a_label():
    # D-005: IFSC was dropped on purpose.
    assert "IFSC" not in BY_NAME


def test_every_label_has_description_and_example():
    for label in LABELS:
        assert label.description and label.example, label.name
