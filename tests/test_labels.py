import re
from pathlib import Path

from veil.labels import BY_NAME, LABEL_NAMES, LABELS

DECISIONS = Path(__file__).resolve().parents[1] / "DECISIONS.md"


def test_sixteen_unique_labels():
    assert len(LABELS) == 16
    assert len(set(LABEL_NAMES)) == 16


def test_labels_match_decisions_md():
    # The LAST "**Labels:** A, B, C." line in DECISIONS.md is the current label set
    # (later decisions extend earlier ones). It must match the code exactly.
    text = DECISIONS.read_text()
    matches = re.findall(r"\*\*Labels:\*\*\s*(.+?)\.\s*$", text, re.MULTILINE)
    assert matches, "Could not find a '**Labels:**' line in DECISIONS.md"
    documented = [name.strip() for name in matches[-1].split(",")]
    assert documented == list(LABEL_NAMES)


def test_ifsc_is_not_a_label():
    # D-005: IFSC was dropped on purpose.
    assert "IFSC" not in BY_NAME


def test_every_label_has_description_and_example():
    for label in LABELS:
        assert label.description and label.example, label.name
