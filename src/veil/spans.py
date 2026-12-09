"""The shared span type: every detector returns a list of these."""

from dataclasses import dataclass


@dataclass
class Span:
    start: int   # index of the first character (inclusive)
    end: int     # index after the last character (exclusive), like a C++ iterator range
    label: str   # one of veil.labels.LABEL_NAMES (or "IGNORE" in training data)
