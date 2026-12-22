"""Combining the model's spans with the rules' spans (D-017). No PyTorch here, so the server image can use it."""

from veil.rules import detect as rules_detect
from veil.spans import Span

CHECKSUM_LABELS = frozenset({"AADHAAR", "CARD_NUMBER"})


def longest_wins(spans: list[Span]) -> list[Span]:
    """Keep non-overlapping spans, longest first (ties: earliest). Also removes exact duplicates."""
    kept: list[Span] = []
    for s in sorted(spans, key=lambda s: (-(s.end - s.start), s.start)):
        if all(s.end <= k.start or s.start >= k.end for k in kept):
            kept.append(s)
    return sorted(kept, key=lambda s: s.start)


def combine(model_spans: list[Span], rule_spans: list[Span]) -> list[Span]:
    # The rules only report AADHAAR / CARD_NUMBER when the checksum passes.
    confirmed = [s for s in rule_spans if s.label in CHECKSUM_LABELS]
    others = [s for s in model_spans + rule_spans if s not in confirmed]

    def covered_by_confirmed(s: Span) -> bool:
        return any(c.start <= s.start and s.end <= c.end for c in confirmed)

    # Spans that a confirmed span covers completely lose to it; everything else competes on length.
    pool = confirmed + [s for s in others if not covered_by_confirmed(s)]
    ranked = sorted(pool, key=lambda s: (-(s.end - s.start), s not in confirmed, s.start))
    kept: list[Span] = []
    for s in ranked:
        hit = [k for k in kept if s.start < k.end and k.start < s.end]
        if not hit:
            kept.append(Span(s.start, s.end, s.label))
        elif not covered_by_confirmed(s):
            # s lost to a longer span but sticks out past it: stretch that span so nothing is left unmasked
            k = hit[0]
            k.start, k.end = min(k.start, s.start), max(k.end, s.end)
    return longest_wins(kept)           # stretching can make two kept spans touch: merge any overlap


class Combined:
    """Any model detector + the rules."""
    def __init__(self, model):
        self.model = model

    def detect_many(self, texts: list[str]) -> list[list[Span]]:
        return [combine(m, rules_detect(t)) for t, m in zip(texts, self.model.detect_many(texts))]

    def detect(self, text: str) -> list[Span]:
        return self.detect_many([text])[0]
