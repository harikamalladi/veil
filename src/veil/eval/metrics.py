"""Scoring: compare a detector's spans with the gold (hand-checked) spans.

Per label:
  precision / recall / F1, both exact (same start, end, label) and partial (overlap + same label)
  char_leak    share of gold sensitive characters NOT covered by any predicted span
  item_leak    share of gold items with at least one character NOT covered
Overall (all labels together, "micro" average) the same, plus:
  doc_leak     share of documents where at least one gold item leaks
  over_mask    share of NON-sensitive characters that got masked anyway

Leak metrics ignore the predicted label: masked under the wrong label is still hidden from the LLM.
Whitespace characters are not counted, so "Jason Smith" with only "Jason" masked is a leak,
but a missed space between two masked words is not.
"""

from collections import defaultdict
from dataclasses import dataclass, field

from veil.spans import Span

ALL = "ALL"


@dataclass
class Counts:
    gold: int = 0
    pred: int = 0
    exact_tp: int = 0
    partial_tp_gold: int = 0   # gold items overlapped by a same-label prediction
    partial_tp_pred: int = 0   # predictions overlapping a same-label gold item
    gold_chars: int = 0
    leaked_chars: int = 0
    leaked_items: int = 0


def _ratio(num: int, den: int) -> float | None:
    """None when there is nothing to measure (e.g. no gold items of this label)."""
    return num / den if den else None


def _f1(p: float | None, r: float | None) -> float | None:
    if p is None or r is None:
        return None
    return 2 * p * r / (p + r) if p + r else 0.0


@dataclass
class LabelScores:
    gold: int
    pred: int
    precision: float | None
    recall: float | None
    f1: float | None
    precision_partial: float | None
    recall_partial: float | None
    char_leak: float | None
    item_leak: float | None


@dataclass
class Report:
    per_label: dict[str, LabelScores] = field(default_factory=dict)  # includes "ALL"
    docs: int = 0
    doc_leak: float | None = None
    over_mask: float | None = None


def _overlaps(a: Span, b: Span) -> bool:
    return a.start < b.end and b.start < a.end


def _covered(n: int, spans: list[Span]) -> list[bool]:
    mask = [False] * n
    for s in spans:
        for i in range(max(0, s.start), min(n, s.end)):
            mask[i] = True
    return mask


def evaluate(texts: list[str], golds: list[list[Span]], preds: list[list[Span]]) -> Report:
    if not (len(texts) == len(golds) == len(preds)):
        raise ValueError(f"length mismatch: {len(texts)} texts, {len(golds)} golds, {len(preds)} preds")

    c: dict[str, Counts] = defaultdict(Counts)
    leaky_docs = 0
    normal_chars = masked_normal_chars = 0

    for text, gold, pred in zip(texts, golds, preds):
        n = len(text)
        for s in gold + pred:
            if not (0 <= s.start < s.end <= n):
                raise ValueError(f"span {s} is outside the text (length {n})")

        pred_mask = _covered(n, pred)
        gold_mask = _covered(n, gold)
        gold_set = {(s.start, s.end, s.label) for s in gold}

        doc_leaked = False
        for g in gold:
            for key in (g.label, ALL):
                c[key].gold += 1
            if any(p.label == g.label and _overlaps(p, g) for p in pred):
                for key in (g.label, ALL):
                    c[key].partial_tp_gold += 1
            chars = [i for i in range(g.start, g.end) if not text[i].isspace()]
            leaked = sum(1 for i in chars if not pred_mask[i])
            for key in (g.label, ALL):
                c[key].gold_chars += len(chars)
                c[key].leaked_chars += leaked
                c[key].leaked_items += leaked > 0
            doc_leaked |= leaked > 0
        leaky_docs += doc_leaked

        for p in pred:
            for key in (p.label, ALL):
                c[key].pred += 1
                if (p.start, p.end, p.label) in gold_set:
                    c[key].exact_tp += 1
            if any(g.label == p.label and _overlaps(p, g) for g in gold):
                for key in (p.label, ALL):
                    c[key].partial_tp_pred += 1

        for i, ch in enumerate(text):
            if not ch.isspace() and not gold_mask[i]:
                normal_chars += 1
                masked_normal_chars += pred_mask[i]

    report = Report(docs=len(texts), doc_leak=_ratio(leaky_docs, len(texts)),
                    over_mask=_ratio(masked_normal_chars, normal_chars))
    for label, k in c.items():
        p = _ratio(k.exact_tp, k.pred)
        r = _ratio(k.exact_tp, k.gold)
        report.per_label[label] = LabelScores(
            gold=k.gold, pred=k.pred, precision=p, recall=r, f1=_f1(p, r),
            precision_partial=_ratio(k.partial_tp_pred, k.pred),
            recall_partial=_ratio(k.partial_tp_gold, k.gold),
            char_leak=_ratio(k.leaked_chars, k.gold_chars),
            item_leak=_ratio(k.leaked_items, k.gold),
        )
    return report


def format_table(report: Report, label_order: list[str]) -> str:
    """A plain-text table, one row per label plus ALL."""
    def f(x: float | None) -> str:
        return "   -  " if x is None else f"{x:6.3f}"

    head = f"{'label':14s}{'gold':>6}{'pred':>6}  {'P':>6}{'R':>7}{'F1':>7}  {'P~':>6}{'R~':>7}  {'leak%ch':>7}{'leak%it':>8}"
    rows = [head, "-" * len(head)]
    for label in [*label_order, ALL]:
        s = report.per_label.get(label)
        if s is None:
            continue
        rows.append(f"{label:14s}{s.gold:>6}{s.pred:>6}  {f(s.precision)}{f(s.recall)} {f(s.f1)}  "
                    f"{f(s.precision_partial)}{f(s.recall_partial)}  {f(s.char_leak)} {f(s.item_leak)}")
    rows.append(f"\ndocs: {report.docs}   doc_leak: {f(report.doc_leak).strip()}   over_mask: {f(report.over_mask).strip()}")
    rows.append("P/R/F1 = exact match;  P~/R~ = partial (overlap) match;  leak = share NOT masked (lower is better)")
    return "\n".join(rows)
