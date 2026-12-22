"""Score detectors on the frozen test set and save the results (Day 1 step 7, decision D-013).

For each detector it writes:
  eval/results/<name>.json               scores per label and overall, tied to the test set's fingerprint
  eval/results/<name>.predictions.jsonl  what the detector found in each document (for looking at mistakes)

Usage:
  uv run python scripts/evaluate.py rules
  uv run python scripts/evaluate.py --all
"""

import argparse
import dataclasses
import hashlib
import json
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path

from veil.eval.metrics import evaluate, format_table
from veil.labels import LABEL_NAMES
from veil.spans import Span
from veil.testset import load

TESTSET = Path("data/testset/test.jsonl")
RESULTS = Path("eval/results")


def _rules() -> Callable[[str], list[Span]]:
    from veil.rules import detect
    return detect


def _presidio() -> Callable[[str], list[Span]]:
    from veil.baselines.presidio import PresidioDetector   # imported only when asked for: it is slow to load
    return PresidioDetector().detect


def _model() -> Callable[[str], list[Span]]:
    from veil.detector import ModelDetector                  # the fine-tuned DeBERTa (models/checkpoints/best)
    return ModelDetector().detect


def _combined() -> Callable[[str], list[Span]]:
    from veil.detector import CombinedDetector               # model + rules (D-017)
    return CombinedDetector().detect


def _onnx() -> Callable[[str], list[Span]]:
    from veil.onnx_detector import OnnxCombinedDetector      # int8 model + rules: what the server runs (D-024)
    return OnnxCombinedDetector().detect


def _gemini() -> Callable[[str], list[Span]]:
    from veil.baselines.gemini import GeminiDetector        # asks Gemini (free tier: cached, rate-limited; D-023)
    return GeminiDetector().detect


DETECTORS: dict[str, Callable[[], Callable[[str], list[Span]]]] = {
    "rules": _rules,
    "presidio": _presidio,
    "model": _model,
    "combined": _combined,
    "onnx": _onnx,
    "gemini": _gemini,
}


def run(name: str) -> None:
    docs = load(TESTSET)                         # load() validates every document
    fingerprint = hashlib.sha256(TESTSET.read_bytes()).hexdigest()
    recorded = (TESTSET.parent / "test.jsonl.sha256").read_text().strip()
    if fingerprint != recorded:
        raise SystemExit("the test set does not match its recorded fingerprint (D-012); refusing to score")

    detect = DETECTORS[name]()
    owner = getattr(detect, "__self__", None)
    if hasattr(owner, "prefetch"):                 # detectors that call an API fetch everything first, in batches
        owner.prefetch([d.text for d in docs])
    start = time.perf_counter()
    preds = [detect(d.text) for d in docs]
    seconds = time.perf_counter() - start

    report = evaluate([d.text for d in docs], [d.spans for d in docs], preds)
    print(f"\n=== {name} on {len(docs)} test documents ({seconds:.1f} s) ===\n")
    if getattr(owner, "missing_values", 0):
        print(f"values the detector returned that do not occur in the text: {owner.missing_values}\n")
    print(format_table(report, list(LABEL_NAMES)))

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = {
        "detector": name,
        "date": date.today().isoformat(),
        "testset_sha256": fingerprint,
        "documents": report.docs,
        "seconds": round(seconds, 2),
        "doc_leak": report.doc_leak,
        "over_mask": report.over_mask,
        "per_label": {label: dataclasses.asdict(s) for label, s in sorted(report.per_label.items())},
    }
    (RESULTS / f"{name}.json").write_text(json.dumps(out, indent=2) + "\n")
    with (RESULTS / f"{name}.predictions.jsonl").open("w") as f:
        for d, p in zip(docs, preds):
            spans = [{"start": s.start, "end": s.end, "label": s.label, "text": d.text[s.start:s.end]} for s in p]
            f.write(json.dumps({"id": d.id, "spans": spans}, ensure_ascii=False) + "\n")
    print(f"\nsaved {RESULTS / (name + '.json')} and {name}.predictions.jsonl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("detector", nargs="?", choices=sorted(DETECTORS))
    ap.add_argument("--all", action="store_true", help="score every detector")
    args = ap.parse_args()
    if not args.all and not args.detector:
        ap.error("name a detector or use --all")
    # --all skips "gemini": it calls the API; name it explicitly (its replies are cached after the first run).
    for name in ([n for n in sorted(DETECTORS) if n != "gemini"] if args.all else [args.detector]):
        run(name)


if __name__ == "__main__":
    main()
