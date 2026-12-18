"""Gemini as a detector: the "just ask an LLM" baseline (Day 3 step 5, decision D-023).

Gemini is given the same label definitions as everything else and asked to list every sensitive value
in each document, as JSON. LLMs are bad at counting character positions, so it returns the values
themselves; we then find every occurrence of each value in the text to get spans.

Free tier (CLAUDE.md): several documents per request, one request every 10 s at most, every reply cached
to data/cache/gemini_detect/<model>/ keyed by the document's fingerprint, so a re-run costs nothing and a
stopped run resumes. Values Gemini returns that do not occur in the text are counted, not silently dropped.
"""

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

from veil.detector import longest_wins
from veil.labels import LABEL_GUIDE, LABEL_NAMES
from veil.spans import Span

CACHE = Path("data/cache/gemini_detect")
PROMPT_VERSION = "v1"

PROMPT = """You are a privacy filter. Find every piece of personal or secret data in each document below.
For each document, list every sensitive value exactly as it is written in the document (same characters,
same spacing), with its label. If a value occurs several times, listing it once is enough.

Labels and what they cover:
{guide}

Documents:
{docs}"""


def _key(text: str) -> str:
    return hashlib.sha256(f"{PROMPT_VERSION}\n{text}".encode()).hexdigest()[:24]


def find_spans(text: str, items: list[dict]) -> tuple[list[Span], int]:
    """Turn (label, value) pairs into spans: every whole occurrence of the value. Returns spans and the
    number of values that could not be found in the text at all."""
    spans, missing = [], 0
    for it in items:
        value, label = (it.get("value") or "").strip(), it.get("label")
        if not value or label not in LABEL_NAMES:
            missing += 1
            continue
        found = [Span(m.start(), m.end(), label)
                 for m in re.finditer(r"(?<![\w])" + re.escape(value) + r"(?![\w])", text)]
        if not found:                                     # e.g. Gemini changed the spacing: try ignoring case
            found = [Span(m.start(), m.end(), label)
                     for m in re.finditer(r"(?i)(?<![\w])" + re.escape(value) + r"(?![\w])", text)]
        missing += not found
        spans += found
    return longest_wins(spans), missing


class GeminiDetector:
    def __init__(self, model: str = "gemini-3.5-flash", per_request: int = 10, interval: float = 10.0):
        self.model, self.per_request, self.interval = model, per_request, interval
        self.dir = CACHE / model
        self.missing_values = 0
        self._client = None

    def _path(self, text: str) -> Path:
        return self.dir / f"{_key(text)}.json"

    def _ask(self, texts: list[str]) -> list[list[dict]]:
        from google.genai import errors, types
        if self._client is None:
            load_dotenv()
            if not os.environ.get("GEMINI_API_KEY"):
                sys.exit("GEMINI_API_KEY is missing: put it in .env")
            from google import genai
            self._client = genai.Client()
        docs = "\n\n".join(f"<document id={i}>\n{t}\n</document>" for i, t in enumerate(texts))
        schema = {"type": "array", "items": {"type": "object", "properties": {
            "id": {"type": "integer"},
            "items": {"type": "array", "items": {"type": "object", "properties": {
                "label": {"type": "string", "enum": list(LABEL_NAMES)}, "value": {"type": "string"}},
                "required": ["label", "value"]}}}, "required": ["id", "items"]}}
        config = types.GenerateContentConfig(temperature=0.0, response_mime_type="application/json",
                                             response_schema=schema)
        for attempt in range(1, 6):
            try:
                resp = self._client.models.generate_content(
                    model=self.model, contents=PROMPT.format(guide=LABEL_GUIDE, docs=docs), config=config)
                answer = json.loads(resp.text)
                by_id = {a["id"]: a["items"] for a in answer if isinstance(a, dict) and "id" in a}
                if set(by_id) != set(range(len(texts))):
                    raise ValueError(f"answer covers documents {sorted(by_id)}, expected 0..{len(texts) - 1}")
                return [by_id[i] for i in range(len(texts))]
            except errors.ClientError as e:
                if e.code != 429 or "PerDay" in str(e):
                    raise                                          # daily quota or a real error: stop, plainly
                print(f"   rate limit (per minute); waiting 60 s, attempt {attempt}/5", flush=True)
                time.sleep(60)
            except (errors.ServerError, json.JSONDecodeError, ValueError) as e:
                print(f"   {type(e).__name__}: {str(e)[:120]}; retrying in 20 s, attempt {attempt}/5", flush=True)
                time.sleep(20)
        raise RuntimeError("gave up after 5 attempts")

    def prefetch(self, texts: list[str]) -> None:
        """Ask Gemini about every text not yet cached, a few per request."""
        self.dir.mkdir(parents=True, exist_ok=True)
        todo = [t for t in dict.fromkeys(texts) if not self._path(t).exists()]
        batches = [todo[i:i + self.per_request] for i in range(0, len(todo), self.per_request)]
        print(f"{len(texts) - len(todo)} of {len(texts)} documents already cached; {len(batches)} requests to send "
              f"to {self.model}", flush=True)
        last = 0.0
        for n, batch in enumerate(batches, 1):
            time.sleep(max(0.0, self.interval - (time.monotonic() - last)))
            last = time.monotonic()
            for text, items in zip(batch, self._ask(batch)):
                path = self._path(text)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps({"model": self.model, "items": items}, ensure_ascii=False))
                os.replace(tmp, path)
            print(f"   [{n}/{len(batches)}] {len(batch)} documents done", flush=True)

    def detect(self, text: str) -> list[Span]:
        if not self._path(text).exists():
            self.prefetch([text])
        items = json.loads(self._path(text).read_text())["items"]
        spans, missing = find_spans(text, items)
        self.missing_values += missing
        return spans
