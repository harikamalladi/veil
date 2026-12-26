"""The public demo page and the one endpoint it uses (D-028).

  GET  /              the page (files in web/)
  POST /demo/message  {"text": "...", "off": ["ORG"]}: masks the text, asks Gemini, returns both versions

The answer comes as lines of JSON, so the page can show the hidden message while Gemini is still writing:
  {"message": parts, "hidden": 5}      then      {"reply": parts, "back": 5}   or   {"problem": "..."}
where parts is a list of plain text and [stand-in, real value] pairs. Real values only go back to the visitor
who just sent them. Nothing is stored, and the logs hold only counts.

The page has no access key, so this endpoint protects the Gemini key itself: short messages, a fixed model and
instruction, a daily total of Gemini replies, a daily number of messages per visitor, and a short queue.
"""

import asyncio
import json
import logging
from collections import Counter
from collections.abc import AsyncIterator, Callable
from datetime import UTC, date, datetime
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from veil.labels import LABEL_NAMES
from veil.masking import MaskSettings, mask_texts, split_stand_ins

log = logging.getLogger("veil")

WEB = Path(__file__).parent / "web"
MAX_CHARS = 1000            # per message; the page's text box has the same limit
MAX_BODY = 8_000            # bytes: a 1,000-character message plus the switches always fits
PER_VISITOR = 15            # messages per visitor per day
MAX_WAITING = 4             # messages being masked or waiting for it, before new ones are asked to come back
MODEL = "gemini-3.5-flash-lite"
INSTRUCTION = ("Copy names, numbers, IDs, email addresses and codes such as Person_1 exactly as written. "
               "Answer in plain text without Markdown, in under 120 words.")

# Only our own files may load or be called, so injected code would have nowhere to come from or send data to.
PAGE_HEADERS = {
    "content-security-policy": "default-src 'none'; script-src 'self'; style-src 'self'; font-src 'self'; img-src 'self' data:; "
                               "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
    "x-content-type-options": "nosniff",
    "referrer-policy": "no-referrer",
}


class DailyLimits:
    """Counts for today, in memory only. A restart sets them back to zero, and a host that runs several copies
    (Vercel) counts in each one separately. Google's own free-tier limit is the hard stop behind them."""

    def __init__(self, replies: int, today: Callable[[], date] = lambda: datetime.now(UTC).date()):
        self.replies, self.today = replies, today
        self.day, self.used, self.visitors = today(), 0, Counter()

    def _new_day(self):
        if self.today() != self.day:
            self.day, self.used, self.visitors = self.today(), 0, Counter()

    def allow_visitor(self, visitor: str) -> bool:
        self._new_day()
        if self.visitors[visitor] >= PER_VISITOR:
            return False
        self.visitors[visitor] += 1
        return True

    def take_reply(self) -> bool:
        self._new_day()
        if self.used >= self.replies:
            return False
        self.used += 1
        return True


def visitor_of(request: Request) -> str:
    """The visitor's address, from the host's proxy. Vercel sets x-forwarded-for itself; on other hosts it can be
    faked, so the per-visitor limit is only for fairness."""
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    return forwarded or (request.client.host if request.client else "unknown")


def problem(status: int, text: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"problem": text})


def add_demo(app: FastAPI, detector, client: httpx.AsyncClient, config) -> None:
    limits = DailyLimits(config.demo_replies)
    one_at_a_time = asyncio.Lock()          # masking uses the whole processor: two at once would only be slower
    waiting = 0

    app.mount("/static", StaticFiles(directory=WEB), name="static")

    @app.get("/", include_in_schema=False)
    def page() -> FileResponse:
        return FileResponse(WEB / "index.html", headers=PAGE_HEADERS)

    @app.post("/demo/message", include_in_schema=False)
    async def message(request: Request):
        nonlocal waiting
        raw = b""
        async for piece in request.stream():
            raw += piece
            if len(raw) > MAX_BODY:
                return problem(413, f"That message is too long. Keep it under {MAX_CHARS:,} characters.")
        try:
            body = json.loads(raw)
            text, off = body["text"], body.get("off", [])
        except (ValueError, KeyError, TypeError, AttributeError):
            return problem(400, "Veil couldn’t read that request.")
        if not isinstance(text, str) or not isinstance(off, list) or not all(x in LABEL_NAMES for x in off if isinstance(x, str)) \
                or not all(isinstance(x, str) for x in off):
            return problem(400, "Veil couldn’t read that request.")
        text = text.strip()
        if not text:
            return problem(400, "Write a message first.")
        if len(text) > MAX_CHARS:
            return problem(413, f"That message is too long. Keep it under {MAX_CHARS:,} characters.")
        if waiting >= MAX_WAITING:
            return problem(503, "Veil is busy with other visitors. Try again in a minute.")
        if not limits.allow_visitor(visitor_of(request)):
            return problem(429, f"You’ve sent {PER_VISITOR} messages today, which is the limit for this demo. Come back tomorrow.")

        waiting += 1
        try:
            async with one_at_a_time:
                spans = await run_in_threadpool(detector.detect_many, [text])
        finally:
            waiting -= 1
        settings = MaskSettings(masked=config.settings.masked - set(off))
        [masked], mapping = mask_texts([text], spans, settings)
        log.info("demo: masked %d values %s", len(mapping.labels), dict(Counter(mapping.labels.values())))

        async def lines() -> AsyncIterator[str]:
            def line(obj: dict) -> str:
                return json.dumps(obj, ensure_ascii=False) + "\n"

            yield line({"message": split_stand_ins(masked, mapping), "hidden": len(mapping.labels)})
            if not config.demo_replies:
                yield line({"problem": "This copy of Veil isn’t set up to ask Gemini from this page, so here is the hiding part on its own."})
                return
            if not limits.take_reply():
                yield line({"problem": "Today’s Gemini replies are used up, so here is the hiding part on its own. They’re back tomorrow."})
                return
            try:
                answer = await client.post("/chat/completions", timeout=45, headers={"Authorization": f"Bearer {config.upstream_key}"},
                                           json={"model": MODEL, "max_tokens": 1000, "messages": [
                                               {"role": "system", "content": INSTRUCTION}, {"role": "user", "content": masked}]})
                if answer.status_code != 200:
                    log.warning("demo: the LLM answered %d", answer.status_code)
                    why = {429: "Gemini’s free limit is reached for now", 503: "Gemini is overloaded right now"}.get(
                        answer.status_code, "Gemini couldn’t answer")
                    yield line({"problem": f"{why}, so here is the hiding part on its own. Try again in a few minutes."})
                    return
                reply = answer.json()["choices"][0]["message"]["content"]
                if not isinstance(reply, str) or not reply.strip():
                    raise ValueError("empty reply")
            except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as e:
                log.warning("demo: no usable answer from the LLM: %s", type(e).__name__)
                yield line({"problem": "Gemini didn’t answer, so here is the hiding part on its own. Try again in a few minutes."})
                return
            parts = split_stand_ins(reply.strip(), mapping)
            yield line({"reply": parts, "back": len({p[1] for p in parts if isinstance(p, list)})})

        return StreamingResponse(lines(), media_type="application/x-ndjson", headers={"cache-control": "no-store"})
