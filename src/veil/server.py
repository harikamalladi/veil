"""The Veil gateway: an OpenAI-compatible /v1/chat/completions endpoint (Day 3 step 3, decision D-020).

For every request:
  1. read the OpenAI-format request (a list of messages)
  2. detect sensitive data in every message and replace it with stand-ins (masking.py)
  3. forward the masked request to Gemini's OpenAI-compatible endpoint
  4. put the real values back into Gemini's reply (restore) and return it

Nothing is stored between requests. Real values are never logged; only counts and stand-in names.

The same server also shows the demo page at / (demo.py, D-028).

Run:  uv run --no-sync uvicorn veil.server:app --port 8000
Configuration (environment variables, or .env):
  GEMINI_API_KEY     required: the key Veil uses to call Gemini
  VEIL_ACCESS_KEY    optional: if set, callers must send it as their API key ("Bearer <key>")
  VEIL_DONT_MASK     optional: labels to leave unmasked, e.g. ORG,DOB (D-011)
  VEIL_MODEL_DIR     optional: folder with model.ort and tokenizer.json (default: models/onnx/blocks-int8)
  VEIL_UPSTREAM      optional: the LLM's OpenAI-compatible base URL (default: Gemini)
  VEIL_DEMO_REPLIES  optional: how many live Gemini replies a day the demo page may use, for all visitors together.
                     Off (0) by default, because the demo page needs no access key. Masking works either way.
  VEIL_LOG_MASKED    optional, for local debugging only: 1 logs the masked text sent to the LLM.
                     Off by default: anything the detector missed would appear in that log.
"""

import json
import logging
import os
import secrets
from collections import Counter
from dataclasses import dataclass
from typing import Any, Protocol

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from veil.masking import Mapping, MaskSettings, StreamRestorer, mask_texts, restore
from veil.spans import Span

GEMINI_OPENAI_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
log = logging.getLogger("veil")


class Detector(Protocol):
    def detect_many(self, texts: list[str]) -> list[list[Span]]: ...


@dataclass
class Config:
    upstream_url: str
    upstream_key: str
    access_key: str | None
    settings: MaskSettings
    demo_replies: int = 0

    @classmethod
    def from_env(cls) -> "Config":
        load_dotenv()
        key = os.environ.get("GEMINI_API_KEY", "")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set: put it in .env (see .env.example)")
        replies = os.environ.get("VEIL_DEMO_REPLIES") or "0"
        if not replies.isdigit():
            raise ValueError(f"VEIL_DEMO_REPLIES must be a whole number such as 100, not {replies!r}")
        return cls(upstream_url=os.environ.get("VEIL_UPSTREAM", GEMINI_OPENAI_URL).rstrip("/"),
                   upstream_key=key, access_key=os.environ.get("VEIL_ACCESS_KEY") or None,
                   settings=MaskSettings.from_env(), demo_replies=int(replies))


def error(status: int, message: str, kind: str = "veil_error") -> JSONResponse:
    """Errors in OpenAI's format, so client libraries show them properly."""
    return JSONResponse(status_code=status, content={"error": {"message": message, "type": kind}})


# ---------- the messages of a request: where the text is ----------

def text_slots(messages: list[dict]) -> list[tuple[dict, str | int]]:
    """Every place a message holds text, in conversation order: (container, key).
    Content is either a string, or a list of parts like {"type": "text", "text": "..."}."""
    slots = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            slots.append((msg, "content"))
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                    slots.append((part, "text"))
    return slots


def mask_request(body: dict, detector: Detector, settings: MaskSettings) -> tuple[dict, Mapping, Counter]:
    slots = text_slots(body["messages"])
    texts = [c[k] for c, k in slots]
    spans = detector.detect_many(texts) if texts else []
    masked, mapping = mask_texts(texts, spans, settings)
    for (container, key), new in zip(slots, masked):
        container[key] = new
    counts = Counter(mapping.labels.values())
    return body, mapping, counts


def restore_response(data: dict, mapping: Mapping) -> tuple[dict, int, list[str]]:
    restored, unknown = 0, []
    for choice in data.get("choices", []):
        msg = choice.get("message") or {}
        if isinstance(msg.get("content"), str):
            msg["content"], rep = restore(msg["content"], mapping)
            restored += rep.restored
            unknown += rep.unknown
        for call in msg.get("tool_calls") or []:          # tool/function call arguments can hold values too
            fn = call.get("function") or {}
            if isinstance(fn.get("arguments"), str):
                fn["arguments"], rep = restore(fn["arguments"], mapping)
                restored += rep.restored
                unknown += rep.unknown
    return data, restored, unknown


# ---------- the app ----------

def create_app(detector: Detector | None = None, config: Config | None = None,
               transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    """detector, config and transport can be replaced in tests (a fake detector, a fake Gemini)."""
    config = config or Config.from_env()
    if detector is None:
        from veil.onnx_detector import OnnxCombinedDetector   # the int8 model, no PyTorch needed (D-024)
        detector = OnnxCombinedDetector()
    app = FastAPI(title="Veil", description="Privacy gateway for LLM apps")
    client = httpx.AsyncClient(base_url=config.upstream_url, transport=transport, timeout=120)

    if config.settings.unmasked:
        log.warning("NOT masking these labels (VEIL_DONT_MASK): %s", ", ".join(config.settings.unmasked))
    if not config.access_key:
        log.warning("VEIL_ACCESS_KEY is not set: anyone who can reach this server can use your Gemini key")

    from veil.demo import add_demo
    add_demo(app, detector, client, config)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "unmasked_labels": config.settings.unmasked}

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        if config.access_key:
            sent = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
            if not secrets.compare_digest(sent, config.access_key):
                return error(401, "invalid Veil access key", "authentication_error")
        try:
            body: dict[str, Any] = await request.json()
        except ValueError:
            return error(400, "the request body is not valid JSON", "invalid_request_error")
        if not isinstance(body.get("messages"), list):
            return error(400, "'messages' must be a list", "invalid_request_error")
        body, mapping, counts = mask_request(body, detector, config.settings)
        log.info("masked %d values %s", sum(counts.values()), dict(counts))
        if os.environ.get("VEIL_LOG_MASKED") == "1":
            log.info("sent to the LLM: %s", [m.get("content") for m in body["messages"]])

        if body.get("stream"):
            return await stream_reply(body, mapping, counts)

        try:
            upstream = await client.post("/chat/completions", json=body,
                                         headers={"Authorization": f"Bearer {config.upstream_key}"})
        except httpx.HTTPError as e:
            return error(502, f"could not reach the LLM: {type(e).__name__}: {e}", "upstream_error")
        if upstream.status_code != 200:
            # Pass the LLM's own error on unchanged (it can only contain masked text), so the caller sees why.
            log.warning("LLM answered %d", upstream.status_code)
            return JSONResponse(status_code=upstream.status_code, content=_json_or_text(upstream))

        data, restored, unknown = restore_response(upstream.json(), mapping)
        if unknown:
            log.warning("reply contained %d stand-in-like strings with no real value", len(unknown))   # the count only, never the text
        headers = {"x-veil-masked": str(sum(counts.values())), "x-veil-restored": str(restored)}
        return JSONResponse(content=data, headers=headers)

    async def stream_reply(body: dict, mapping: Mapping, counts: Counter):
        """Streaming (D-022): forward Gemini's pieces as they arrive, restoring them through a StreamRestorer
        that holds back anything that could be half a stand-in."""
        request = client.build_request("POST", "/chat/completions", json=body,
                                       headers={"Authorization": f"Bearer {config.upstream_key}"})
        try:
            upstream = await client.send(request, stream=True)
        except httpx.HTTPError as e:
            return error(502, f"could not reach the LLM: {type(e).__name__}: {e}", "upstream_error")
        if upstream.status_code != 200:                    # an error before any piece: answer like non-streaming
            await upstream.aread()
            await upstream.aclose()
            log.warning("LLM answered %d", upstream.status_code)
            return JSONResponse(status_code=upstream.status_code, content=_json_or_text(upstream))

        restorers: dict[int, StreamRestorer] = {}
        flushed: set[int] = set()
        warned_tools = False

        def sse(obj: dict) -> str:
            return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"

        async def events():
            nonlocal warned_tools
            last: dict = {}
            try:
                async for line in upstream.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    chunk = json.loads(payload)
                    last = chunk
                    for choice in chunk.get("choices", []):
                        i = choice.get("index", 0)
                        sr = restorers.setdefault(i, StreamRestorer(mapping))
                        delta = choice.setdefault("delta", {})
                        if isinstance(delta.get("content"), str):
                            delta["content"] = sr.feed(delta["content"])
                        if choice.get("finish_reason") and i not in flushed:
                            delta["content"] = (delta.get("content") or "") + sr.flush()
                            flushed.add(i)
                        if delta.get("tool_calls") and not warned_tools:
                            warned_tools = True
                            log.warning("streamed tool-call arguments are passed on without restoring (not supported yet)")
                    yield sse(chunk)
                # The stream ended without a finish signal for some choice: send what is still held back.
                for i, sr in restorers.items():
                    if i not in flushed and (rest := sr.flush()):
                        yield sse({"id": last.get("id"), "object": "chat.completion.chunk", "model": last.get("model"),
                                   "choices": [{"index": i, "delta": {"content": rest}, "finish_reason": None}]})
                yield "data: [DONE]\n\n"
                restored = sum(sr.report().restored for sr in restorers.values())
                unknown = [u for sr in restorers.values() for u in sr.report().unknown]
                log.info("stream finished: %d values restored", restored)
                if unknown:
                    log.warning("reply contained %d stand-in-like strings with no real value", len(unknown))   # the count only, never the text
            except (httpx.HTTPError, json.JSONDecodeError) as e:
                # The connection broke mid-reply: tell the caller in OpenAI's format instead of stopping silently.
                log.warning("stream from the LLM broke: %s", e)
                yield sse({"error": {"message": f"the LLM's stream broke: {type(e).__name__}: {e}",
                                     "type": "upstream_error"}})
            finally:
                await upstream.aclose()

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"x-veil-masked": str(sum(counts.values()))})

    return app


def _json_or_text(r: httpx.Response) -> Any:
    try:
        return r.json()
    except ValueError:
        return {"error": {"message": r.text[:2000], "type": "upstream_error"}}


def __getattr__(name: str):
    """`uvicorn veil.server:app` builds the real app on first use (not when tests import this module)."""
    if name == "app":
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
        globals()["app"] = create_app()
        return globals()["app"]
    raise AttributeError(name)
