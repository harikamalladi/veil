"""Gateway tests with a fake detector and a fake Gemini (no network, no model, no quota). D-020."""

import json
import re

import httpx
import pytest
from fastapi.testclient import TestClient

from veil.labels import LABEL_NAMES
from veil.masking import MaskSettings
from veil.rules import detect as rules_detect
from veil.server import Config, create_app
from veil.spans import Span

NAMES = ["Ravi Kumar", "Meera Iyer", "Kestrel Bank"]


class FakeDetector:
    """Rules for formats, plus a fixed list of names (instead of loading the trained model)."""
    def detect_many(self, texts):
        out = []
        for t in texts:
            spans = rules_detect(t)
            for name in NAMES:
                label = "ORG" if name.endswith("Bank") else "PERSON"
                spans += [Span(m.start(), m.end(), label) for m in re.finditer(re.escape(name), t)]
            out.append(spans)
        return out


class FakeGemini:
    """Records every request and answers with a reply that reuses the stand-ins it was sent."""
    def __init__(self, status=200, reply=None):
        self.requests, self.status, self.reply = [], status, reply

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append({"auth": request.headers.get("authorization"), "body": body, "path": request.url.path})
        if self.status != 200:
            return httpx.Response(self.status, json={"error": {"message": "quota exceeded", "code": self.status}})
        last = body["messages"][-1]["content"]
        text = last if isinstance(last, str) else last[0]["text"]
        content = self.reply or f"You said: {text}. Thanks, PERSON 1!"
        return httpx.Response(200, json={"id": "x", "object": "chat.completion", "model": body["model"],
                                         "choices": [{"index": 0, "finish_reason": "stop",
                                                      "message": {"role": "assistant", "content": content}}]})


def make(fake: FakeGemini, access_key=None, masked=frozenset(LABEL_NAMES)):
    cfg = Config(upstream_url="https://fake-gemini.test/v1beta/openai", upstream_key="GEMINI-KEY-FOR-TESTS",
                 access_key=access_key, settings=MaskSettings(masked=masked))
    return TestClient(create_app(FakeDetector(), cfg, httpx.MockTransport(fake)))


def chat(client, content, **extra):
    return client.post("/v1/chat/completions", json={"model": "gemini-x", "messages": [
        {"role": "system", "content": "You are helpful."}, {"role": "user", "content": content}], **extra})


def test_gemini_only_ever_sees_stand_ins_and_the_caller_gets_real_values():
    fake = FakeGemini()
    msg = "I'm Ravi Kumar, PAN ABCPE1234F, email ravi.k@example.org, card 4111 1111 1111 1111."
    r = chat(make(fake), msg)
    assert r.status_code == 200
    sent = json.dumps(fake.requests[0]["body"])
    for real in ["Ravi Kumar", "ABCPE1234F", "ravi.k@example.org", "4111 1111 1111 1111"]:
        assert real not in sent                                   # nothing real reached "Gemini"
    assert "Person_1" in sent
    reply = r.json()["choices"][0]["message"]["content"]
    assert reply == f"You said: {msg}. Thanks, Ravi Kumar!"       # everything restored, even "PERSON 1"
    assert r.headers["x-veil-masked"] == "4"


def test_veil_uses_its_own_gemini_key_and_the_right_path():
    fake = FakeGemini()
    chat(make(fake), "hello")
    assert fake.requests[0]["auth"] == "Bearer GEMINI-KEY-FOR-TESTS"
    assert fake.requests[0]["path"] == "/v1beta/openai/chat/completions"


def test_conversation_history_is_masked_consistently():
    fake = FakeGemini(reply="ok")
    client = make(fake)
    client.post("/v1/chat/completions", json={"model": "m", "messages": [
        {"role": "user", "content": "Ravi Kumar called Meera Iyer."},
        {"role": "assistant", "content": "What did Ravi Kumar want?"},
        {"role": "user", "content": "Ask Meera Iyer."}]})
    msgs = [m["content"] for m in fake.requests[0]["body"]["messages"]]
    assert msgs == ["Person_1 called Person_2.", "What did Person_1 want?", "Ask Person_2."]


def test_content_given_as_a_list_of_parts_is_masked_too():
    fake = FakeGemini()
    r = chat(make(fake), [{"type": "text", "text": "Ravi Kumar here"}])
    assert fake.requests[0]["body"]["messages"][1]["content"][0]["text"] == "Person_1 here"
    assert "Ravi Kumar here" in r.json()["choices"][0]["message"]["content"]


def test_switched_off_label_reaches_gemini_unchanged():
    fake = FakeGemini(reply="ok")
    chat(make(fake, masked=frozenset(LABEL_NAMES) - {"ORG"}), "Ravi Kumar at Kestrel Bank")
    assert fake.requests[0]["body"]["messages"][1]["content"] == "Person_1 at Kestrel Bank"


def test_gemini_errors_are_passed_on_plainly():
    r = chat(make(FakeGemini(status=429)), "hello")
    assert r.status_code == 429
    assert r.json()["error"]["message"] == "quota exceeded"


def test_unreachable_gemini_is_a_502_with_the_reason():
    def boom(request):
        raise httpx.ConnectError("no route to host")
    cfg = Config("https://fake.test", "k", None, MaskSettings())
    r = chat(TestClient(create_app(FakeDetector(), cfg, httpx.MockTransport(boom))), "hi")
    assert r.status_code == 502 and "no route to host" in r.json()["error"]["message"]


def test_access_key_is_required_when_set():
    client = make(FakeGemini(), access_key="let-me-in")
    assert chat(client, "hi").status_code == 401
    r = client.post("/v1/chat/completions", headers={"Authorization": "Bearer let-me-in"},
                    json={"model": "m", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200


@pytest.mark.parametrize("body, status", [({"model": "m"}, 400), ({"model": "m", "messages": "hi"}, 400)])
def test_bad_requests_get_clear_errors(body, status):
    r = make(FakeGemini()).post("/v1/chat/completions", json=body)
    assert r.status_code == status and r.json()["error"]["message"]


def test_invented_stand_ins_are_left_and_not_guessed():
    r = chat(make(FakeGemini(reply="Person_1 and Person_9")), "Ravi Kumar")
    assert r.json()["choices"][0]["message"]["content"] == "Ravi Kumar and Person_9"


# ---------- streaming (D-022) ----------

class FakeStreamingGemini(FakeGemini):
    """Answers with Server-Sent Events, splitting its reply into small pieces (stand-ins get cut in two)."""
    def __init__(self, piece=3, status=200, broken=False):
        super().__init__(status=status)
        self.piece, self.broken = piece, broken

    def __call__(self, request):
        body = json.loads(request.content)
        self.requests.append({"body": body})
        if self.status != 200:
            return httpx.Response(self.status, json={"error": {"message": "quota exceeded"}})
        text = f"Dear Person_1, your PAN {self.pan(body)} is noted. Bye PERSON 1."
        pieces = [text[i:i + self.piece] for i in range(0, len(text), self.piece)]
        events = [{"id": "c1", "object": "chat.completion.chunk", "model": body["model"],
                   "choices": [{"index": 0, "delta": {"content": p}, "finish_reason": None}]} for p in pieces]
        events.append({"id": "c1", "object": "chat.completion.chunk", "model": body["model"],
                       "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
        lines = "".join(f"data: {json.dumps(e)}\n\n" for e in events)
        if self.broken:
            lines = lines[: len(lines) // 2] + "data: {not json\n\n"
        return httpx.Response(200, content=(lines + "data: [DONE]\n\n").encode(),
                              headers={"content-type": "text/event-stream"})

    @staticmethod
    def pan(body):
        return re.search(r"[A-Z]{5}\d{4}[A-Z]", body["messages"][-1]["content"]).group(0)


def read_stream(r):
    events = [line[6:] for line in r.text.splitlines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    return "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c.get("choices")), chunks


@pytest.mark.parametrize("piece", [1, 2, 3, 7, 50])
def test_streamed_reply_is_restored_whatever_the_piece_size(piece):
    fake = FakeStreamingGemini(piece=piece)
    r = chat(make(fake), "I'm Ravi Kumar, PAN ABCPE1234F", stream=True)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    text, chunks = read_stream(r)
    assert text == "Dear Ravi Kumar, your PAN ABCPE1234F is noted. Bye Ravi Kumar."
    assert "Ravi Kumar" not in json.dumps(fake.requests[0]["body"])          # Gemini still saw only stand-ins
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


def test_streaming_error_before_the_first_piece_is_a_normal_error():
    r = chat(make(FakeStreamingGemini(status=429)), "hi", stream=True)
    assert r.status_code == 429 and r.json()["error"]["message"] == "quota exceeded"


def test_a_stream_that_breaks_midway_ends_with_an_error_event():
    r = chat(make(FakeStreamingGemini(broken=True)), "I'm Ravi Kumar, PAN ABCPE1234F", stream=True)
    last = [line for line in r.text.splitlines() if line.startswith("data: ")][-1]
    assert "error" in json.loads(last[6:])
