"""The demo page and its endpoint (D-028): real detail pairs for the page, limits, and nothing private in logs."""

import json
import logging
from datetime import date

import httpx
import pytest
from fastapi.testclient import TestClient

from test_server import FakeDetector, FakeGemini
from veil import demo
from veil.demo import MAX_CHARS, PER_VISITOR, DailyLimits
from veil.masking import Mapping, MaskSettings, restore, split_stand_ins
from veil.server import Config, create_app

TEXT = "I'm Ravi Kumar at Kestrel Bank, write to ravi.k@example.com. Thanks, Ravi Kumar"


def make(fake, replies=5, access_key="secret-key"):
    cfg = Config("https://fake-gemini.test/v1beta/openai", "GEMINI-KEY-FOR-TESTS", access_key, MaskSettings(), demo_replies=replies)
    return TestClient(create_app(FakeDetector(), cfg, httpx.MockTransport(fake)))


def send(client, text=TEXT, off=(), **headers):
    r = client.post("/demo/message", json={"text": text, "off": list(off)}, headers=headers)
    return r, [json.loads(x) for x in r.text.splitlines()] if r.status_code == 200 else r.json()


def real(parts): return "".join(p if isinstance(p, str) else p[1] for p in parts)
def written(parts): return "".join(p if isinstance(p, str) else p[0] for p in parts)


def test_page_and_its_files_are_served_with_a_strict_policy():
    c = make(FakeGemini())
    page = c.get("/")
    assert page.status_code == 200 and "Tell AI everything" in page.text
    assert "default-src 'none'" in page.headers["content-security-policy"]
    for part in page.text.split('"'):
        if part.startswith("/static/"):
            assert c.get(part).status_code == 200, part
    for js in demo.WEB.glob("*.js"):
        assert c.get(f"/static/{js.name}").status_code == 200
    everything = page.text + "".join(f.read_text() for f in [*demo.WEB.glob("*.js"), *demo.WEB.glob("*.css")])
    assert "googleapis.com" not in everything and "innerHTML" not in everything


def test_message_is_masked_for_gemini_and_both_versions_come_back():
    fake = FakeGemini()
    r, (first, second) = send(make(fake))
    sent = fake.requests[0]["body"]
    assert "Ravi" not in json.dumps(sent) and "Kestrel" not in json.dumps(sent)
    assert real(first["message"]) == TEXT and written(first["message"]) == sent["messages"][-1]["content"]
    assert first["hidden"] == 3 and second["back"] == 3
    assert "Ravi Kumar" in real(second["reply"]) and "Ravi" not in written(second["reply"])
    assert sent["model"] == demo.MODEL and r.headers["cache-control"] == "no-store"


def test_switched_off_labels_are_sent_as_typed():
    fake = FakeGemini()
    send(make(fake), off=["ORG"])
    text = fake.requests[0]["body"]["messages"][-1]["content"]
    assert "Kestrel Bank" in text and "Ravi" not in text


def test_the_servers_own_unmasked_labels_still_count():
    fake = FakeGemini()
    cfg = Config("https://x.test", "k", None, MaskSettings(masked=frozenset({"PERSON"})), demo_replies=5)
    send(TestClient(create_app(FakeDetector(), cfg, httpx.MockTransport(fake))))
    assert "ravi.k@example.com" in fake.requests[0]["body"]["messages"][-1]["content"]


def test_after_the_daily_total_masking_still_works_without_gemini():
    fake = FakeGemini()
    c = make(fake, replies=2)
    for i in range(3):
        _, lines = send(c, **{"x-forwarded-for": f"10.0.0.{i}"})
    assert len(fake.requests) == 2 and lines[0]["hidden"] == 3 and "used up" in lines[1]["problem"]


def test_replies_are_off_by_default():
    fake = FakeGemini()
    _, lines = send(make(fake, replies=0))
    assert fake.requests == [] and lines[0]["hidden"] == 3 and "isn’t set up" in lines[1]["problem"]
    assert Config("u", "k", None, MaskSettings()).demo_replies == 0


def test_visitor_limit_is_per_visitor():
    c = make(FakeGemini(), replies=0)
    for _ in range(PER_VISITOR):
        assert send(c, **{"x-forwarded-for": "10.0.0.1, 172.16.0.1"})[0].status_code == 200
    r, body = send(c, **{"x-forwarded-for": "10.0.0.1"})
    assert r.status_code == 429 and "tomorrow" in body["problem"]
    assert send(c, **{"x-forwarded-for": "10.0.0.2"})[0].status_code == 200


def test_counts_start_again_the_next_day():
    day = [date(2026, 1, 1)]
    lim = DailyLimits(1, today=lambda: day[0])
    assert lim.take_reply() and not lim.take_reply()
    day[0] = date(2026, 1, 2)
    assert lim.take_reply()


@pytest.mark.parametrize("body,status", [
    ({"text": "  "}, 400), ({"text": 5}, 400), ({}, 400), ([], 400), ({"text": "hi", "off": ["SALARY"]}, 400),
    ({"text": "hi", "off": [["ORG"]]}, 400), ({"text": "hi", "off": "ORG"}, 400),
    ({"text": "x" * (MAX_CHARS + 1)}, 413), ({"text": "x" * 50_000}, 413)])
def test_bad_messages_get_a_clear_problem(body, status):
    fake = FakeGemini()
    r = make(fake).post("/demo/message", json=body)
    assert r.status_code == status and r.json()["problem"] and fake.requests == []


@pytest.mark.parametrize("status,words", [(429, "free limit"), (503, "overloaded"), (400, "couldn’t answer")])
def test_gemini_errors_are_told_plainly_without_its_raw_text(status, words):
    _, lines = send(make(FakeGemini(status=status)))
    assert words in lines[1]["problem"] and "quota exceeded" not in lines[1]["problem"]


def test_logs_hold_no_message_text(caplog):
    with caplog.at_level(logging.DEBUG):
        send(make(FakeGemini()))
        send(make(FakeGemini(status=503)))
    assert "masked 3 values" in caplog.text
    for secret in ("Ravi", "Kestrel", "ravi.k", "GEMINI-KEY"):
        assert secret not in caplog.text


def test_the_gateway_still_needs_its_key():
    assert make(FakeGemini()).post("/v1/chat/completions", json={"messages": []}).status_code == 401


def test_split_agrees_with_restore():
    m = Mapping()
    a, b = m.stand_in_for("PERSON", "Ravi Kumar"), m.stand_in_for("PHONE", "+91 91622 95224")
    for text in (f"{a} on {b}.", f"person 1, Person_12 and {b.replace(' ', '')}", "nothing here", "", a):
        parts = split_stand_ins(text, m)
        assert real(parts) == restore(text, m)[0] and written(parts) == text
