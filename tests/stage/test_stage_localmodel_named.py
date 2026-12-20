"""stage.localmodel: a pick by NAME, held to the menu by Ollama's structured output (a JSON schema whose answer is an
enum of the menu's names), with a plain-text fallback for an Ollama too old for a schema. Clip descriptions from a
thumbnail. A fake Ollama throughout: nothing here talks to a real server."""
import io
import json
import urllib.error

import pytest

from stage import localmodel as lm

PLAN = lm.plan(16, 16.0, False)
IDS = ["bead-eagles", "lotus-8b", "do nothing"]


class FakeOllama:
    """`version`: what /api/version says (None: it does not answer). `replies`: the `response` texts, in order."""

    def __init__(self, version="0.40.21", replies=(), reject_format=False):
        self.version, self.replies, self.reject_format = version, list(replies), reject_format
        self.bodies, self.gets = [], []

    def get(self, url, timeout):
        self.gets.append(url)
        if self.version is None:
            raise OSError("no answer")
        return {"version": self.version}

    def post(self, url, body, timeout):
        self.bodies.append(body)
        if self.reject_format and isinstance(body.get("format"), dict):
            raise urllib.error.HTTPError(url, 400, "Bad Request", {}, io.BytesIO(b'{"error":"invalid format"}'))
        return {"response": self.replies.pop(0) if self.replies else ""}


def client(fake):
    return lm.Ollama("lfm", post=fake.post, get=fake.get, lower=lambda: None)


def test_the_schema_sent_holds_exactly_the_menus_names():
    fake = FakeOllama(replies=['{"answer": "lotus-8b"}'])
    got = client(fake).pick("which?", IDS, PLAN)
    fmt = fake.bodies[0]["format"]
    assert fmt["type"] == "object" and fmt["required"] == ["answer"]
    assert fmt["properties"]["answer"]["enum"] == IDS
    assert got == dict(answer="lotus-8b", raw='{"answer": "lotus-8b"}', constrained=True)
    assert fake.bodies[0]["options"]["num_gpu"] == 0           # still on the processor, few threads
    assert fake.bodies[0]["options"]["num_thread"] == PLAN.threads


@pytest.mark.parametrize("reply", ['{"answer": "banana"}', '{"answer": 1}', '{"move": "lotus-8b"}', "lotus-8b",
                                   "", '{"answer": "LOTUS-8B "}'])
def test_an_answer_outside_the_enum_is_rejected(reply):
    got = client(FakeOllama(replies=[reply])).pick("which?", IDS, PLAN)
    assert got["answer"] is None and got["constrained"] is True and got["raw"] == reply


def test_an_old_ollama_is_detected_and_asked_in_plain_text():
    fake = FakeOllama(version="0.4.7", replies=["2"])
    got = client(fake).pick("which?", IDS, PLAN)
    assert "format" not in fake.bodies[0]
    assert got == dict(answer=None, raw="2", constrained=False)       # the caller parses it as before


def test_the_version_is_asked_once():
    fake = FakeOllama(replies=['{"answer": "lotus-8b"}'] * 3)
    c = client(fake)
    for _ in range(3):
        c.pick("which?", IDS, PLAN)
    assert len(fake.gets) == 1


def test_a_server_that_refuses_the_schema_falls_back_for_good():
    fake = FakeOllama(version=None, replies=["lotus-8b", "1"], reject_format=True)
    c = client(fake)
    got = c.pick("which?", IDS, PLAN)
    assert got == dict(answer=None, raw="lotus-8b", constrained=False)
    c.pick("which?", IDS, PLAN)
    assert [isinstance(b.get("format"), dict) for b in fake.bodies] == [True, False, False]


@pytest.mark.parametrize("v,ok", [("0.5.0", True), ("0.40.21", True), ("1.2.3-rc1", True), ("0.4.7", False),
                                  ("0.3.14", False), ("weird", False)])
def test_schema_support_by_version(v, ok):
    assert lm.schema_supported(v) is ok


def test_a_clip_description_comes_from_one_picture_and_is_short():
    fake = FakeOllama(replies=["  Golden beaded eagles\nspreading their wings over a dark ground, slowly.  "])
    text = client(fake).describe(b"\xff\xd8jpeg", PLAN)
    body = fake.bodies[0]
    assert len(body["images"]) == 1 and body["options"]["num_gpu"] == 0
    assert "\n" not in text and 0 < len(text) <= lm.DESC_MAX


def test_a_description_of_a_huge_picture_is_not_asked():
    fake = FakeOllama()
    assert client(fake).describe(b"x" * (lm.STILL_MAX + 1), PLAN) is None and fake.bodies == []
