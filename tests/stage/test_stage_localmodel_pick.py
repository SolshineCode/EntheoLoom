"""stage.localmodel.Ollama.pick: an answer held to the menu's names by Ollama's structured output (`format`, a JSON
schema whose answer is an enum), with a plain-text fallback for an Ollama too old for a schema. A fake Ollama."""
import io
import urllib.error

import pytest

from stage import localmodel as lm

PLAN = lm.plan(16, 16.0, False)
IDS = ["cube-a-4b", "deer-4b", "do nothing"]


class FakeOllama:
    def __init__(self, version="0.40.21", replies=(), reject_format=False):
        self.version, self.replies, self.reject_format = version, list(replies), reject_format
        self.bodies = []

    def get(self, url, timeout):
        if self.version is None:
            raise OSError("no answer")
        return {"version": self.version}

    def post(self, url, body, timeout):
        self.bodies.append(body)
        if self.reject_format and isinstance(body.get("format"), dict):
            raise urllib.error.HTTPError(url, 400, "Bad Request", {}, io.BytesIO(b"{}"))
        return {"response": self.replies.pop(0) if self.replies else ""}


def client(fake):
    return lm.Ollama("lfm", post=fake.post, get=fake.get, lower=lambda: None)


def test_the_schema_is_an_enum_of_the_names():
    fake = FakeOllama(replies=['{"answer": "deer-4b"}'])
    got = client(fake).pick("which?", IDS, PLAN)
    fmt = fake.bodies[0]["format"]
    assert fmt["required"] == ["answer"] and fmt["properties"]["answer"]["enum"] == IDS
    assert got == dict(answer="deer-4b", raw='{"answer": "deer-4b"}', constrained=True)
    assert fake.bodies[0]["options"]["num_gpu"] == 0 and fake.bodies[0]["options"]["num_thread"] == PLAN.threads


@pytest.mark.parametrize("reply", ["I'm sorry, I can't help with that.", '{"answer": "banana"}', "", '{"x": 1}'])
def test_anything_outside_the_enum_is_rejected(reply):
    got = client(FakeOllama(replies=[reply])).pick("which?", IDS, PLAN)
    assert got["answer"] is None and got["constrained"] is True


@pytest.mark.parametrize("version, want", [("0.40.21", True), ("0.5.0", True), ("0.4.7", False), ("junk", False),
                                           (None, False)])
def test_schema_supported_by_version(version, want):
    assert lm.schema_supported(version) is want


def test_an_old_ollama_is_asked_in_plain_text():
    fake = FakeOllama(version="0.4.7", replies=["2"])
    got = client(fake).pick("which?", IDS, PLAN)
    assert got == dict(answer=None, raw="2", constrained=False) and "format" not in fake.bodies[0]


def test_a_server_that_refuses_the_schema_falls_back_for_good():
    fake = FakeOllama(version=None, replies=["1", "3"], reject_format=True)
    c = client(fake)
    assert c.pick("which?", IDS, PLAN)["constrained"] is False
    assert c.pick("which?", IDS, PLAN)["constrained"] is False
    assert sum(isinstance(b.get("format"), dict) for b in fake.bodies) == 1
