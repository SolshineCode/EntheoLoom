"""The demo pilot asks by NAME with the answer held to the menu by a schema (the default), so a refusal or any free
text cannot become a pick; --no-constrained keeps the numbered, plain-text path. A fake Ollama behind OllamaAsk."""
import json
import random

from stage import demo_pilot as dp
from stage import localmodel as lm

REQ = ["cube-a-4b", "cube-b-4b", "deer-4b", "city-4b"]
EXTRA = ["flower-8b"]


class FakeStage:
    def __init__(self):
        self.playing, self.posted = {}, []

    def post(self, cmds):
        self.posted.append(list(cmds))
        for c in cmds:
            if c.get("cmd") == "launch_cell":
                self.playing[str(c["layer"])] = {"cell": [0, c["column"]]}
        return True

    def live(self):
        return {"fps": 60.0, "transport": {"playing": self.playing}}


class FakeOllama:
    """/api/generate: under a schema it answers the enum entry `pick(enum)` gives; in plain text it says `text`."""

    def __init__(self, pick=lambda enum: enum[-1], text="I'm sorry, I can't help with that."):
        self.pick, self.text, self.bodies = pick, text, []

    def get(self, url, timeout):
        return {"version": "0.40.21"}

    def post(self, url, body, timeout):
        self.bodies.append(body)
        fmt = body.get("format")
        if isinstance(fmt, dict):
            return {"response": json.dumps({"answer": self.pick(fmt["properties"]["answer"]["enum"])})}
        return {"response": self.text}


def asker(fake):
    a = dp.OllamaAsk.__new__(dp.OllamaAsk)
    a.lm, a.model = lm, "lfm"
    a.client = lm.Ollama("lfm", post=fake.post, get=fake.get, lower=lambda: None)
    a.plan = lm.plan(16, 16.0, False)
    return a


def make(ask, **kw):
    st, lines = FakeStage(), []
    p = dp.Pilot(REQ, EXTRA, ask, st.post, st.live, layers=2, rng=random.Random(5), log=lines.append,
                 sleep=lambda s: None, settle=0.0, force_after=99, **kw)
    return p, st, lines


def test_constrained_is_the_default_and_the_enum_is_the_menu():
    fake = FakeOllama()
    p, st, lines = make(asker(fake))
    assert p.constrained is True
    p.tick(1, ticks_left=99)
    rec = json.loads(lines[-1])
    assert fake.bodies[0]["format"]["properties"]["answer"]["enum"] == rec["menu"]
    assert rec["choice"] == rec["menu"][-1] and rec["skipped"] is False and rec["constrained"] is True
    prompt = fake.bodies[0]["prompt"]
    assert all(name in prompt for name in rec["menu"]) and "1." not in prompt


def test_a_model_that_refuses_in_text_still_picks_under_the_schema():
    fake = FakeOllama(pick=lambda enum: enum[0])                   # the same fake says "I'm sorry" in plain text
    p, st, lines = make(asker(fake))
    for i in range(4):
        p.tick(i + 1, ticks_left=99)
    recs = [json.loads(x) for x in lines]
    assert all(not r["skipped"] for r in recs) and not any(r["forced"] for r in recs)


def test_no_constrained_keeps_the_numbered_text_path():
    fake = FakeOllama()
    p, st, lines = make(asker(fake), constrained=False)
    p.tick(1, ticks_left=99)
    rec = json.loads(lines[-1])
    assert "format" not in fake.bodies[0] and rec["skipped"] is True     # "I'm sorry ..." is not an answer


def test_an_answer_the_pilot_did_not_offer_is_rejected():
    def sneaky(prompt, strict=False, choices=None):
        return dict(answer="not-on-the-menu", raw="{}", constrained=True)
    p, st, lines = make(sneaky)
    p.tick(1, ticks_left=99)
    assert json.loads(lines[-1])["skipped"] is True and st.posted == []


def test_the_command_has_a_no_constrained_switch():
    assert dp.parse_args(["--clips", "a", "--out", "x.mp4"]).constrained is True
    assert dp.parse_args(["--clips", "a", "--out", "x.mp4", "--no-constrained"]).constrained is False
