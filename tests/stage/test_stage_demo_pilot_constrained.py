"""The demo pilot's constrained answers (on by default): options by NAME, the model held to them by a schema, and the
plain-text path kept for an Ollama too old for one."""
import json
import random

from stage import demo_pilot as dp

REQ = ["cube-a-4b", "cube-b-4b", "deer-4b", "city-4b"]
EXTRA = ["flower-8b", "lotus-8b"]


class FakeStage:
    def __init__(self):
        self.posted, self.playing = [], {}

    def post(self, cmds):
        self.posted.append(list(cmds))
        for c in cmds:
            if c.get("cmd") == "launch_cell":
                self.playing[str(c["layer"])] = {"cell": [0, c["column"]]}
        return True

    def live(self):
        return {"fps": 60.0, "transport": {"playing": self.playing}}


class NamedModel:
    """A fake of the model behind a schema: `choose(choices)` says which name it returns (or any text)."""

    def __init__(self, choose, constrained=True):
        self.choose, self.constrained, self.calls = choose, constrained, []

    def __call__(self, prompt, strict=False, choices=None):
        self.calls.append(dict(prompt=prompt, strict=strict, choices=choices))
        if choices is None:
            return "1"
        ans = self.choose(choices)
        if not self.constrained:
            return dict(answer=None, raw=ans, constrained=False)
        return dict(answer=ans if ans in choices else None, raw=json.dumps({"answer": ans}), constrained=True)


def make(model, **kw):
    st, lines = FakeStage(), []
    p = dp.Pilot(REQ, EXTRA, model, st.post, st.live, layers=2, rng=random.Random(5), log=lines.append,
                 sleep=lambda s: None, settle=0.0, **kw)
    return p, st, lines


def test_constrained_is_the_default_and_offers_names_not_numbers():
    m = NamedModel(lambda ch: ch[0])
    p, st, lines = make(m, force_after=99)
    assert p.constrained is True
    p.tick(1, ticks_left=99)
    rec = json.loads(lines[-1])
    assert m.calls[0]["choices"] == rec["menu"]                  # the enum is exactly the menu's names
    prompt = m.calls[0]["prompt"]
    assert "1." not in prompt and "number" not in prompt.lower()
    assert all(name in prompt for name in rec["menu"])
    assert rec["choice"] == rec["menu"][0] and rec["constrained"] is True


def test_the_enum_includes_do_nothing_once_something_shows():
    m = NamedModel(lambda ch: "do nothing" if "do nothing" in ch else ch[0])
    p, st, lines = make(m, force_after=99)
    p.tick(1, ticks_left=99)
    p.tick(2, ticks_left=98)
    assert "do nothing" in m.calls[-1]["choices"] and json.loads(lines[-1])["choice"] == "do nothing"


def test_an_out_of_enum_answer_is_rejected_then_skipped():
    m = NamedModel(lambda ch: "banana")
    p, st, lines = make(m, force_after=99)
    p.tick(1, ticks_left=99)
    rec = json.loads(lines[-1])
    assert len(m.calls) == 2 and rec["pick"] is None and rec["skipped"] is True and st.posted == []


def test_an_answer_the_pilot_did_not_offer_is_rejected_even_if_the_client_passes_it():
    def sneaky(prompt, strict=False, choices=None):
        return dict(answer="city-4b-not-offered", raw="x", constrained=True)
    p, st, lines = make(sneaky, force_after=99)
    p.tick(1, ticks_left=99)
    assert json.loads(lines[-1])["skipped"] is True


def test_the_fallback_parses_plain_text_as_before():
    m = NamedModel(lambda ch: f"I pick {ch[1]}", constrained=False)
    p, st, lines = make(m, force_after=99)
    p.tick(1, ticks_left=99)
    rec = json.loads(lines[-1])
    assert rec["choice"] == rec["menu"][1] and rec["constrained"] is False


def test_the_old_numbered_menu_is_still_there_when_switched_off():
    calls = []

    def old(prompt, strict=False):
        calls.append(prompt)
        return "2"
    p, st, lines = make(old, force_after=99, constrained=False)
    p.tick(1, ticks_left=99)
    assert "1." in calls[0] and json.loads(lines[-1])["pick"] == 2


def test_a_model_that_names_required_clips_needs_no_forcing():
    m = NamedModel(lambda ch: next((c for c in ch if c in REQ), ch[0]))
    p, st, lines = make(m)
    rep = p.run(ticks=len(REQ) + 1, interval=0.0)
    assert rep.missing == [] and rep.forced == []


def test_the_command_has_a_switch_for_it():
    assert dp.parse_args(["--clips", "a", "--out", "x.mp4"]).constrained is True
    assert dp.parse_args(["--clips", "a", "--out", "x.mp4", "--no-constrained"]).constrained is False


def test_ollama_ask_passes_the_choices_through():
    class Client:
        def __init__(self):
            self.seen = []

        def pick(self, prompt, ids, plan, temperature=0.0):
            self.seen.append((prompt, list(ids)))
            return dict(answer=ids[0], raw="{}", constrained=True)

        def complete(self, prompt, plan, temperature=0.2):
            return "1"
    a = dp.OllamaAsk.__new__(dp.OllamaAsk)
    a.client, a.plan = Client(), None
    assert a("p", choices=["x", "y"])["answer"] == "x" and a.client.seen == [("p", ["x", "y"])]
    assert a("p") == "1"
