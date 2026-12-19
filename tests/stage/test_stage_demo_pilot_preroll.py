"""Before the recording starts the model is warmed, the first required clip is launched, and the output is looked at
until it is not black. Only then is the recording started; if the picture never comes up nothing is recorded."""
import io
import json
import random

import pytest
from PIL import Image

from stage import demo_pilot as dp

REQ = ["cube-a-4b", "cube-b-4b", "deer-4b", "city-4b"]
EXTRA = ["flower-8b"]


def jpeg(level):
    out = io.BytesIO()
    Image.new("RGB", (32, 18), (level, level, level)).save(out, "JPEG")
    return out.getvalue()


class Events:
    def __init__(self):
        self.seen = []


class FakeStage:
    """Records every command in `ev.seen`; the output is black until `lit_after` stills have been asked after the
    first launch (None: never lit)."""

    def __init__(self, ev, lit_after=1):
        self.ev, self.lit_after, self.playing, self.asked = ev, lit_after, {}, 0

    def post(self, cmds):
        for c in cmds:
            self.ev.seen.append(("cmd", c.get("cmd"), c.get("op")))
            if c.get("cmd") == "launch_cell":
                self.playing[str(c["layer"])] = {"cell": [0, c["column"]]}
        return True

    def live(self):
        return {"fps": 60.0, "transport": {"playing": self.playing}}

    def still(self):
        self.ev.seen.append(("still",))
        if not self.playing:
            return jpeg(0)
        self.asked += 1
        return jpeg(120) if self.lit_after is not None and self.asked >= self.lit_after else jpeg(0)


class Model:
    def __init__(self, ev, answer="1"):
        self.ev, self.answer = ev, answer

    def __call__(self, prompt, strict=False, choices=None):
        self.ev.seen.append(("ask",))
        if choices is not None:
            return dict(answer=choices[0] if self.answer == "1" else None, raw=self.answer, constrained=True)
        return self.answer


def make(ev, model, stage):
    lines = []
    p = dp.Pilot(REQ, EXTRA, model, stage.post, stage.live, layers=2, rng=random.Random(3), log=lines.append,
                 sleep=lambda s: None, settle=0.0)
    return p, lines


def clock():
    t = [0.0]

    def now():
        t[0] += 0.5
        return t[0]
    return now


# ---------------------------------------------------------------- looking at the output
def test_brightness_of_a_still():
    assert dp.frame_brightness(jpeg(0)) < dp.BLACK
    assert dp.frame_brightness(jpeg(120)) == pytest.approx(120, abs=3)
    assert dp.frame_brightness(None) is None and dp.frame_brightness(b"not a jpeg") is None


def test_wait_visible_returns_once_the_output_is_lit():
    seq = iter([None, jpeg(0), b"junk", jpeg(90)])
    ok, level = dp.wait_visible(lambda: next(seq), timeout=30, sleep=lambda s: None, clock=clock())
    assert ok and level > dp.BLACK


def test_wait_visible_gives_up_on_a_black_output():
    ok, level = dp.wait_visible(lambda: jpeg(0), timeout=5, sleep=lambda s: None, clock=clock())
    assert not ok and level < dp.BLACK


def test_wait_visible_survives_a_still_that_raises():
    def boom():
        raise OSError("404")
    ok, level = dp.wait_visible(boom, timeout=3, sleep=lambda s: None, clock=clock())
    assert not ok and level is None


# ---------------------------------------------------------------- the pre-roll
def test_preroll_puts_a_required_clip_on_screen_before_anything_else():
    ev = Events()
    st = FakeStage(ev)
    p, lines = make(ev, Model(ev), st)
    rec = p.preroll()
    assert rec["tick"] == 0 and rec["choice"] in REQ and rec["confirmed"] is True
    assert p.played == [rec["choice"]] and st.playing


def test_preroll_takes_the_models_pick_when_it_has_one():
    ev = Events()
    p, lines = make(ev, Model(ev, "1"), FakeStage(ev))
    rec = p.preroll()
    assert rec["forced"] is False and p.forced == []


def test_preroll_is_forced_when_the_model_refuses():
    ev = Events()
    p, lines = make(ev, Model(ev, "I'm sorry, I can't help with that."), FakeStage(ev))
    rec = p.preroll()
    assert rec["forced"] is True and rec["choice"] in REQ and p.played == [rec["choice"]]
    assert [json.loads(x)["tick"] for x in lines] == [0, 0]       # the refusal is logged too


def test_begin_take_starts_the_recording_only_after_the_picture_is_up():
    ev = Events()
    st = FakeStage(ev, lit_after=3)
    p, lines = make(ev, Model(ev), st)
    err = dp.begin_take(p, st.live, st.post, st.still, seconds=20, audio="off", sleep=lambda s: None, clock=clock())
    assert err == ""
    kinds = [e[1:] if e[0] == "cmd" else e[:1] for e in ev.seen]
    first_ask = kinds.index(("ask",))
    launch = kinds.index(("launch_cell", None))
    start = kinds.index(("rec", "start"))
    lit_still = [i for i, e in enumerate(ev.seen) if e == ("still",)][-1]
    assert first_ask < launch < lit_still < start                 # warm, launch, see the picture, then record
    assert kinds.count(("rec", "start")) == 1


def test_begin_take_records_nothing_when_the_output_stays_black():
    ev = Events()
    st = FakeStage(ev, lit_after=None)
    p, lines = make(ev, Model(ev), st)
    err = dp.begin_take(p, st.live, st.post, st.still, seconds=20, audio="off", sleep=lambda s: None, clock=clock(),
                        visible_timeout=5)
    assert "black" in err
    assert ("cmd", "rec", "start") not in ev.seen


def test_begin_take_refuses_a_slow_stage():
    ev = Events()
    st = FakeStage(ev)
    st.live = lambda: {"fps": 10.0, "transport": {"playing": st.playing}}
    p, lines = make(ev, Model(ev), st)
    err = dp.begin_take(p, st.live, st.post, st.still, seconds=20, audio="off", sleep=lambda s: None, clock=clock())
    assert "fps" in err and ("cmd", "rec", "start") not in ev.seen
