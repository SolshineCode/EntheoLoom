"""Clip vision (opt-in, off by default): one short description per clip, made ONCE from its thumbnail by the local
vision model and kept beside the clip (<slug>.desc.json, with the model and the thumbnail's hash). The demo pilot's menu
then reads "name: description". No picture is sent on a tick."""
import json
import random

from stage import clipdesc as cd
from stage import demo_pilot as dp


def clip(lib, slug, thumb=b"\xff\xd8one"):
    d = lib / "clips" / slug
    d.mkdir(parents=True)
    (d / f"{slug}.loop.json").write_text(json.dumps({"thumbnail": f"{slug}.jpg"}), "utf-8")
    (d / f"{slug}.jpg").write_bytes(thumb)
    return d


class Describer:
    def __init__(self, text="golden eagles over dark ground"):
        self.text, self.seen = text, []

    def __call__(self, jpeg):
        self.seen.append(jpeg)
        return self.text


def test_vision_is_off_by_default():
    assert dp.parse_args(["--clips", "a", "--out", "x.mp4"]).vision is False
    assert dp.parse_args(["--clips", "a", "--out", "x.mp4", "--vision"]).vision is True
    assert dp.Pilot(["a"], [], lambda *a, **k: "1", lambda c: True).descriptions == {}


def test_a_description_is_made_once_and_cached_beside_the_clip(tmp_path):
    d = clip(tmp_path, "bead-eagles")
    m = Describer()
    assert cd.ensure(d, m, "vl-model") == "golden eagles over dark ground"
    side = json.loads((d / "bead-eagles.desc.json").read_text("utf-8"))
    assert side["model"] == "vl-model" and side["description"] == m.text and len(side["thumbnail_sha256"]) == 64
    assert cd.ensure(d, m, "vl-model") == m.text
    assert len(m.seen) == 1                                     # the cache is reused: one picture, ever


def test_a_new_thumbnail_makes_a_new_description(tmp_path):
    d = clip(tmp_path, "bead-eagles")
    m = Describer()
    cd.ensure(d, m, "vl-model")
    (d / "bead-eagles.jpg").write_bytes(b"\xff\xd8two")
    m.text = "eagles, now blue"
    assert cd.ensure(d, m, "vl-model") == "eagles, now blue" and len(m.seen) == 2


def test_another_model_makes_a_new_description(tmp_path):
    d = clip(tmp_path, "bead-eagles")
    m = Describer()
    cd.ensure(d, m, "vl-a")
    cd.ensure(d, m, "vl-b")
    assert len(m.seen) == 2


def test_cached_only_never_asks_the_model(tmp_path):
    d = clip(tmp_path, "bead-eagles")
    assert cd.cached(d, "vl-model") is None
    cd.ensure(d, Describer(), "vl-model")
    assert cd.cached(d, "vl-model") == "golden eagles over dark ground"


def test_no_thumbnail_or_a_failed_model_gives_no_description_and_no_sidecar(tmp_path):
    d = tmp_path / "clips" / "bare"
    d.mkdir(parents=True)
    assert cd.ensure(d, Describer(), "vl") is None
    e = clip(tmp_path, "eagles")
    assert cd.ensure(e, lambda jpeg: None, "vl") is None
    assert not (e / "eagles.desc.json").exists()


def test_descriptions_for_a_library(tmp_path):
    clip(tmp_path, "a")
    clip(tmp_path, "b", thumb=b"\xff\xd8b")
    m = Describer()
    got = cd.descriptions(tmp_path, ["a", "b", "missing"], m, "vl")
    assert set(got) == {"a", "b"} and len(m.seen) == 2


def test_description_is_one_short_line(tmp_path):
    d = clip(tmp_path, "a")
    text = cd.ensure(d, lambda jpeg: "Line one\nline two " + "x" * 400, "vl")
    assert "\n" not in text and len(text) <= cd.DESC_MAX


def test_the_menu_shows_descriptions_only_when_on():
    menu = [dp.Option("play", "bead-eagles"), dp.Option("nothing")]
    on = dp.prompt_named({}, menu, descriptions={"bead-eagles": "golden eagles"})
    off = dp.prompt_named({}, menu)
    assert "bead-eagles: golden eagles" in on
    assert "golden eagles" not in off and "bead-eagles" in off


def test_the_pilot_sends_no_picture_on_a_tick_and_keeps_names_as_the_enum():
    calls = []

    def model(prompt, strict=False, choices=None):
        calls.append((prompt, choices))
        return dict(answer=choices[0], raw="", constrained=True)
    st_posted = []
    p = dp.Pilot(["a", "b"], [], model, lambda c: st_posted.append(c) or True, rng=random.Random(1), log=lambda s: None,
                 sleep=lambda s: None, descriptions={"a": "red spiral", "b": "blue cube"})
    p.tick(1, ticks_left=9)
    prompt, choices = calls[0]
    assert set(choices) <= {"a", "b"}                            # names, never "a: red spiral"
    assert "red spiral" in prompt and "blue cube" in prompt
