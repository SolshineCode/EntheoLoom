"""The co-pilot's clip descriptions (setting `describe`, off by default): with source "local" and `describe` on, the local
model's menu lines carry a short description of each idea's clips, made once from the clip's thumbnail and cached
beside it (stage.clipdesc). No picture is sent per pick once a clip has its description."""
import json

import pytest

from stage import copilot as cp
from stage import localmodel as lm

OPTIONS = [dict(n=1, label="Column 2: Bead Eagles", where="column 2", energy=0.7, kinds=["cue_column"], clip_ids=["id-e"]),
           dict(n=2, label="Column 3: Lotus", where="column 3", energy=0.2, kinds=["cue_column"], clip_ids=["id-l"])]
CONTEXT = dict(ask="pick", via="local", energy=0.3, phase="break", options=OPTIONS)


class Model:
    def __init__(self):
        self.asked, self.described, self.last_error = [], [], ""

    def choose(self, state, moves, request, plan):
        self.asked.append(list(moves))
        return 1

    def describe(self, jpeg, plan):
        self.described.append(jpeg)
        return {b"\xff\xd8e": "golden eagles", b"\xff\xd8l": "a pink lotus"}[jpeg]


def folders(tmp_path):
    out = {}
    for cid, slug, thumb in (("id-e", "bead-eagles", b"\xff\xd8e"), ("id-l", "lotus", b"\xff\xd8l")):
        d = tmp_path / slug
        d.mkdir()
        (d / f"{slug}.jpg").write_bytes(thumb)
        out[cid] = d
    return out.get


def picker(model, **kw):
    return lm.LocalPicker(client=lambda name: model, tags=lambda: [lm.DEFAULT_MODEL], logical=lambda: 16, ram=lambda: 16.0,
                          battery=lambda: False, thread=False, **kw)


def ask(p):
    got = []
    p.ask(CONTEXT, got.append)
    return got[0]


def test_describe_is_a_setting_and_off_by_default():
    c = cp.CoPilot()
    assert c.describe is False and c.packet()["describe"] is False
    assert cp.clean_config(dict(on=True, describe=True)) == dict(on=True, describe=True)
    with pytest.raises(ValueError):
        cp.clean_config(dict(on=True, describe="yes"))
    c.configure(dict(on=True, describe=True))
    assert c.packet()["describe"] is True


def test_off_the_menu_has_no_descriptions_and_no_picture_is_sent(tmp_path):
    m = Model()
    p = picker(m, clip_folder=folders(tmp_path))
    assert p.describe is False
    assert ask(p) == dict(pick=2, why="")
    assert m.described == [] and "golden eagles" not in " ".join(m.asked[0])


def test_on_the_menu_carries_descriptions_made_once(tmp_path):
    m = Model()
    p = picker(m, clip_folder=folders(tmp_path))
    p.describe = True
    ask(p)
    assert m.asked[0] == ["Column 2: Bead Eagles (golden eagles), energy 0.7", "Column 3: Lotus (a pink lotus), energy 0.2"]
    ask(p)
    assert len(m.described) == 2                                # cached beside each clip: one picture per clip, ever
    side = json.loads((tmp_path / "bead-eagles" / "bead-eagles.desc.json").read_text("utf-8"))
    assert side["model"] == lm.DEFAULT_MODEL and side["description"] == "golden eagles"


def test_a_model_without_vision_or_no_folder_still_picks(tmp_path):
    class Blind(Model):
        describe = None
    m = Blind()
    p = picker(m, clip_folder=lambda cid: None)
    p.describe = True
    assert ask(p) == dict(pick=2, why="")
    assert m.asked[0][0] == "Column 2: Bead Eagles, energy 0.7"


def test_the_copilot_tells_the_model_which_clips_an_idea_holds():
    s = dict(cells=[[0, 1, "id-e", "Bead Eagles"], [1, 1, "id-l", "Lotus"]])
    assert cp.clip_ids_for(dict(cells=[(0, 1), (1, 1)]), s) == ["id-e", "id-l"]
    assert cp.clip_ids_for(dict(cells=[(3, 3)]), s) == []


def test_the_engine_hands_clip_ids_and_switches_describe_with_the_setting(tmp_path):
    from tests.stage.test_stage_copilot_local import Analyzer, T, fill, run
    from stage import engine as se
    from stage.clock import Clock
    now, an = T(), Analyzer()
    (tmp_path / "lib").mkdir()
    eng = se.Engine(tmp_path / "lib", tmp_path / "state", analyzer=an, clock=Clock(bpm=120.0, now=now), now=now)
    eng.now, eng.an = now, an
    try:
        m = Model()
        p = picker(m)
        eng.attach_local_model(p)
        assert callable(p.clip_folder) and p.clip_folder("no-such-id") is None
        seen = []
        eng.copilot_local = lambda ctx, done: (seen.append(ctx), done(None))
        fill(eng)
        eng.submit(dict(cmd="copilot", on=True, every_bars=4, source="local", describe=True), source="panel")
        run(eng, 3.0)
        assert seen and all(o["clip_ids"] and all(c.startswith("c") for c in o["clip_ids"]) for o in seen[0]["options"])
        assert p.describe is True and eng.live()["copilot"]["describe"] is True
        eng.submit(dict(cmd="copilot", on=True, describe=False), source="panel")
        run(eng, 1.5)
        assert p.describe is False
    finally:
        eng.close()
