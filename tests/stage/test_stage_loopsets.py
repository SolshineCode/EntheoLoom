"""Sets of loops (stage.loopsets) and the captured scenes' list (stage.bake.harvest). No graphics card."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stage import loopsets as LS  # noqa: E402
from stage.bake import harvest as H  # noqa: E402
from stage.model import Composition  # noqa: E402


def one(**kw):
    return dict(H.the_set("hands", dict(base="b1", accent="a1", hands="h1")), **kw)


def test_a_set_is_stored_listed_and_never_overwritten(tmp_path):
    a, b = LS.write(tmp_path, one()), LS.write(tmp_path, one(name="Second"))
    assert a == "hands-120" and b == "hands-120-2" and [d["id"] for d in LS.listed(tmp_path)] == [a, b]
    assert LS.get(tmp_path, a)["layers"][1]["listens"]["source"] == "low"
    assert LS.listed(tmp_path, has=lambda i: i != "h1")[0]["missing"] == 1
    (tmp_path / "sets" / "broken.json").write_text("{")
    assert len(LS.listed(tmp_path)) == 2


@pytest.mark.parametrize("bad", [dict(format="x"), dict(id="../up"), dict(layers=[]), dict(layers=[dict(clip_id="a", blend="nope")]), dict(bpm=5000)])
def test_a_bad_set_is_refused(bad, tmp_path):
    with pytest.raises(ValueError):
        LS.write(tmp_path, one(**bad))
    with pytest.raises(ValueError):
        LS.get(tmp_path, "../../secret")


def test_one_tap_is_ordinary_commands_that_the_composition_takes():
    comp = Composition.new()
    col = LS.free_column(comp, [0, 1, 2])
    done = []
    for c in LS.commands(LS.clean(one()), [0, 1, 2], col):
        if c["cmd"] == "slot_from_library":
            c = dict(cmd="slot_set", deck=0, layer=c["layer"], column=col, clip=dict(id=c["clip_id"], name=c["clip_id"], beats=16, frames=240))
        if c["cmd"] != "launch_cell":
            comp.apply(c)
        done.append(c["cmd"])
    assert done.count("launch_cell") == 3 and comp.layers[1].blend == "add"
    slot = comp.decks[0].slots[(1, col)]
    assert slot.bank.base("opacity") == 0.0 and slot.bank.to_json()["opacity"]["drivers"][0]["source"] == "low"
    assert LS.free_column(comp, [0, 1, 2]) != col


def test_the_captured_scenes_are_what_was_asked_for():
    names = set(H.SCENES) - {"blocks-corner-calm"}
    assert {"blocks-front", "blocks-corner", "jaguar-pixel-front", "jaguar-pixel-corner", "jaguar-stone-front", "jaguar-stone-corner", "bricks-plain", "bricks-jaguar-pixel", "bricks-jaguar-stone", "hands"} == names
    for n in names:
        for size, wh, fps in (("full", (1920, 1080), 60), ("small", (852, 480), 30)):
            for part, r in H.recipes(n, size):
                assert r.size == wh and r.fps == fps and r.bpm == 120 and not r.private and r.licence and r.credits
                assert r.alpha == (n.startswith("bricks") or part == "hands") and r.frames() == r.beats * fps // 2
    assert "jaguar" not in str(H.recipes("hands", "full")[0][1].params) and H.SCENES["blocks-front"]["beats"] == 8
    vram = sum(r.frames() * 852 * 480 * (1.0 if r.alpha else 0.5) for p, r in H.recipes("hands", "small") if p != "whole") / 2 ** 20
    assert vram < 200, "the hands' set must fit the tablet's 224 MB of clip memory"
