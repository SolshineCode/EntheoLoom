"""MIDI learn on a generator clip's own controls (clip/.../gen/<name>), the paths the panel's sliders carry."""
import pytest

from stage import effects as fx
from stage import midi as sm
from test_stage_midi import Rig, learn

PATH = "clip/0/0/0/gen/octaves"


@pytest.fixture
def cell(tmp_path):
    r = Rig(tmp_path)
    r.cmd(dict(cmd="slot_set", deck=0, layer=0, column=0, clip=fx.gen_clip("noise")))
    yield r
    r.close()


def base(r):
    return r.eng.comp.slot(0, 0, 0).gen.base("octaves")


def span():
    p = next(q for q in fx.GENERATORS["noise"]["params"] if q.name == "octaves")
    return p.lo, p.hi


@pytest.mark.parametrize("target", [PATH, "selected_clip/gen/octaves", "selected_clip/gen/speed"])
def test_a_generator_control_is_a_midi_target(target):
    assert sm.target_kind(target) == "continuous"


def test_a_selected_clip_generator_control_reads_as_a_generator_control():
    assert sm.target_label("selected_clip/gen/octaves") == "Selected clip generator: octaves"


def test_a_knob_learned_on_a_generator_control_moves_it(cell):
    bid = learn(cell, PATH, "cc", 30, 64)
    assert cell.errors() == []
    cell.cmd(dict(cmd="midi_edit", id=bid, pickup=False))
    lo, hi = span()
    cell.cc(30, 127)
    assert base(cell) == pytest.approx(hi)
    cell.cc(30, 0)
    assert base(cell) == pytest.approx(lo)


def test_every_control_of_every_generator_can_be_learned():
    bad = [f"clip/0/0/0/gen/{p.name}" for g in fx.GENERATORS.values() for p in g["params"]
           if not sm.valid_target(f"clip/0/0/0/gen/{p.name}")]
    assert bad == []


def test_a_selected_clip_binding_moves_the_selected_generator_control(cell):
    cell.cmd(dict(cmd="select", layer=0, cell=[0, 0, 0]))
    bid = learn(cell, "selected_clip/gen/octaves", "cc", 31, 64)
    cell.cmd(dict(cmd="midi_edit", id=bid, pickup=False))
    cell.cc(31, 127)
    assert cell.errors() == []
    assert base(cell) == pytest.approx(span()[1])


def test_a_generator_control_and_the_clip_control_of_the_same_name_read_differently():
    a, b = sm.target_label("selected_clip/speed"), sm.target_label("selected_clip/gen/speed")
    assert a != b and "speed" in b and "generator" in b.lower()


def test_control_names_with_digits_get_a_readable_label():
    assert sm.target_label("selected_clip/gen/r1") != "selected_clip/gen/r1"


def test_every_model_control_can_be_learned():
    bank = fx.GEN_SPECS[fx.MODEL_BANK]["params"]                # the model bank is not one of fx.GENERATORS
    assert bank and all(sm.valid_target(f"selected_clip/gen/{p.name}") for p in bank)
