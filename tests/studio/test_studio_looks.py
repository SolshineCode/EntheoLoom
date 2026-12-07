"""studio.looks: the look description format (JSON + GLSL), its validation, parameters and variations. No GL."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from loopkit import sidecar  # noqa: E402
from studio import looks as lk  # noqa: E402
from studio import palettes  # noqa: E402

FAMILIES = {"mandala", "tunnel", "flyover", "lines", "organic", "particles", "feedback"}


def test_at_least_twelve_looks_cover_every_family():
    names = lk.names()
    assert len(names) >= 12
    fams = {lk.load(n).family for n in names}
    assert FAMILIES <= fams, f"missing families {FAMILIES - fams}"
    assert any(lk.load(n).feedback for n in names)


@pytest.mark.parametrize("name", lk.names())
def test_each_look_is_well_formed(name):
    look = lk.load(name)
    assert look.name == name and look.title and look.description
    assert look.family in FAMILIES
    assert look.source.strip() and "look(" in look.source
    assert look.palette in palettes.names()
    assert look.beats and set(look.beats) <= {4, 8, 16}
    assert sidecar.clean_tags(list(look.tags)) == list(look.tags) and look.tags
    assert set(look.variation_axes) <= set(look.params) and look.variation_axes
    for p in look.params.values():
        assert p.kind in lk.KINDS
        assert p.lo <= p.default <= p.hi
        if p.kind in ("whole", "rate"):
            assert p.default == p.default  # finite
    assert look.supersample in (1, 2, 3)
    assert look.codec in ("hap", "hap_q")
    assert "pal_rate" in look.params and look.params["pal_rate"].kind == "rate"


def test_whole_params_upload_whole_and_rates_become_whole_cycles_per_loop():
    look = lk.load(lk.names()[0])
    vals = look.values({})
    for beats in (4, 8, 16):
        u = look.uniforms(vals, beats)
        for p in look.params.values():
            v = u["p_" + p.name]
            if p.kind in ("whole", "rate"):
                assert float(v).is_integer(), (p.name, v)


def test_values_clamp_and_round():
    look = _tiny_look()
    v = look.values({"spin": 99, "count": 3.7, "width": -5})
    assert v["spin"] == 2 and v["count"] == 4 and v["width"] == 0.001
    with pytest.raises(KeyError):
        look.values({"nope": 1})


def test_rates_are_cycles_per_bar():
    look = _tiny_look()
    u4 = look.uniforms(look.values({"spin": 0.5}), 4)
    u16 = look.uniforms(look.values({"spin": 0.5}), 16)
    assert u4["p_spin"] == 1 and u16["p_spin"] == 2


def test_variations_are_pure_functions_of_seed_inside_ranges():
    look = _tiny_look()
    a, b, c = look.variation(1), look.variation(1), look.variation(2)
    assert a == b and a != c
    assert a["width"] == look.params["width"].default or "width" in look.variation_axes
    for s in range(1, 60):
        v = look.variation(s)
        for name in look.variation_axes:
            p = look.params[name]
            assert p.lo <= v[name] <= p.hi
            if p.kind == "whole":
                assert float(v[name]).is_integer()
        for name in set(look.params) - set(look.variation_axes):
            assert v[name] == look.params[name].default


def test_metadata_for_a_ui_is_plain_json():
    look = lk.load(lk.names()[0])
    m = look.metadata()
    json.dumps(m)
    assert m["name"] == look.name and m["params"] and "variation_axes" in m


def _write(tmp_path, data, src="vec3 look(vec2 p, vec2 uv) { return vec3(0.0); }"):
    (tmp_path / "x.glsl").write_text(src)
    d = dict(dict(name="x", title="X", family="mandala", description="d", shader="x.glsl", palette="neon",
                  beats=[8], tags=["test"], variation_axes=["width"],
                  params={"width": {"min": 0.001, "max": 0.1, "default": 0.01}}), **data)
    (tmp_path / "x.json").write_text(json.dumps(d))
    return tmp_path / "x.json"


def _tiny_look():
    return lk.from_dict(dict(name="tiny", title="Tiny", family="mandala", description="d", shader=None,
                             source="vec3 look(vec2 p, vec2 uv) { return vec3(0.0); }", palette="neon", beats=[8],
                             tags=["test"], variation_axes=["count", "width"],
                             params={"spin": {"kind": "rate", "min": -2, "max": 2, "default": 0.25},
                                     "count": {"kind": "whole", "min": 3, "max": 12, "default": 6},
                                     "width": {"min": 0.001, "max": 0.1, "default": 0.01}}))


def test_loader_reads_a_json_and_its_shader(tmp_path):
    look = lk.load_path(_write(tmp_path, {}))
    assert look.name == "x" and "vec3 look" in look.source
    assert look.params["pal_rate"].kind == "rate"         # added when a look does not declare it


@pytest.mark.parametrize("bad", [
    {"family": "nope"},
    {"palette": "no-such"},
    {"beats": [5]},
    {"variation_axes": ["missing"]},
    {"params": {"width": {"min": 1, "max": 0, "default": 0.5}}},
    {"params": {"width": {"min": 0, "max": 1, "default": 2}}},
    {"params": {"width": {"kind": "weird", "min": 0, "max": 1, "default": 0.5}}},
    {"params": {"bad name": {"min": 0, "max": 1, "default": 0.5}}},
    {"name": "Bad Name"},
    {"shader": "../escape.glsl"},
    {"codec": "h264"},
])
def test_loader_refuses_bad_descriptions(tmp_path, bad):
    with pytest.raises(ValueError):
        lk.load_path(_write(tmp_path, bad))


def test_loader_refuses_a_shader_without_look(tmp_path):
    with pytest.raises(ValueError):
        lk.load_path(_write(tmp_path, {}, src="void main() {}"))
