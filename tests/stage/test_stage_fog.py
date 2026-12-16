"""Smoke and fog 3D morph style (mode 10, kind fog3d): pure tests (no GL).

Covers control wiring, clean/validated parameters, Lean vs Full frame-budget paths, anchor reach and
alignment uniforms, Full show and Theme show selection, UI metadata, and shader contracts.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from stage import anchors as an  # noqa: E402
from stage import effects as fx  # noqa: E402
from stage import model as md  # noqa: E402
from stage import morph  # noqa: E402
from stage import showpilot as sp  # noqa: E402
from stage import themeshow as ts  # noqa: E402
from stage.render import morphs  # noqa: E402
from stage.render import shaders  # noqa: E402

from test_stage_engine import comp, env, errors, run, send  # noqa: E402,F401
from test_stage_meshes import cube_glb  # noqa: E402
from test_stage_showpilot import Sim, loud, state  # noqa: E402


def _vals(**kw):
    return dict({q.name: q.default for q in fx.MODEL["params"]}, **kw)


# ---------------------------------------------------------------- 1. control wiring & UI naming
def test_fog_is_an_additional_morph_style_leaving_existing_ones_unchanged():
    assert morph.MODES[:10] == ("reform", "melt", "unfold", "evert", "hollow", "flat", "pivot", "nest", "smoke", "mercury")
    assert morph.FOG_MODE == 10
    assert morph.MODES[morph.FOG_MODE] == "fog"
    assert morph.KINDS["fog3d"] == morph.FOG_MODE
    assert morph.is_fog(10) and not morph.is_fog(8) and not morph.is_fog(9)
    assert not morph.is_fog(None) and not morph.is_fog(True) and not morph.is_fog("bad")
    # fog is a 3D volumetric distance-field mode, not a 2D picture-based perception mode
    assert not morph.is_percept(morph.FOG_MODE)
    assert morph.is_percept(8) and not morph.is_percept(9)
    # transition kind is registered and validated
    assert "fog3d" in md.TRANSITIONS
    assert md.clean_transition(dict(kind="fog3d", beats=6))["kind"] == "fog3d"
    # morph_mode control reaches mode 10 and existing controls stay intact
    by = {q.name: q for q in fx.MODEL["params"]}
    assert (by["morph_mode"].lo, by["morph_mode"].hi, by["morph_mode"].kind) == (0, 10, "int")
    assert morph.parse(dict(models=["model:a", "model:b"], pos=0.5, mode=10))["mode"] == 10
    # ready-made preset exists
    presets = {p["id"]: p for p in fx.GEN_PRESETS["model"]}
    assert "morph_fog" in presets
    assert presets["morph_fog"]["values"]["morph_mode"] == 10
    assert "fog" in presets["morph_fog"]["label"].lower()


def test_fog_has_clear_ui_name_and_assistant_docs():
    state_js = (ROOT / "stage" / "panel" / "state.js").read_text("utf-8")
    gen_js = (ROOT / "stage" / "panel" / "gen_list.js").read_text("utf-8")
    assert "'fog3d'" in state_js and "fog3d: '3D fog'" in state_js
    assert "10 fog" in gen_js
    from stage import assistant as ast
    assert "fog3d" in (ROOT / "stage" / "assistant.py").read_text("utf-8")
    assert "0..10" in ast._MODEL_MEAN["morph_mode"]


# ---------------------------------------------------------------- 2. clean / validated parameters
def test_clean_fog_profile_validates_and_rejects_bad_values():
    assert morph.FOG_PROFILES == ("auto", "lean", "full")
    for ok in ("auto", "lean", "full"):
        assert morph.clean_fog_profile(ok) == ok
    for bad in (None, "", "fast", "high", "venue11", 0, 1, True, []):
        with pytest.raises(ValueError, match="fog profile"):
            morph.clean_fog_profile(bad)


def test_fog_is_lean_picks_lean_for_venue11_and_full_above():
    assert morph.LEAN_SIZE == (854, 480)
    assert morph.fog_is_lean((854, 480), "auto") is True
    assert morph.fog_is_lean((640, 360), "auto") is True
    assert morph.fog_is_lean((1280, 720), "auto") is False
    assert morph.fog_is_lean((1920, 1080), "auto") is False
    # explicit overrides
    assert morph.fog_is_lean((1280, 720), "lean") is True
    assert morph.fog_is_lean((854, 480), "full") is False
    with pytest.raises(ValueError):
        morph.fog_is_lean((854, 480), "invalid")


def test_fog_ease_is_smooth_monotone_and_exact_at_ends():
    assert morph.fog_ease(0.0) == 0.0 and morph.fog_ease(1.0) == 1.0
    assert morph.fog_ease(float("nan")) == 0.0 and morph.fog_ease(-2.0) == 0.0 and morph.fog_ease(3.0) == 1.0
    for snap in (0.0, 0.5, 1.0):
        ys = [morph.fog_ease(i / 400.0, snap) for i in range(401)]
        steps = [b - a for a, b in zip(ys, ys[1:])]
        assert min(steps) >= 0.0 and max(steps) <= 1.3 / 400.0 + 1e-9


def test_fog_plan_ends_continuity_thinning_and_dirty_inputs():
    a = morph.fog_plan(0.0)
    mid = morph.fog_plan(0.5)
    b = morph.fog_plan(1.0)
    # exact solid ends with zero fog/drift/glow
    assert a["solid_a"] == 1.0 and a["solid_b"] == 0.0 and a["mix"] == 0.0
    assert a["density"] == 0.0 and a["drift"] == 0.0 and a["edge_glow"] == 0.0 and a["wisp"] == 0.0
    assert b["solid_a"] == 0.0 and b["solid_b"] == 1.0 and b["mix"] == 1.0
    assert b["density"] == 0.0 and b["drift"] == 0.0 and b["edge_glow"] == 0.0 and b["wisp"] == 0.0
    # middle: solid cores dissolved, volumetric wisps drifting with soft glowing edges, density thinned
    assert mid["solid_a"] == 0.0 and mid["solid_b"] == 0.0 and mid["mix"] == pytest.approx(0.5)
    assert mid["density"] > 0.2 and mid["drift"] > 0.1 and mid["edge_glow"] > 0.2 and mid["wisp"] > 0.3
    assert mid["thin"] < 0.9                                 # density thins in the air at peak drift
    # density rises, thins gently near middle, re-condenses, and never jumps
    prev = a
    for i in range(1, 401):
        cur = morph.fog_plan(i / 400.0, fluid=0.8, flow=0.7, lines=0.8, color=0.5)
        for k in ("solid_a", "solid_b", "mix", "density", "wisp", "thin", "drift", "edge_glow", "color_drift"):
            assert math.isfinite(cur[k])
            assert abs(cur[k] - prev[k]) < 0.03, (k, i, cur[k], prev[k])
        prev = cur
    # dirty / non-finite inputs are cleaned safely
    cleaned = morph.fog_plan("bad", fluid=float("nan"), flow=9.0, lines=-3.0, color=float("inf"))
    assert cleaned["solid_a"] == 1.0 and cleaned["density"] == 0.0
    mid_dirty = morph.fog_plan(0.5, fluid=99.0, flow=-5.0, lines=float("nan"), color=5.0)
    assert all(math.isfinite(v) for v in mid_dirty.values() if isinstance(v, float))
    assert 0.0 <= mid_dirty["color_drift"] <= 1.0


# ---------------------------------------------------------------- 3. cheap Lean path vs rich Full path
def test_fog_uniforms_lean_vs_full_budget_and_clamping():
    m = dict(t=0.5, bump=1.0, mode=10, low=0.8, high=0.6, beat=4.0, wph=2.0, transition=True)
    vals = _vals(morph_mode=10, morph_fluid=0.75, morph_flow=0.7, morph_lines=0.8, morph_color=0.5, glow=0.8)
    lean = morphs.fog_uniforms(vals, m, (854, 480))
    full = morphs.fog_uniforms(vals, m, (1280, 720))
    # Lean (venue11 854x480): 1 pass, no heavy post-FX (bloom disabled), fewer steps and 1 octave
    assert lean["lean"] is True
    assert lean["passes"] == 1
    assert lean["allow_bloom"] is False
    assert lean["steps"] == morph.LEAN_FOG_STEPS < full["steps"] == morph.FULL_FOG_STEPS
    assert lean["octaves"] == morph.LEAN_FOG_OCTAVES == 1
    # Full (1280x720): richer multi-octave wisps and bloom allowed
    assert full["lean"] is False
    assert full["octaves"] == morph.FULL_FOG_OCTAVES >= 3
    assert full["allow_bloom"] is True
    # Explicit profile overrides size
    assert morphs.fog_uniforms(vals, m, (1280, 720), profile="lean")["lean"] is True
    assert morphs.fog_uniforms(vals, m, (854, 480), profile="full")["lean"] is False
    # Clamping of wild values
    wild = morphs.fog_uniforms(_vals(morph_fluid=9.0, morph_flow=-4.0, morph_lines=5.0, copies=99, spread=8.0),
                               dict(t=0.5, bump=9.0, low=4.0, high=-2.0), (854, 480))
    assert wild["m_copies"] == 12 and wild["m_spread"] == 2.0
    assert 0.0 <= wild["m_wave"] <= 1.0 and 0.0 <= wild["m_shiver"] <= 1.0


def test_fog_uniforms_widen_bounding_sphere_for_drift_and_anchors():
    m0 = dict(t=0.0, bump=0.0, mode=10, low=0.0, high=0.0, beat=0.0, wph=0.0, transition=True)
    m5 = dict(t=0.5, bump=1.0, mode=10, low=0.5, high=0.0, beat=2.0, wph=1.0, transition=True)
    u0 = morphs.fog_uniforms(_vals(morph_fluid=0.8, morph_flow=0.8), m0, (1280, 720))
    u5 = morphs.fog_uniforms(_vals(morph_fluid=0.8, morph_flow=0.8), m5, (1280, 720))
    assert u5["m_rad"] > u0["m_rad"]                                  # room for drifting volumetric wisps
    al = dict(s=1.8, r=np.eye(3), t=np.array([0.6, 0.2, 0.0]))
    u5_al = morphs.fog_uniforms(_vals(morph_fluid=0.8, morph_flow=0.8), m5, (1280, 720), al=al)
    assert u5_al["m_rad"] >= morphs.anchor_reach(u5["m_rad"], al) - 1e-6


def test_fog_shaders_have_lean_and_full_variants_and_anchor_alignment():
    sample = "vec4 stage_sample(sampler2DArray t, vec2 u, float f, int fmt) { return vec4(1.0); }"
    lean_src = shaders.morph_fog_fragment(sample, lean=True)
    full_src = shaders.morph_fog_fragment(sample, lean=False)
    for src in (lean_src, full_src):
        assert "#version 330" in src
        assert "uniform mat4 m_bi" in src and "uniform float m_bs" in src
        assert "volb(" in src and "tob(" in src                       # anchors applied to incoming model
        assert "fog_curl(" in src and "fog_wisp(" in src              # 3D curl air currents + volumetric wisps
        assert "f_edge_glow" in src and "f_density" in src
        assert "aura = vec4(" in src                                  # continuous volumetric wisps + glowing edges
    assert f"#define FOG_STEPS {morph.LEAN_FOG_STEPS}" in lean_src
    assert f"#define FOG_OCTAVES {morph.LEAN_FOG_OCTAVES}" in lean_src
    assert "#define FOG_LEAN 1" in lean_src
    assert f"#define FOG_STEPS {morph.FULL_FOG_STEPS}" in full_src
    assert f"#define FOG_OCTAVES {morph.FULL_FOG_OCTAVES}" in full_src
    assert "#define FOG_LEAN 0" in full_src


# ---------------------------------------------------------------- 4. engine, transport, Full show, Theme show
@pytest.fixture
def models(env):
    d = env.root / "models"
    d.mkdir()
    for n in ("cube", "ring_2"):
        (d / f"{n}.glb").write_bytes(cube_glb())
    return d


def test_fog3d_transition_and_hand_mode_ride_the_engine_path(env, models):
    send(env, dict(cmd="slot_from_model", deck=0, layer=0, column=0, model="cube"))
    send(env, dict(cmd="slot_from_model", deck=0, layer=0, column=1, model="ring_2"))
    # by hand: morph_mode = 10 and preset morph_fog
    send(env, dict(cmd="slot_gen_preset", deck=0, layer=0, column=0, preset="morph_fog"))
    assert errors(env) == [] and env.comp.slot(0, 0, 0).gen.base("morph_mode") == 10
    # transition kind fog3d produces one merged draw carrying mode 10
    send(env, dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now", transition=dict(kind="cut")), frames=3)
    send(env, dict(cmd="launch_cell", deck=0, layer=0, column=1, unit="now", transition=dict(kind="fog3d", beats=2)), frames=1)
    seen = [run(env, 1)["layers"][0]["draws"] for _ in range(30)]
    assert all(len(ds) == 1 for ds in seen)
    mid = [ds[0]["morph"] for ds in seen if ds[0].get("morph") and ds[0]["morph"].get("pos") is not None]
    assert len(mid) > 20 and all(m["mode"] == 10 and m["models"] == ["model:cube", "model:ring_2"] for m in mid)
    assert errors(env) == []


def test_full_show_and_theme_show_can_pick_fog3d():
    assert "fog3d" in sp.MORPH_TRANSITION["calm"][0]
    assert "fog3d" in sp.MORPH_TRANSITION["flow"][0]
    assert "fog3d" in sp.MORPH_TRANSITION["peak"][0]
    # Full show cycles through fog3d in every style
    for style in sp.STYLES:
        kinds = {sp.morph_transition(style, n)["kind"] for n in range(len(sp.MORPH_TRANSITION[style][0]))}
        assert "fog3d" in kinds
    # Theme show end-to-end: model chapters transition using MORPH_TRANSITION which includes fog3d
    idx = ts.index([dict(id="c:mist", name="mist", tags=["mist", "calm"])],
                   [dict(name="a_face", tags=["mist", "face"]), dict(name="b_face", tags=["mist", "face"]),
                    dict(name="c_face", tags=["mist", "face"]), dict(name="d_face", tags=["mist", "face"])])
    plan = ts.plan_rules(dict(theme="mist face", chapters=4, chapter_bars=8), idx)
    grid = dict(deck=0, columns=8, layers=[0, 1], cells={})
    cmds, cols, notes = ts.build(plan, grid)
    assert notes == [] and len(cols) == 4
    cells = [(c["layer"], c["column"], "model:" + c["model"] if "model" in c else c["clip_id"]) for c in cmds]
    p = sp.ShowPilot(seed=1)
    p.configure(dict(on=True, scene_bars=4))
    trun = ts.ThemeRun(plan, cols, loop=True)
    sim = Sim(p, state(cells))
    for bar in range(80):
        d = trun.tick(bar)
        if d:
            p.set_theme(d)
        sim.run(1, loud)
    morph_kinds = [c["transition"]["kind"] for _, cs in sim.log for c in cs
                   if c["cmd"] == "go" and c.get("transition", {}).get("kind") in morph.KINDS]
    assert "fog3d" in morph_kinds, morph_kinds


def test_anchors_align_faces_for_fog_transitions():
    # Two face anchor sets rotated and offset: Glide keeps anchors aligned at every t while morphing
    pts_a = dict(eye_l=[-0.2, 0.2, 0.5], eye_r=[0.2, 0.2, 0.5], mouth=[0.0, -0.2, 0.5])
    pts_b = dict(eye_l=[-0.1, 0.35, 0.45], eye_r=[0.3, 0.15, 0.45], mouth=[0.0, -0.1, 0.45])
    _, a = an.clean(pts_a)
    _, b = an.clean(pts_b)
    al = an.align(b, a)
    gl = an.Glide(al, b)
    for u in (0.0, 0.25, 0.5, 0.75, 1.0):
        t = morph.fog_ease(u)
        ta, tb, _ = gl.at(t)
        pa = (ta[:3, :3] @ a.T).T + ta[:3, 3]
        pb = (tb[:3, :3] @ b.T).T + tb[:3, 3]
        assert np.allclose(pa, pb, atol=0.06)
    b_inv, b_scale = morphs.anchor_uniforms(al)
    assert b_scale == pytest.approx(al["s"]) and len(b_inv) == 64


# ---------------------------------------------------------------- 5. cheap path dispatch (GL-free fake context)
def test_fog_cheap_path_is_one_pass_without_bloom_and_full_allows_bloom():
    """Verify without GL that Lean fog (854x480 or profile='lean') runs a single fog pass (no coarse pass) and
    skips heavy bloom post-FX, while Full fog (1280x720) uses the full shader and allows bloom."""
    from stage.render import models as rmodels

    class _Uni:
        def __init__(self):
            self.value = None
            self.written = None

        def write(self, data):
            self.written = data

    class _Prog:
        def __init__(self, name):
            self.name = name
            self.unis = {}

        def get(self, k, default=None):
            return self.unis.setdefault(k, _Uni())

        def __getitem__(self, k):
            return self.get(k)

        def release(self):
            pass

    class _Vao:
        def __init__(self, name, calls):
            self.name, self.calls = name, calls

        def render(self, mode, vertices=0):
            self.calls.append((self.name, vertices))

        def release(self):
            pass

    class _Tex:
        def __init__(self, size, comps):
            self.width, self.height, self.components = size[0], size[1], comps
            self.filter = None
            self.repeat_x = self.repeat_y = True

        def use(self, unit):
            pass

        def release(self):
            pass

    class _Fbo:
        def __init__(self, label, calls):
            self.label, self.calls = label, calls

        def use(self):
            self.calls.append(("fbo", self.label))

        def release(self):
            pass

    class _Ctx:
        def __init__(self):
            self.calls = []
            self.compiled = []

        def program(self, vertex_shader, fragment_shader):
            tag = "fog_lean" if "#define FOG_LEAN 1" in fragment_shader else (
                  "fog_full" if "#define FOG_LEAN 0" in fragment_shader else "other")
            self.compiled.append(tag)
            return _Prog(tag)

        def vertex_array(self, prog, attrs):
            return _Vao(prog.name, self.calls)

        def texture(self, size, comps, dtype="f1"):
            return _Tex(size, comps)

        def framebuffer(self, atts):
            return _Fbo("fbo" if len(atts) == 3 else "cfbo", self.calls)

        def disable(self, flag):
            pass

    class _FakeModels:
        models_dir = None

    ctx = _Ctx()
    created = dict(program=0, model_target=0)
    mo = morphs.Morphs(ctx, created, _FakeModels(), "vec4 stage_sample(sampler2DArray t, vec2 u, float f, int fmt) { return vec4(1.0); }")
    fa = dict(dist=_Tex((8, 8), 1), color=_Tex((8, 8), 3), ext=1.0, res=8)
    fb = dict(dist=_Tex((8, 8), 1), color=_Tex((8, 8), 3), ext=1.0, res=8)
    view = rmodels.model_view(0.0, 0.1, 0.85)
    vals = _vals(morph_mode=10, morph_fluid=0.7, morph_lines=0.7, glow=0.8)
    m = dict(a="model:a", b="model:b", t=0.5, u=0.5, bump=1.0, mode=10, low=0.2, high=0.1, beat=1.0, wph=0.5, transition=True)

    # Lean path at 854x480: exactly ONE render call, fog_lean program, no cfbo pass
    surf, geo, aura = mo.render(fa, fb, m, vals, view, (854, 480))
    assert aura is not None
    assert ctx.calls == [("fbo", "fbo"), ("fog_lean", 3)]

    # Full path at 1280x720: fog_full program, still single volumetric pass (no coarse pass)
    ctx.calls.clear()
    surf, geo, aura = mo.render(fa, fb, m, vals, view, (1280, 720))
    assert aura is not None
    assert ctx.calls == [("fbo", "fbo"), ("fog_full", 3)]

    # Models._draw_morph: Lean skips _bloom even with glow=0.8; Full calls _bloom; ends return None
    mods = rmodels.Models(ctx, dict(program=0, model_target=0), models_dir=None)
    mods.morphs = mo
    mo.field = lambda cid: fa if cid == "model:a" else fb
    bloom_calls = []
    mods._bloom = lambda *a, **kw: (bloom_calls.append(a[2]), "BLOOM")[1]
    mods._entry = lambda cid: None
    mods._align = lambda *a, **kw: None

    # Exact ends hand over to plain triangles (return None)
    assert mods._draw_morph("model:b", dict(m, t=0.0, u=0.0, bump=0.0), vals, 0.0, 0.0, (854, 480), 0.0, None, None, 0.0) is None
    assert mods._draw_morph("model:b", dict(m, t=1.0, u=1.0, bump=0.0), vals, 0.0, 0.0, (1280, 720), 0.0, None, None, 0.0) is None

    # Lean mid-morph: no bloom called
    pics_lean = mods._draw_morph("model:b", m, vals, 0.0, 0.0, (854, 480), 0.0, None, None, 0.0)
    assert pics_lean is not None and pics_lean.bloom is None and bloom_calls == []

    # Full mid-morph: bloom IS called
    pics_full = mods._draw_morph("model:b", m, vals, 0.0, 0.0, (1280, 720), 0.0, None, None, 0.0)
    assert pics_full is not None and pics_full.bloom == "BLOOM" and bloom_calls == [(1280, 720)]


def test_flash_limiter_has_no_bypass_for_fog():
    comp_src = (ROOT / "stage" / "render" / "compositor.py").read_text("utf-8")
    fl_src = (ROOT / "stage" / "render" / "flashlimit.py").read_text("utf-8")
    assert "fog3d" not in fl_src and "FOG_MODE" not in fl_src
    assert "fog3d" not in comp_src and "FOG_MODE" not in comp_src

