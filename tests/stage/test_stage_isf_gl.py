"""stage.render.isf_gl through the compositor: ISF shaders as effects and generators, on a hidden GL context."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
moderngl = pytest.importorskip("moderngl")
from stage import isf  # noqa: E402
from stage.render import Compositor, isf_gl  # noqa: E402
from test_stage_render import EXACT, TOL, H, W, FakeCache, draw, flat, layer, pattern, plan, read  # noqa: E402

IMG = dict(NAME="inputImage", TYPE="image")


@pytest.fixture(scope="module")
def ctx():
    try:
        c = moderngl.create_standalone_context(require=330)
    except Exception as e:  # pragma: no cover
        pytest.skip(f"no OpenGL 3.3 context: {e}")
    yield c
    c.release()


@pytest.fixture
def env(ctx, tmp_path):
    cache = FakeCache(ctx)
    cache.add("pat", pattern())
    cache.add("grey", flat((0.25, 0.25, 0.25)))
    comp = Compositor(ctx, cache, size=(W, H), flash_limit=False, **EXACT)
    fbo = ctx.framebuffer([ctx.texture((W, H), 4)])
    yield dict(comp=comp, fbo=fbo, dir=tmp_path / "isf")
    comp.release()
    isf.load(tmp_path / "none")


def put(env, name, body, vert=None, **h):
    env["dir"].mkdir(exist_ok=True)
    (env["dir"] / (name + ".fs")).write_text("/*" + json.dumps(dict(dict(ISFVSN="2"), **h)) + "*/\n" + body, encoding="utf-8")
    if vert:
        (env["dir"] / (name + ".vs")).write_text(vert, encoding="utf-8")


def shot(env, p, **kw):
    env["comp"].render(p, env["fbo"], **kw)
    return read(env["fbo"])


def fx(env, name, cid="pat", sel=None, **vals):
    return shot(env, plan(layer([draw(cid, effects=[dict(type=name, values=vals, selection=sel)])])))


def gen(env, name, uid="L", **vals):
    d = draw("gen:" + name)
    d["gen"] = vals
    return shot(env, plan(layer([d], uid=uid)))


def test_a_filter_that_returns_its_input_changes_nothing(env):
    put(env, "pass", "void main() { gl_FragColor = IMG_THIS_PIXEL(inputImage); }", INPUTS=[IMG])
    put(env, "pass2", "void main() { gl_FragColor = IMG_PIXEL(inputImage, gl_FragCoord.xy) * (IMG_SIZE(inputImage) == RENDERSIZE ? 1.0 : 0.0); }", INPUTS=[IMG])
    isf.load(env["dir"])
    plain = shot(env, plan(layer([draw("pat")])))
    assert plain.std() > 0.1
    for n in ("isf_pass", "isf_pass2"):
        assert np.abs(fx(env, n) - plain).max() <= TOL


def test_mix_and_selection_are_stages_own(env):
    put(env, "red", "void main() { gl_FragColor = vec4(1.0, 0.0, 0.0, 1.0); }", INPUTS=[IMG])
    isf.load(env["dir"])
    assert fx(env, "isf_red", "grey")[45, 80] == pytest.approx([1, 0, 0], abs=TOL)
    assert fx(env, "isf_red", "grey", mix=0.5)[45, 80] == pytest.approx([0.625, 0.125, 0.125], abs=TOL)
    assert fx(env, "isf_red", "grey", mix=0)[45, 80] == pytest.approx([0.25] * 3, abs=TOL)
    disc = fx(env, "isf_red", "grey", sel=dict(kind="radial", values=dict(radius=0.4, width=2.0, soft=0.0)))
    assert disc[45, 80] == pytest.approx([1, 0, 0], abs=TOL) and disc[2, 2] == pytest.approx([0.25] * 3, abs=TOL)


def test_a_generator_is_upright_and_its_alpha_is_straight(env):
    put(env, "up", "void main() { gl_FragColor = vec4(vec3(isf_FragNormCoord.y), 1.0); }")
    put(env, "half", "void main() { gl_FragColor = vec4(1.0, 0.5, 0.0, 0.5); }")
    isf.load(env["dir"])
    got = gen(env, "isf_up")
    assert got[2, 80, 0] > 0.9 and got[-3, 80, 0] < 0.1                     # rows count from the top
    d = draw("gen:isf_half")
    out = shot(env, plan(layer([draw("grey")], uid="a"), layer([d], blend="alpha", uid="b")))
    assert out[45, 80] == pytest.approx([0.5 + 0.125, 0.25 + 0.125, 0.125], abs=TOL)


def test_the_other_controls_reach_the_shader(env):
    put(env, "all", "void main() { gl_FragColor = vec4(tint.r * f, mode == 4 ? 1.0 : 0.0, on ? pt.y : 0.0, 1.0); }",
        INPUTS=[dict(NAME="tint", TYPE="color"), dict(NAME="f", TYPE="float"), dict(NAME="mode", TYPE="long", VALUES=[1, 4, 9]),
                dict(NAME="on", TYPE="bool"), dict(NAME="pt", TYPE="point2D", MIN=[0, 0], MAX=[1, 1])])
    isf.load(env["dir"])
    assert gen(env, "isf_all", tint_r=0.5, f=0.5, mode=1, on=1, pt_y=0.75)[45, 80] == pytest.approx([0.25, 1, 0.75], abs=TOL)
    assert gen(env, "isf_all", tint_r=0.5, f=0.5, mode=2, on=0, pt_y=0.75)[45, 80] == pytest.approx([0.25, 0, 0], abs=TOL)


def test_a_point_with_no_range_is_given_in_pixels(env):
    put(env, "pt", "void main() { gl_FragColor = vec4(p / RENDERSIZE, 0.0, 1.0); }", INPUTS=[dict(NAME="p", TYPE="point2D", DEFAULT=[0, 1])])
    isf.load(env["dir"])
    assert gen(env, "isf_pt", p_x=0.25, p_y=0.5)[45, 80] == pytest.approx([0.25, 0.5, 0], abs=TOL)
    assert gen(env, "isf_pt")[45, 80] == pytest.approx([0, 1, 0], abs=TOL)


def test_an_event_lasts_one_frame(env):
    put(env, "bang", "void main() { gl_FragColor = vec4(vec3(go ? 1.0 : 0.0), 1.0); }", INPUTS=[dict(NAME="go", TYPE="event")])
    isf.load(env["dir"])
    assert [round(float(gen(env, "isf_bang", go=v)[45, 80, 0])) for v in (0, 1, 1, 0, 1)] == [0, 1, 0, 0, 1]


def test_passes_persistence_and_sizes(env):
    body = """void main() {
        if (PASSINDEX == 0) gl_FragColor = IMG_THIS_PIXEL(keep) + vec4(vec3(0.1), 1.0);
        else if (PASSINDEX == 1) gl_FragColor = vec4(RENDERSIZE / 100.0, 0.0, 1.0);
        else gl_FragColor = vec4(IMG_THIS_PIXEL(keep).r, IMG_THIS_PIXEL(small).rg, 1.0);
    }"""
    put(env, "passes", body, INPUTS=[dict(NAME="q", TYPE="float", DEFAULT=2, MIN=1, MAX=8)],
        PASSES=[dict(TARGET="keep", PERSISTENT=True, FLOAT=True), dict(TARGET="small", WIDTH="floor($WIDTH/$q)", HEIGHT="max($HEIGHT/9.0, 4)"), {}])
    isf.load(env["dir"])
    for k in (1, 2, 3):
        assert gen(env, "isf_passes")[45, 80] == pytest.approx([0.1 * k, 0.8, 0.1], abs=TOL)
    assert gen(env, "isf_passes", q=4)[45, 80, 1] == pytest.approx(0.4, abs=TOL)
    assert gen(env, "isf_passes", uid="other")[45, 80, 0] == pytest.approx(0.1, abs=TOL)      # another cell has its own buffers
    shot(env, plan(layer([draw("grey")])))
    assert gen(env, "isf_passes")[45, 80, 0] == pytest.approx(0.1, abs=TOL)                   # it was off: it starts afresh


def test_time_and_the_clock_control(env):
    put(env, "clock", "void main() { gl_FragColor = vec4(TIME, float(FRAMEINDEX) / 10.0, TIMEDELTA, 1.0); }")
    isf.load(env["dir"])
    d = draw("gen:isf_clock")
    d["gen"] = {}
    got = [shot(env, plan(layer([d])), dt=0.1)[45, 80] for _ in range(4)]
    assert got[0] == pytest.approx([0, 0, 0.1], abs=TOL) and got[3] == pytest.approx([0.3, 0.3, 0.1], abs=TOL)
    d["gen"] = dict(clock_speed=2.0)
    assert shot(env, plan(layer([d])), dt=0.1)[45, 80, 0] == pytest.approx(0.5, abs=TOL)


def test_a_vertex_shader_and_an_imported_picture(env):
    from PIL import Image
    env["dir"].mkdir()
    im = Image.new("RGB", (2, 2), (0, 0, 255))
    im.putpixel((0, 0), (255, 0, 0))                                                          # top left
    im.save(env["dir"] / "p.png")
    put(env, "pic", "varying vec2 q;\nvoid main() { gl_FragColor = IMG_NORM_PIXEL(p, q); }",
        "varying vec2 q;\nvoid main() { isf_vertShaderInit(); q = isf_FragNormCoord; }", IMPORTED=dict(p=dict(PATH="p.png")))
    isf.load(env["dir"])
    got = gen(env, "isf_pic")
    assert got[H // 4, W // 4] == pytest.approx([1, 0, 0], abs=0.02) and got[3 * H // 4, W // 4] == pytest.approx([0, 0, 1], abs=0.02)


def test_the_sound_reaches_audio_inputs(env):
    put(env, "snd", "void main() { gl_FragColor = vec4(IMG_NORM_PIXEL(w, vec2(0.5)).r, IMG_NORM_PIXEL(f, vec2(0.1, 0.5)).g, 0.0, 1.0); }",
        INPUTS=[dict(NAME="w", TYPE="audio"), dict(NAME="f", TYPE="audioFFT")])
    isf.load(env["dir"])
    env["comp"].isf.audio = lambda: (np.full(64, 0.5), np.linspace(1, 0, 64))
    assert gen(env, "isf_snd")[45, 80] == pytest.approx([0.75, 0.9, 0], abs=0.02)
    env["comp"].isf.audio = None
    d = draw("gen:isf_snd")
    out = shot(env, dict(plan(layer([d])), audio=dict(level=1, bands=[0.6] * 8)))              # no analyser: the plan's bands
    assert out[45, 80] == pytest.approx([0.5, 0.6, 0], abs=0.02)


@pytest.mark.parametrize("body, h, why", [
    ("void main() { gl_FragColor = nonsense; }", {}, "does not compile"),
    ("void main() { gl_FragColor = IMG_THIS_PIXEL(a); }", dict(PASSES=[dict(TARGET="a%d" % i, WIDTH="4096", HEIGHT="4096") for i in range(6)] + [dict(TARGET="a")]), "MB")])
def test_a_shader_that_fails_is_named_and_the_show_goes_on(env, body, h, why):
    put(env, "bad one", body, INPUTS=[IMG], **h)
    put(env, "bad gen", body, **h)
    isf.load(env["dir"])
    said = []
    env["comp"].isf.log = said.append
    plain = shot(env, plan(layer([draw("pat")])))
    for _ in range(3):
        assert np.abs(fx(env, "isf_bad_one") - plain).max() <= TOL
        out = shot(env, plan(layer([draw("pat")], uid="a"), layer([draw("gen:isf_bad_gen")], uid="b")))
        assert np.abs(out - plain).max() <= TOL
    st = env["comp"].stats()
    assert {i["name"] for i in st["isf"]["issues"]} == {"isf_bad_one", "isf_bad_gen"} and why in st["isf"]["issues"][0]["reason"]
    assert len(said) == 2 and "bad one" in said[0]
    assert st["last_error"] is None and st["isf"]["bytes"] == 0


def test_a_shader_that_gives_nan_shows_the_picture(env):
    put(env, "nan", "uniform float z;\nvoid main() { gl_FragColor = vec4(sqrt(-1.0 - z), 0.0, 0.0, 1.0) / z; }", INPUTS=[IMG])
    isf.load(env["dir"])
    assert np.isfinite(fx(env, "isf_nan", "grey")).all()


def test_nothing_is_compiled_before_the_checker_has_passed_it(env):
    class Checker:
        said, asked = {}, []

        def start(self, lib):
            self.lib = lib

        def want(self, n):
            self.asked.append(n)

        def verdict(self, n):
            return self.said.get(n)

        def close(self):
            pass
    put(env, "black", "void main() { gl_FragColor = vec4(0.0, 0.0, 0.0, 1.0); }", INPUTS=[IMG])
    put(env, "slow", "void main() { gl_FragColor = vec4(0.0, 0.0, 0.0, 1.0); }", INPUTS=[IMG])
    isf.load(env["dir"])
    c = env["comp"].isf.checker = Checker()
    env["comp"].isf.log = lambda s: None
    assert fx(env, "isf_black", "grey")[45, 80, 0] == pytest.approx(0.25, abs=TOL)
    assert c.asked == ["isf_black"] and not env["comp"].isf.progs
    assert env["comp"].isf.status()["isf_black"]["state"] == "checking"
    c.said = dict(isf_black=dict(ok=True, ms=1.0), isf_slow=dict(ok=False, reason="too slow: 90 ms a frame"))
    assert fx(env, "isf_black", "grey")[45, 80, 0] == pytest.approx(0, abs=TOL)
    assert fx(env, "isf_slow", "grey")[45, 80, 0] == pytest.approx(0.25, abs=TOL)
    assert "too slow" in env["comp"].isf.status()["isf_slow"]["reason"]


def test_a_changed_file_is_used_after_a_rescan_and_buffers_are_let_go(env):
    put(env, "c", "void main() { gl_FragColor = vec4(1.0); }")
    isf.load(env["dir"])
    assert gen(env, "isf_c")[45, 80, 0] == pytest.approx(1, abs=TOL)
    put(env, "c", "void main() { gl_FragColor = vec4(vec3(0.5), 1.0); }")
    isf.load(env["dir"])
    assert gen(env, "isf_c")[45, 80, 0] == pytest.approx(0.5, abs=TOL)
    assert env["comp"].isf.nbytes() > 0
    for _ in range(130):
        shot(env, plan(layer([draw("grey")])))
    assert env["comp"].isf.nbytes() == 0


def test_master_and_blackout_apply(env):
    put(env, "white", "void main() { gl_FragColor = vec4(1.0); }")
    isf.load(env["dir"])
    assert shot(env, plan(layer([draw("gen:isf_white")]), master=0.0)).max() == 0


def test_probe_reports_cost_blank_and_errors(ctx, env):
    put(env, "ok", "void main() { gl_FragColor = vec4(isf_FragNormCoord, 0.0, 1.0); }")
    put(env, "blank", "void main() { gl_FragColor = vec4(0.0, 0.0, 0.0, 1.0); }")
    put(env, "bad", "void main() { oops }")
    got = {s.label: isf_gl.probe(ctx, s, sizes=((16, 16), (64, 36))) for s in isf.scan(env["dir"])[0]}
    assert got["ok"]["ok"] and got["ok"]["ms"] < 30 and not got["ok"]["blank"]
    assert got["blank"]["blank"] and not got["bad"]["ok"] and "compile" in got["bad"]["reason"]


def test_a_loop_without_an_end_ends(ctx, env):
    put(env, "endless", "void main() { float s = isf_FragNormCoord.x; int i = 0; while (s < 5.0) { s = fract(s * 1.7 + 0.1); if (i < 0) i++; } gl_FragColor = vec4(s); }")
    put(env, "heavy", "void main() { float s = 0.0; for (int i = 0; i < 9000; i++) s += sin(float(i) * isf_FragNormCoord.x + TIME); gl_FragColor = vec4(s); }")
    import time
    t = time.monotonic()
    got = {s.label: isf_gl.probe(ctx, s) for s in isf.scan(env["dir"])[0]}
    assert time.monotonic() - t < 5
    assert not got["heavy"]["ok"] and "too slow" in got["heavy"]["reason"] and "ms a frame at 1280x720" in got["heavy"]["reason"]


def test_a_frame_never_takes_longer_than_the_clock_says():
    assert isf_gl.frame_ms(0xFFFFFFFF, 20.9) == 20.9              # what Mesa's software OpenGL answers the first time
    assert isf_gl.frame_ms(3_000_000, 5.0) == 3.0


def test_the_check_process_answers(env):
    from stage.isf_check import Runner
    put(env, "ok", "void main() { gl_FragColor = vec4(isf_FragNormCoord, 0.0, 1.0); }")
    put(env, "bad", "void main() { oops }")
    r = Runner(env["dir"])
    try:
        v = r.check("ok.fs")
        assert v["ok"] and v["ms"] >= 0, v
        assert "compile" in r.check("bad.fs")["reason"] and not r.check("../x.fs")["ok"]
    finally:
        r.close()
