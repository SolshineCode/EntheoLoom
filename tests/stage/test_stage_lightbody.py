"""Light body (stage.mapping.lightbody): black where nothing is, never above 1, and nothing in it knows the time."""
import re

import numpy as np
import pytest

moderngl = pytest.importorskip("moderngl")
from stage.mapping import lightbody as L  # noqa: E402

QUAD = "#version 330\nout vec2 uv; void main(){ uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2); gl_Position=vec4(uv*2.-1.,0.,1.); }"
SPHERE = """vec2 q=uv*2.-1.; float r=dot(q,q); vec3 n=r<1.?vec3(q,sqrt(max(1.-r,0.))):vec3(0.);
LightBody b=lb_spot(n*.5,n,vec3(0.,0.,1.)); b.way=vec3(0.,1.,0.)*sure; b.along=uv.y; b.inner=.5; b.heart=.5; b.thick=.05; b.px=1./S;"""


@pytest.fixture(scope="module")
def draw():
    try:
        ctx = moderngl.create_standalone_context()
    except Exception as ex:  # noqa: BLE001
        pytest.skip(f"no graphics: {ex}")

    def go(what, age=0.0, sure=1.0, size=256):
        p = ctx.program(vertex_shader=QUAD, fragment_shader="#version 330\n" + L.GLSL + "in vec2 uv; uniform float age, sure, S; out vec4 o; void main(){ " + SPHERE + f" o=vec4({what},1.); }}")
        for k, v in dict(age=age, sure=sure, S=float(size)).items():
            if k in p:
                p[k] = v
        f = ctx.framebuffer([ctx.texture((size, size), 4, dtype="f4")])
        f.use()
        ctx.vertex_array(p, []).render(moderngl.TRIANGLES, 3)
        return np.frombuffer(f.color_attachments[0].read(), "f4").reshape(size, size, 4)[:, :, :3]
    yield go
    ctx.release()


ALL = ["lb_body(b,age)", "lb_veins(b,age)", "lb_rings(b,60.,age)", "lb_crystal(b,.12,age)", "lb_halo((uv*2.-1.)/.9,1.,age)", "lightbody(n*.5,n,vec3(0.,0.,1.),.4,.5,age)"]


@pytest.mark.parametrize("what", ALL)
def test_black_outside_light_inside_and_never_above_one(draw, what):
    a = draw(what, 0.3)
    y, x = np.mgrid[0:256, 0:256]
    out = np.hypot(x + 0.5 - 128, y + 0.5 - 128) > 130
    assert np.isfinite(a).all() and (a[out] == 0).all() and a.min() >= 0 and a.max() <= 1
    assert a[~out].mean() > 0.002


@pytest.mark.parametrize("what", ALL)
def test_one_round_of_the_phase_comes_back_to_the_same_picture(draw, what):
    assert np.abs(draw(what, 0.0) - draw(what, 1.0)).max() < 2e-3


def test_nothing_in_it_knows_the_time_or_has_a_uniform():
    assert not re.search(r"\buniform\b|\btime\b", re.sub(r"//.*", "", L.GLSL))


def test_veins_fade_with_an_unsure_direction(draw):
    s, m, n = (draw("lb_veins(b,age)", sure=x).mean() for x in (1.0, 0.5, 0.0))
    assert s > 2 * m > 0 and n == 0


def test_what_is_finer_than_two_pixels_is_gone_and_does_not_flicker(draw):
    fine = draw("lb_rings(b,4000.,age)", size=128)
    assert fine.max() < 0.02


def test_the_dither_leaves_black_black(draw):
    assert (draw("lb_dither(vec3(0.),gl_FragCoord.xy)") == 0).all()


def test_the_rings_do_not_fill_the_place_where_the_way_ends(draw):
    """Beyond the last tip `along` stays at 1: there a ring would be as wide as the whole place."""
    flat = "(b.along=1., b.heart=0., lb_rings(b,110.,age))"
    assert max(draw(flat, a).max() for a in (0.0, 0.25, 0.3, 0.6)) == 0
