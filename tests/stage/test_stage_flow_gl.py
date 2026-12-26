"""stage.render.flow: the live liquid, smoke, ripples and apart scenes, checked as pixels. Skips without OpenGL 3.3."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
moderngl = pytest.importorskip("moderngl")
from stage import effects as fx  # noqa: E402
from stage import flow as fl  # noqa: E402
from stage.lean import profile as lp  # noqa: E402
from stage.render import Compositor  # noqa: E402
from stage.render import flow as rf  # noqa: E402

W, H = 192, 108


@pytest.fixture(scope="module")
def ctx():
    try:
        c = moderngl.create_standalone_context(require=330)
    except Exception as e:  # pragma: no cover
        pytest.skip(f"no OpenGL 3.3 context: {e}")
    yield c
    c.release()


class NoClips:
    SAMPLE_GLSL = "vec4 stage_sample(sampler2DArray t, vec2 uv, float f, int m) { return texture(t, vec3(uv, floor(f))); }"

    def want(self, *a):
        pass

    def get(self, cid):
        return None


class Show:
    """A compositor with one cell on it, run frame by frame."""

    def __init__(self, ctx, size=(W, H), **kw):
        kw.setdefault("soft_highlights", False)
        self.comp = Compositor(ctx, NoClips(), size=size, flash_limit=False, dither=False, **kw)
        self.fbo, self.t = ctx.framebuffer([ctx.texture(size, 4)]), 0.0

    def draw(self, name, vals=None, launch=1, effects=None, uid="L"):
        d = dict(clip_id="gen:" + name, name=name, position=0.0, frame=0, frames=1, opacity=1.0, reveal=None, launch=launch, gen=vals or {},
                 values=dict(scale=1.0, x=0.0, y=0.0, rotate=0.0), effects=[dict(type=t, values=v) for t, v in effects or ()])
        return dict(layer=0, uid=uid, blend="add", opacity=1.0, selection=None, effects=[], draws=[d])

    def frame(self, *layers, dt=1 / 60, master=1.0):
        self.t += dt
        self.comp.render(dict(beat=self.t * 2, bpm=120.0, dt=dt, master=master, layers=list(layers), preview=[]), self.fbo, dt=dt)
        st = self.comp.stats()
        assert not st["skipped"], (st["skipped"], st["last_error"])
        a = np.frombuffer(self.fbo.read(components=3), np.uint8).reshape(self.fbo.height, self.fbo.width, 3)[::-1]
        return a.astype(np.float64) / 255.0

    def inst(self, kind):
        return next(s["flow"] for s in self.comp._state.values() if s.get("flow") is not None and s["flow"].kind == kind and s["flow"].buf)


@pytest.fixture
def show(ctx):
    made = []

    def make(**kw):
        made.append(Show(ctx, **kw))
        return made[-1]
    yield make
    for s in made:
        s.comp.release()


def field(inst, name, comps):
    t = inst.buf.tex[name]
    a = np.frombuffer(t.read(), np.float16 if t.dtype == "f2" else np.float32).astype(np.float64)
    return a.reshape(t.size[1], t.size[0], comps)


CHECK = ("grid", dict(cells_x=12, cells_y=7, width=0.4, speed=0.0))      # a still picture with edges


def under(s, effect, launch=1, **v):
    return s.draw(CHECK[0], CHECK[1], launch=launch, effects=[(effect, v)])


# ------------------------------------------------------------------------------------------------ the flow itself
def test_the_pressure_takes_the_divergence_out(show):
    s = show()
    for i in range(20):
        s.frame(s.draw("liquid", dict(hit=1.0 if i == 0 else 0.0, stir=1.0)))
    v = field(s.inst("liquid"), "V0", 2)
    rows = v.shape[0]
    div = (v[1:-1, 2:, 0] - v[1:-1, :-2, 0] + v[2:, 1:-1, 1] - v[:-2, 1:-1, 1]) * 0.25 * rows
    curl = (v[1:-1, 2:, 1] - v[1:-1, :-2, 1] - v[2:, 1:-1, 0] + v[:-2, 1:-1, 0]) * 0.25 * rows
    assert curl.std() > 0.3                                     # it does move
    assert div.std() < 0.25 * curl.std()


@pytest.mark.parametrize("fps", [15, 30, 60, 144])
@pytest.mark.parametrize("name", ["liquid", "smoke"])
def test_it_is_stable_at_any_frame_rate(show, name, fps):
    s = show()
    for i in range(int(3 * fps)):
        on = (i / fps * 4) % 1.0 < 0.3
        out = s.frame(s.draw(name, dict(hit=float(on), stream=1.0, stir=1.0, strength=1.0, where=(i / fps) % 1.0)), dt=1 / fps)
    v = field(s.inst(name), "V0", 2)
    assert np.isfinite(v).all() and 0.05 < np.hypot(v[..., 0], v[..., 1]).max() < 8.0
    d = field(s.inst(name), "D0", 4)
    assert np.isfinite(d).all() and d.min() >= 0.0 and d.max() <= 8.0
    assert out.std() > 0.08


def test_a_stall_does_not_blow_it_up(show):
    s = show()
    for dt in (1 / 60, 1 / 60, 1.0, 1 / 60, 0.4, 0.0, 1 / 60):
        out = s.frame(s.draw("smoke", dict(hit=1.0, stir=1.0)), dt=dt)
    assert np.isfinite(field(s.inst("smoke"), "V0", 2)).all() and out.std() > 0.03


@pytest.mark.parametrize("name", ["liquid", "smoke"])
def test_silence_settles_and_is_never_black_or_dead(show, name):
    s = show()
    speeds = []
    for i in range(60 * 14):
        out = s.frame(s.draw(name, dict(hit=1.0 if i % 20 == 0 and i < 120 else 0.0, strength=1.0)))
        if i in (110, 60 * 14 - 1):
            v = field(s.inst(name), "V0", 2)
            speeds.append(np.percentile(np.hypot(v[..., 0], v[..., 1]), 95))
    assert speeds[1] < 0.6 * speeds[0]                          # calmer ...
    assert speeds[1] > 0.002                                    # ... and still alive
    assert out.mean() > 0.05 and out.std() > 0.05


def test_a_hit_changes_the_picture_near_its_place_first(show):
    a, b = show(), show()
    for i in range(12):
        quiet = a.frame(a.draw("liquid", dict(where=0.2)))
        hit = b.frame(b.draw("liquid", dict(where=0.2, hit=1.0 if i < 2 else 0.0, strength=1.0)))
    d = np.abs(hit - quiet).mean(-1)
    assert d[:, :W // 2].mean() > 4.0 * d[:, W // 2:].mean() and d[:, :W // 2].mean() > 0.01


def test_a_mandala_is_symmetric(show):
    s = show()
    for i in range(50):
        out = s.frame(s.draw("liquid", dict(symmetry=6, hit=1.0 if i % 15 == 0 else 0.0, where=0.7)))
    assert np.abs(out - out[::-1]).mean() < 0.2 and np.abs(out - out[:, ::-1]).mean() < 0.2      # (the light falls from one side)
    d = field(s.inst("liquid"), "D0", 4)[..., 0]
    assert np.abs(d - d[::-1]).mean() < 0.5 * d.std()


# ------------------------------------------------------------------------------------------------ relaunch, layers, blackout
def test_a_relaunch_starts_afresh(show):
    s = show()
    first = s.frame(s.draw("liquid", launch=1))
    for i in range(30):
        s.frame(s.draw("liquid", dict(hit=float(i % 6 == 0)), launch=1))
    again = s.frame(s.draw("liquid", launch=2))
    assert np.abs(again - first).max() < 3 / 255


def test_a_pause_out_of_the_picture_starts_afresh_too(show):
    s = show()
    first = s.frame(s.draw("smoke"))
    for i in range(30):
        s.frame(s.draw("smoke", dict(hit=float(i % 6 == 0))))
    for i in range(40):
        s.frame()
    assert np.abs(s.frame(s.draw("smoke")) - first).max() < 3 / 255


def test_two_layers_have_their_own_flow_and_there_is_an_end(show):
    s = show()
    n = fl.MAX_LIVE[False]
    for i in range(3):
        s.frame(*[s.draw("smoke", uid=f"u{k}", launch=k) for k in range(n + 2)])
    st = s.comp.stats()
    assert len(st["flow"]["live"]) == n and st["notes"]["flow_full"] >= 2


def test_blackout_is_black_and_a_pause_holds(show):
    s = show()
    for i in range(10):
        a = s.frame(s.draw("liquid", dict(hit=1.0)))
    assert s.frame(s.draw("liquid", dict(hit=1.0)), master=0.0).max() == 0.0
    b = s.frame(s.draw("liquid", dict(hit=1.0)), dt=0.0)
    c = s.frame(s.draw("liquid", dict(hit=1.0)), dt=0.0)
    assert np.abs(b - c).max() < 2 / 255 and a.std() > 0.05


def test_everything_is_given_back(ctx):
    s = Show(ctx)
    for i in range(3):
        s.frame(s.draw("liquid", effects=[("ripples", dict(hit=1.0)), ("apart", dict(hit=1.0))]))
    insts = [x["flow"] for x in s.comp._state.values() if x.get("flow")]
    assert len(insts) == 3 and s.comp.stats()["vram_bytes"] > 0
    s.comp.release()
    assert all(i.buf is None for i in insts)


# ------------------------------------------------------------------------------------------------ ripples, apart
@pytest.mark.parametrize("name,extra", [("ripples", {}), ("apart", {}), ("apart", dict(pieces=0))])
def test_it_comes_apart_and_is_together_again_exactly(ctx, show, name, extra):
    s = show()
    still = s.frame(under(s, name, settle=0.8, **extra))
    away, last = 0.0, still
    rest = fl.ripples_rest(0.8) if name == "ripples" else fl.apart_rest(0.8)
    jump, spots = 0.0, 0.0
    for i in range(int((rest + 1.0) * 60)):
        out = s.frame(under(s, name, settle=0.8, hit=1.0 if i < 3 else 0.0, strength=1.0, **extra))
        away = max(away, np.abs(out - still).mean())
        if i > (rest - 1.0) * 60:
            step = np.abs(out - last)
            jump, spots = max(jump, step.max()), max(spots, (step > 6 / 255).any(-1).mean() if step.ndim == 3 else (step > 6 / 255).mean())
        last = out
    assert away > 0.03
    from stage.lean.bench import is_software_renderer
    software = is_software_renderer(str(ctx.info["GL_RENDERER"]))
    off = np.abs(out - still).max()
    assert off <= (1.01 / 255 if software else 0.0), off * 255   # not nearly: exactly. (Mesa's software renderer rounds a picture that is passed on by one step)
    # and nobody sees the moment it arrives. Mesa fills the edges of splinters by other rules: there single pixels may step, one in a thousand at most
    assert jump <= 6 / 255 or software and spots <= 0.001, (jump, spots)


def test_a_ring_runs_outwards_at_the_same_speed_at_any_frame_rate(show):
    def reach(fps):
        s = show()
        for i in range(int(0.7 * fps)):
            s.frame(under(s, "ripples", hit=1.0 if i == 0 else 0.0, settle=0.0), dt=1 / fps)
        inst = s.inst("ripples")
        w = np.abs(field(inst, "W0", 2)[..., 0])
        y, x = np.mgrid[0:w.shape[0], 0:w.shape[1]]
        r = np.hypot(x - w.shape[1] / 2 + 0.5, y - w.shape[0] / 2 + 0.5) * 2 / w.shape[0]
        return (w * w * r).sum() / (w * w).sum()
    a, b, c = reach(30), reach(60), reach(144)
    assert a == pytest.approx(b, rel=0.08) and c == pytest.approx(b, rel=0.08) and 0.15 < b < 1.0


def test_ripples_bend_what_lies_under_an_effect_layer(show):
    s = show()
    fxl = dict(layer=1, uid="F", fx_layer=True, blend="add", opacity=1.0, selection=None, draws=[],
               effects=[dict(type="ripples", values=dict(hit=1.0))])
    still = s.frame(s.draw(*CHECK))
    for i in range(12):
        out = s.frame(s.draw(*CHECK), fxl)
    assert np.abs(out - still).mean() > 0.01


def test_rapid_changes_of_the_pieces_do_no_harm(show):
    s = show()
    for i in range(40):
        s.frame(under(s, "apart", hit=float(i % 5 == 0), pieces=[0, 1, 2, 24, 80][i // 3 % 5], stir=1.0))


def swings(pictures, fps):
    """How often in the worst second a quarter of the picture turns brighter or darker by a tenth of full light within 0.2 s. Every point keeps
    its own last high and low, so no rate of flicker can hide."""
    b, k = np.array(pictures), int(0.2 * fps)
    low, high, way, at, now, recent = b[0].copy(), b[0].copy(), np.zeros(b[0].shape, int), [], 0, []
    for i, x in enumerate(b):
        low, high = np.minimum(low, x), np.maximum(high, x)
        up = (way != 1) & (x > low + 0.1)
        down = (way != -1) & (x < high - 0.1) & ~up
        way[up], way[down], high[up], low[down] = 1, -1, x[up], x[down]
        recent = [r for r in recent if r[0] > i - k] + [(i, up, down)]
        for d, who in ((1, 1), (-1, 2)):
            if now != d and np.any([r[who] for r in recent], 0).mean() > 0.25:
                now, recent = d, []
                at.append(i)
                break
    return max((sum(a <= e < a + fps for e in at) for a in at), default=0)


def test_the_swing_counter_sees_a_strobe():
    for hz in (2, 5, 10):
        assert abs(swings([np.full((9, 16), float((i * hz * 2 // 60) % 2)) for i in range(120)], 60) - 2 * hz) <= 1


@pytest.mark.parametrize("name,extra", [("liquid", {}), ("liquid", dict(symmetry=6)), ("smoke", {}), ("ripples", {}), ("apart", {}), ("apart", dict(pieces=0))])
@pytest.mark.parametrize("much", [dict(strength=1.0), dict(strength=1.0, stream=1.0, stir=1.0, thickness=1.0)])
def test_fast_drumming_does_not_flash_without_the_limiter(show, name, extra, much):
    s = show()
    seen = []
    for i in range(150):
        v = dict(hit=float(np.exp(-(i % 6) / 7.2)), where=[0.5, 0.2, 0.8, 0.35, 0.65, 0.9, 0.1, 0.55][i // 6 % 8], **much, **extra)
        out = s.frame(s.draw(name, v) if name in ("liquid", "smoke") else s.draw("liquid", dict(symmetry=6, stir=0.0), effects=[(name, v)]))
        seen.append((out ** 2.2).mean(-1))
    assert swings(seen, 60) <= 3


# ------------------------------------------------------------------------------------------------ Lean Mode and missing parts
def test_lean_runs_the_small_fields(show):
    s = show(size=(854, 480), lean=lp.get_preset("venue11"))
    for i in range(3):
        out = s.frame(s.draw("liquid", dict(hit=1.0)), dt=1 / 30)
    inst = s.inst("liquid")
    assert inst.buf.tex["V0"].size == (128, 72) and inst.buf.tex["D0"].size[1] == 360
    assert inst.nbytes() < 8e6 and out.std() > 0.05
    assert not s.comp.stats()["notes"].get("lean_generator_blocked")


def test_a_slow_tablet_steps_down_and_keeps_its_picture(show):
    s = show(size=(854, 480), lean=lp.get_preset("venue11"))
    clock = [0.0]
    s.comp.watch_speed(True)
    s.comp._flow.wall = lambda: clock[0]
    was = None
    for i in range(400):
        clock[0] += 1 / 15
        before = was
        was = s.frame(s.draw("liquid", dict(hit=float(i == 5))), dt=1 / 30)
        if s.inst("liquid").tier == 3:
            break
    assert s.inst("liquid").tier == 3
    assert np.abs(was - before).mean() < 0.09                    # the same picture, a little softer


def test_without_float_pictures_it_shows_the_resting_picture(show, monkeypatch):
    real = rf.Buffers.add

    def add(self, name, size, comps, dtype):
        if dtype != "f1":
            raise RuntimeError("the framebuffer is not complete")
        real(self, name, size, comps, dtype)
    monkeypatch.setattr(rf.Buffers, "add", add)
    s = show()
    a = s.frame(s.draw("liquid", dict(hit=1.0)))
    b = s.frame(s.draw("liquid", dict(hit=0.0)))
    assert a.std() > 0.05 and np.abs(a - b).max() < 2 / 255
    assert "half-float" in s.comp.stats()["flow"]["issue"]
    still = s.frame(s.draw(*CHECK))
    assert np.array_equal(s.frame(under(s, "ripples", hit=1.0)), still)


def test_every_preset_draws(show):
    for name in ("liquid", "smoke"):
        for k, pr in enumerate(fx.GEN_PRESETS[name]):
            s = show()
            for i in range(20):
                out = s.frame(s.draw(name, dict(pr["values"], hit=float(i == 0)), launch=k))
            assert out.std() > 0.05, pr["id"]
            s.comp.release()


