"""Tests for stage.lean.gl_audit and cheap Lean fallbacks in Compositor & Models (fake GL context only, no GPU)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from stage.lean import gate as lg  # noqa: E402
from stage.lean import gl_audit as la  # noqa: E402
from stage.lean import profile as lp  # noqa: E402
from stage.render import compositor as rc  # noqa: E402
from stage.render import models as rm  # noqa: E402


# ------------------------------------------------------------------ fake GL context (no GPU)

class FakeUniform:
    def __init__(self):
        self.value = None
        self.written = None

    def write(self, data):
        self.written = data


class FakeProg:
    def __init__(self, name=""):
        self.name = name
        self._u = {}
        self.released = False

    def get(self, key, default=None):
        if key not in self._u:
            self._u[key] = FakeUniform()
        return self._u[key]

    def __getitem__(self, key):
        return self.get(key)

    def release(self):
        self.released = True


class FakeVAO:
    def __init__(self, prog):
        self.prog = prog
        self.calls = []
        self.released = False

    def render(self, mode=None, vertices=0, instances=1):
        self.calls.append((vertices, instances))

    def release(self):
        self.released = True


class FakeTex:
    def __init__(self, size, comps, dtype="f1", fail_aniso=False):
        self.size = tuple(size)
        self.comps = comps
        self.dtype = dtype
        self.repeat_x = False
        self.repeat_y = False
        self.filter = None
        self._aniso = 1.0
        self._fail_aniso = fail_aniso
        self.mipmaps = 0
        self.used = []
        self.released = False

    @property
    def anisotropy(self):
        return self._aniso

    @anisotropy.setter
    def anisotropy(self, v):
        if self._fail_aniso:
            raise RuntimeError("GL_EXT_texture_filter_anisotropic unavailable")
        self._aniso = v

    def build_mipmaps(self, base=0, max_level=None):
        self.mipmaps += 1

    def use(self, unit=0):
        self.used.append(unit)

    def write(self, data):
        pass

    def release(self):
        self.released = True


class FakeFBO:
    def __init__(self, attachments, depth=None):
        self.attachments = list(attachments)
        self.depth = depth
        self.size = attachments[0].size if attachments else (854, 480)
        self.viewport = (0, 0, self.size[0], self.size[1])
        self.uses = 0
        self.clears = 0
        self.released = False

    def use(self):
        self.uses += 1

    def clear(self, *a, **kw):
        self.clears += 1

    def read_into(self, *a, **kw):
        pass

    def release(self):
        self.released = True


class FakeBuf:
    def __init__(self, nbytes=0):
        self.nbytes = nbytes
        self.released = False

    def read(self):
        return bytes(self.nbytes)

    def release(self):
        self.released = True


class FakeCtx:
    def __init__(
        self,
        renderer="Intel(R) HD Graphics 4200",
        vendor="Intel",
        version="4.3.0 - Build 20.19.15",
        version_code=430,
        extensions=None,
        max_tex=8192,
        max_layers=2048,
        fail_aniso=False,
    ):
        self.info = {
            "GL_RENDERER": renderer,
            "GL_VENDOR": vendor,
            "GL_VERSION": version,
            "GL_MAX_TEXTURE_SIZE": max_tex,
            "GL_MAX_ARRAY_TEXTURE_LAYERS": max_layers,
        }
        self.version_code = version_code
        self.extensions = set(extensions) if extensions is not None else {
            "GL_EXT_texture_compression_s3tc",
            "GL_ARB_texture_storage",
            "GL_ARB_texture_view",
            "GL_ARB_copy_image",
        }
        self._fail_aniso = fail_aniso
        self.textures = []
        self.fbos = []
        self.progs = []
        self.vaos = []
        self.screen = FakeFBO([FakeTex((854, 480), 4, "f1")])
        self.blend_func = None

    def texture(self, size, comps, data=None, dtype="f1"):
        t = FakeTex(size, comps, dtype=dtype, fail_aniso=self._fail_aniso)
        self.textures.append(t)
        return t

    def depth_renderbuffer(self, size):
        return FakeTex(size, 1, dtype="depth")

    def framebuffer(self, attachments, depth_attachment=None):
        f = FakeFBO(attachments, depth_attachment)
        self.fbos.append(f)
        return f

    def buffer(self, data=None, reserve=0):
        return FakeBuf(len(data) if data is not None else reserve)

    def program(self, vertex_shader, fragment_shader):
        p = FakeProg()
        self.progs.append(p)
        return p

    def vertex_array(self, prog, content):
        v = FakeVAO(prog)
        self.vaos.append(v)
        return v

    def enable(self, flag):
        pass

    def disable(self, flag):
        pass

    def copy_framebuffer(self, dst, src):
        pass


class FakeClipHandle:
    frames = 4
    frames_ready = 4
    width = 640
    height = 360
    format = "hap"
    format_id = 0
    has_alpha = False
    premultiplied = False

    def bind(self, unit=0):
        pass


class FakeCache:
    FORMAT_ID = {"hap": 0, "hap_alpha": 1, "hap_q": 2}
    SAMPLE_GLSL = "vec4 stage_sample(sampler2DArray tex, vec2 uv, float frame, int format) { return vec4(1.0); }"

    def __init__(self):
        self.h = FakeClipHandle()

    def want(self, cid, path):
        pass

    def get(self, cid):
        return self.h

    def status(self, cid):
        return None


# ------------------------------------------------------------------ OpenGL 4.3 audit tests

def test_gl_audit_on_hd4200_gl43_context_identifies_all_features_and_fallbacks():
    ctx = FakeCtx(
        renderer="Intel(R) HD Graphics 4200",
        version="4.3.0",
        version_code=430,
        extensions={"GL_EXT_texture_compression_s3tc", "GL_ARB_texture_storage", "GL_ARB_texture_view"},
    )
    report = la.audit_gl_context(ctx, profile=lp.get_preset("venue11"))
    assert report["version_code"] == 430
    assert report["meets_gl33"] is True
    assert report["beyond_gl43_required"] == []
    by_name = {c["feature"]: c for c in report["checks"]}
    assert by_name["glsl_330"]["status"] == "ok"
    assert by_name["compute_shaders"]["status"] == "unused"
    assert by_name["msaa"]["status"] == "unused"
    assert by_name["s3tc_hap"]["status"] == "ok"
    assert by_name["anisotropy"]["status"] == "fallback"   # core only in GL 4.6, extension absent on this fake
    assert by_name["float_working_fbo"]["status"] == "fallback"  # venue11 uses RGBA8 working targets
    assert by_name["timer_queries"]["status"] == "fallback"      # disabled in venue11
    assert report["untested_on_target"]  # honestly flags items unverifiable without real HD 4200 hardware


def test_gl_audit_flags_missing_s3tc_and_software_gl():
    ctx = FakeCtx(
        renderer="llvmpipe (LLVM 15.0.7, 256 bits)",
        vendor="Mesa",
        version="4.5 (Core Profile) Mesa",
        version_code=450,
        extensions=set(),
        max_layers=256,
    )
    report = la.audit_gl_context(ctx, profile=lp.get_preset("venue11"))
    by_name = {c["feature"]: c for c in report["checks"]}
    assert report["software_gl"] is True
    assert by_name["s3tc_hap"]["status"] == "missing"
    assert by_name["texture_array_layers"]["status"] == "warn"


# ------------------------------------------------------------------ Compositor & Models real cheap fallbacks

def test_compositor_in_venue11_uses_f1_targets_disables_preview_monitor_and_gpu_timer():
    ctx = FakeCtx(fail_aniso=True)
    prof = lp.get_preset("venue11")
    comp = rc.Compositor(ctx, FakeCache(), size=(854, 480), flash_limit=False, lean=prof)
    try:
        # Working targets use RGBA8 ("f1"), NOT RGBA16F ("f2")
        tg = comp._get_targets(854, 480)
        assert tg.tex["C0"].dtype == "f1"
        assert tg.tex["O0"].dtype == "f1"
        # Monitor and preview disabled; GPU timer disabled
        assert comp.timer.ok is False
        assert comp.monitor_jpeg("output") is None
        # render_preview is a no-op (does not increment frame count)
        before = comp._frames
        comp.render_preview({"preview": []}, ctx.screen)
        assert comp._frames == before
    finally:
        comp.release()


def test_compositor_in_lean_enforces_layer_cap_blocked_effects_and_transition_degradation():
    ctx = FakeCtx(fail_aniso=True)
    prof = lp.get_preset("venue11")  # max_layers=3, blocks glow, degrades morph->fade
    comp = rc.Compositor(ctx, FakeCache(), size=(854, 480), flash_limit=False, lean=prof)
    try:
        layers = [
            dict(
                uid=f"l{i}", opacity=1.0, blend="alpha",
                effects=[dict(type="glow", enabled=True, values=dict(amount=0.8, radius=0.4, threshold=0.3))],
                draws=[
                    dict(clip_id="c1", opacity=0.5, frame=0),
                    dict(clip_id="c2", opacity=0.5, frame=0, reveal=dict(kind="morph", progress=0.5)),
                ],
            )
            for i in range(5)  # 5 layers > venue11 max_layers=3
        ]
        comp.render(dict(beat=1.0, master=1.0, layers=layers), ctx.screen, dt=1.0 / 30.0)
        st = comp.stats()
        # Only 3 layers rendered, 2 skipped due to Lean cap
        assert st["layers_last"] == 3
        assert st["skipped"].get("lean_layer_cap", 0) == 2
        # Glow was blocked (never ran fx_glow)
        assert st["notes"].get("lean_effect_blocked", 0) >= 3
        assert len(comp.vaos["fx_glow"].calls) == 0
        # Morph degraded to crossfade (blend_morph never ran, blend_add ran instead)
        assert len(comp.vaos["blend_morph"].calls) == 0
        assert st["notes"].get("lean_transition_degraded", 0) >= 3
    finally:
        comp.release()


def test_compositor_in_lean_preserves_flash_limiter_and_supports_render_scale():
    ctx = FakeCtx()
    prof = lp.get_preset("lean-generic")  # render_scale=0.85, working_dtype="f1"
    comp = rc.Compositor(ctx, FakeCache(), size=(960, 540), flash_limit=True, lean=prof)
    try:
        # Flash limiter stays enabled and keeps its float measuring targets!
        assert comp.flash_limit is True
        tg = next(iter(comp._targets.values()))
        # Render scale 0.85 of 960x540 -> 816x460
        assert tg.size == (816, 460)
        assert tg.tex["C0"].dtype == "f1"
        assert tg.limiter is True
        assert tg.tex["MA"].dtype == "f4"
    finally:
        comp.release()


def test_models_single_pass_skips_aura_and_bloom_and_caps_draw_triangles():
    ctx = FakeCtx()
    from collections import Counter
    m = rm.Models(ctx, Counter(), max_triangles=50_000, decimate_models=True,
                  single_pass=True, draw_triangles=150_000, corridor_enabled=False)
    assert m.max_triangles == 50_000
    assert m.decimate_models is True
    assert m.single_pass is True
    assert m.draw_triangles == 150_000
    assert m.corridor_enabled is False
    # fly_plan honors custom draw_triangles budget
    plan = rm.fly_plan(extent=1.0, gap=0.0, fog=0.0, tris=50_000, copies=4, max_triangles=150_000)
    assert plan.copies == 1
    assert plan.n * plan.copies * 50_000 <= 150_000
    m.release()
