"""3D morphs on the GPU: one model re-forming into another (DESIGN.md "3D morphs").

Each model that takes part gets a distance field (stage/sdf.py: made on a worker thread, kept on disk beside the
models) as two 3D textures: distances and colours. `render` marches a ray through the blend of two of them
(shaders.MORPH_*): a coarse pass at a third of the size finds the surface, the full-size pass finishes it and writes
the same two pictures the triangle pass writes, plus the guide lines. So the model look pass, the bloom, the skin and
the compositor are the ones every 3D model clip uses.

At most KEEP fields stay on the GPU (the one used longest ago is let go). A model file that changes gets a new field
(checked at most every RECHECK_S seconds). A field that cannot be made is listed in `issues` with the reason; a field
with something to say (an open scan drawn as a thin shell) in `notes`."""
import math
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import moderngl
import numpy as np

from .. import meshes as _mesh
from .. import morph as _morph
from .. import sdf as _sdf
from . import shaders as _sh

RES = _sdf.RES
KEEP = 10                       # fields kept on the GPU (about 4.4 MB each at 96 cubed)
RECHECK_S = 2.0
TARGETS = 6
IDLE_S = 4.0                    # render targets not drawn into for this long are let go
COARSE = 3                      # the first pass is this many times smaller each way
UNIT_FA, UNIT_FB, UNIT_CA, UNIT_CB, UNIT_COARSE = 9, 10, 11, 12, 13      # 0-5 the compositor's, 6 skin, 7 bloom, 8 model picture
SKIN_UNIT = 6
DIVE = 0.3                      # `morph_dive` 1: the view comes this share of its distance closer at the middle of a change
_FLOATS = ("hue", "saturation", "rainbow", "own_colors")


def uniforms(vals, m, size_val=1.0):
    """The numbers the shaders take for one morph draw, from the clip's controls and the compositor's `m` (t, bump,
    mode, low, high, wph, beat, transition). Pure: tested without a graphics card.

    The waves and the tremble follow the sound (`low`, `high`, 0..1, already smoothed). In a transition both fade to
    nothing at the ends, so the form meets the triangles of the model it started as and ends as; a chain keeps a
    little of the waves on its forms (it is always drawn from fields)."""
    t = float(m.get("t", 0.0))
    bump = min(max(float(m.get("bump", 0.0)), 0.0), 1.0)
    live = bump if m.get("transition") else 0.35 + 0.65 * bump
    copies = int(min(max(round(vals.get("copies", 1)), 1), 12))
    spread = min(max(float(vals.get("spread", 0.0)), 0.0), 2.0) if copies > 1 else 0.0
    grow = 1.0 + 0.6 * spread
    flow = min(max(float(vals.get("morph_flow", 0.5)), 0.0), 1.0)
    wave = min(max(float(vals.get("morph_wave", 0.0)), 0.0), 1.0) * min(max(float(m.get("low", 0.0)), 0.0), 1.0) * live
    shiver = min(max(float(vals.get("morph_shiver", 0.0)), 0.0), 1.0) * min(max(float(m.get("high", 0.0)), 0.0), 1.0) * live
    amp = 0.10 * wave + 0.09 * flow * bump
    mode = m.get("mode")
    mode = int(round(vals.get("morph_mode", 0))) if mode is None else int(mode)
    merc = mode == 9                             # mercury is field 4 in the shader; a perception mode never comes here
    fluid = min(max(float(vals.get("morph_fluid", 0.6)), 0.0), 1.0)
    return dict(m_t=t, m_bump=bump, m_mode=4 if merc else min(max(mode, 0), 3),
                m_fluid=fluid,
                # (in a transition the finish comes and goes with the change: the ends are the plain triangles)
                m_chrome=min(max(float(vals.get("morph_chrome", 0.0)), 0.0), 1.0) * (min(1.0, 2.5 * bump) if m.get("transition") else 1.0), m_flow=flow, m_wave=wave, m_shiver=shiver,
                m_time=float(m.get("beat", 0.0)), m_wph=float(m.get("wph", 0.0)), m_copies=copies, m_spread=spread,
                m_grow=grow, m_rad=(1.2 + 0.6 * spread + 1.8 * amp + 0.05 + (0.35 * fluid * bump if merc else 0.0)) / grow,
                m_lines=min(max(float(vals.get("morph_lines", 0.0)), 0.0), 1.0),
                m_color=min(max(float(vals.get("morph_color", 0.0)), 0.0), 1.0))


def fog_uniforms(vals, m, size, profile="auto", al=None):
    """The numbers the volumetric fog shader takes for one draw (mode 10), plus profile budget flags (`lean`,
    `steps`, `octaves`, `passes`, `allow_bloom`). Pure: tested without a graphics card."""
    lean = _morph.fog_is_lean(size, profile)
    t = _morph._clamp01(m.get("t", 0.0), 0.0)
    bump = _morph._clamp01(m.get("bump", 0.0), 0.0)
    live = bump if m.get("transition") else 0.35 + 0.65 * bump
    copies = int(min(max(round(_morph._f(vals.get("copies", 1), 1.0)), 1), 12))
    spread = min(max(_morph._f(vals.get("spread", 0.0), 0.0), 0.0), 2.0) if copies > 1 else 0.0
    grow = 1.0 + 0.6 * spread
    fluid = _morph._clamp01(vals.get("morph_fluid", 0.6), 0.6)
    flow = _morph._clamp01(vals.get("morph_flow", 0.5), 0.5)
    lines = _morph._clamp01(vals.get("morph_lines", 0.6), 0.6)
    color = _morph._clamp01(vals.get("morph_color", 0.4), 0.4)
    wave = _morph._clamp01(vals.get("morph_wave", 0.0), 0.0) * _morph._clamp01(m.get("low", 0.0), 0.0) * live
    shiver = _morph._clamp01(vals.get("morph_shiver", 0.0), 0.0) * _morph._clamp01(m.get("high", 0.0), 0.0) * live
    plan = _morph.fog_plan(t, fluid=fluid, flow=flow, lines=lines, color=color, lean=lean)
    chrome = _morph._clamp01(vals.get("morph_chrome", 0.0), 0.0) * (min(1.0, 2.5 * bump) if m.get("transition") else 1.0)
    rad = (1.2 + 0.6 * spread + 0.55 * plan["drift"] + 0.25 * plan["wisp"] + 0.18 * wave + 0.05) / grow
    if al is not None:
        rad = anchor_reach(rad, al)
    return dict(
        m_t=t, m_bump=bump, m_mode=0, m_fluid=fluid, m_chrome=chrome,
        m_flow=flow, m_wave=wave, m_shiver=shiver,
        m_time=_morph._f(m.get("beat", 0.0), 0.0), m_wph=_morph._f(m.get("wph", 0.0), 0.0),
        m_copies=copies, m_spread=spread, m_grow=grow, m_rad=float(rad),
        m_lines=lines, m_color=color,
        f_solid_a=plan["solid_a"], f_solid_b=plan["solid_b"], f_mix=plan["mix"],
        f_density=plan["density"], f_wisp=plan["wisp"], f_drift=plan["drift"],
        f_edge_glow=plan["edge_glow"], f_color_drift=plan["color_drift"],
        lean=plan["lean"], steps=plan["steps"], octaves=plan["octaves"],
        passes=plan["passes"], allow_bloom=plan["allow_bloom"],
    )


def anchor_uniforms(al):
    """(m_bi as bytes, m_bs) for the march: the old form's space to the new form's own, and the new form's scale there.
    `al` is stage.anchors.align's answer or None (then nothing is moved)."""
    if al is None:
        return np.eye(4, dtype=np.float32).tobytes(), 1.0
    from .. import anchors as _an
    inv = np.linalg.inv(_an.matrix(al, 1.0))
    return inv.T.astype(np.float32).tobytes(), float(al["s"])


REACH_MAX = 8.0                 # the marched ball is never made wider than this many times (a guard against a broken
#                                 alignment, not a limit a real one meets: see anchor_reach)


def anchor_reach(rad, al):
    """The ball the rays are marched in, widened so the new form still fits where the alignment puts it: its own ball
    scaled, plus how far it is moved. Nothing a real alignment asks for is cut: the scale is held to
    stage.anchors.SCALE_RANGE (2.5 at most) and anchors lie inside the model's bounds (BOUND), so the move is at most
    (1 + 2.5) x BOUND = 3.78 and the need at most 2.5 rad + 3.78, under REACH_MAX x rad for every rad from 0.69 up
    (the smallest ball marched is 1.25). The first build capped this at 2.5 x rad, which cut a form moved far."""
    need = float(al["s"]) * rad + float(np.linalg.norm(al["t"]))
    return float(min(max(rad, need), REACH_MAX * rad))


def dive(view, vals, bump, size_val):
    """The view matrix moved towards the form by `morph_dive` at the middle of a change (never into it)."""
    amount = min(max(float(vals.get("morph_dive", 0.0)), 0.0), 1.0) * min(max(float(bump), 0.0), 1.0)
    if amount <= 0.0:
        return view
    v = np.array(view, np.float32, copy=True)
    dist = -float(v[2, 3])
    v[2, 3] = -max(dist * (1.0 - DIVE * amount), min(dist, 1.35 * float(size_val) + 0.3))
    return v


class Morphs:
    def __init__(self, ctx, created, models, sample_glsl, res=RES, fog_profile="auto"):
        self.ctx, self.created, self._models, self._sample, self.res = ctx, created, models, sample_glsl, res
        self.fog_profile = _morph.clean_fog_profile(fog_profile)
        self._fields = OrderedDict()             # model id -> dict(state, mtime, fut, cancel, dist, color, bytes, notes, t_check, t_used)
        self._tgts = OrderedDict()               # size -> dict(surf, geo, aura, fbo, coarse, cfbo, csize)
        self._progs = None
        self._fog_progs = {}                     # bool(lean) -> (program, vao), compiled lazily
        self._pool = None
        self.issues = OrderedDict()

    # ---------------------------------------------------------------- fields
    def _programs(self):
        if self._progs is None:
            try:
                coarse = self.ctx.program(vertex_shader=_sh.VERTEX, fragment_shader=_sh.MORPH_COARSE)
                full = self.ctx.program(vertex_shader=_sh.VERTEX, fragment_shader=_sh.morph_fragment(self._sample))
            except moderngl.Error as e:
                raise RuntimeError(f"stage.render: the morph shaders failed to compile:\n{e}") from None
            for prog in (coarse, full):
                for name, unit in (("fa", UNIT_FA), ("fb", UNIT_FB), ("ca", UNIT_CA), ("cb", UNIT_CB),
                                   ("m_coarse", UNIT_COARSE), ("skin_tex", SKIN_UNIT)):
                    u = prog.get(name, None)
                    if u is not None:
                        u.value = unit
            self._progs = ((coarse, self.ctx.vertex_array(coarse, [])), (full, self.ctx.vertex_array(full, [])))
            self.created["program"] += 2
        return self._progs

    def _fog_program(self, lean):
        key = bool(lean)
        got = self._fog_progs.get(key)
        if got is None:
            try:
                prog = self.ctx.program(vertex_shader=_sh.VERTEX,
                                        fragment_shader=_sh.morph_fog_fragment(self._sample, lean=key))
            except moderngl.Error as e:
                raise RuntimeError(f"stage.render: the fog morph shader failed to compile:\n{e}") from None
            for name, unit in (("fa", UNIT_FA), ("fb", UNIT_FB), ("ca", UNIT_CA), ("cb", UNIT_CB), ("skin_tex", SKIN_UNIT)):
                u = prog.get(name, None)
                if u is not None:
                    u.value = unit
            got = self._fog_progs[key] = (prog, self.ctx.vertex_array(prog, []))
            self.created["program"] += 1
        return got

    def warm(self, ids):
        """Have these models' fields made (or checked) in the background; nothing is drawn."""
        for cid in ids or ():
            if isinstance(cid, str):
                self.field(cid)

    def field(self, cid):
        """The field of a model id once it is on the GPU, else None (being made, or it cannot be: see `issues`)."""
        models_dir = self._models.models_dir
        now = self._models._clock()
        path = _mesh.path_of(models_dir, cid)
        if path is None:
            self.issues[cid] = "no models folder" if models_dir is None else "not a model name"
            return None
        e = self._fields.get(cid)
        if e is None:
            e = self._fields[cid] = dict(state="new", mtime=None, fut=None, cancel=None, dist=None, color=None, bytes=0,
                                         notes=(), t_check=-math.inf)
        self._fields.move_to_end(cid)
        e["t_used"] = now
        self._evict(now)
        fut = e["fut"]
        if fut is not None:
            if not fut.done():
                return self._ready(e)
            e["fut"] = None
            try:
                f = fut.result()
            except Exception as ex:
                e["state"] = "failed"
                self.issues[cid] = f"morph: no distance field ({str(ex)[:200] or type(ex).__name__})"
                return self._ready(e)
            self._upload(e, f)
            self.issues.pop(cid, None)
            return self._ready(e)
        if now - e["t_check"] >= RECHECK_S:
            e["t_check"] = now
            try:
                mt = path.stat().st_mtime_ns
            except OSError:
                mt = None
            if mt is None:
                self.issues[cid] = f"no file {path.name} in the models folder"
            elif mt != e["mtime"]:
                e["mtime"] = mt
                if self._pool is None:
                    self._pool = ThreadPoolExecutor(1, thread_name_prefix="stage-morph")
                e["cancel"] = threading.Event()
                e["fut"] = self._pool.submit(_sdf.load, path, self.res, None, e["cancel"])
        return self._ready(e)

    @staticmethod
    def _ready(e):
        return e if e["dist"] is not None else None

    def _upload(self, e, f):
        self._drop(e)
        n = f.res
        dist = self.ctx.texture3d((n, n, n), 1, np.ascontiguousarray(f.dist).tobytes(), dtype="f2")
        color = self.ctx.texture3d((n, n, n), 3, np.ascontiguousarray(f.color).tobytes(), alignment=1)
        for t in (dist, color):
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)
            t.repeat_x = t.repeat_y = t.repeat_z = False
        e.update(dist=dist, color=color, bytes=n ** 3 * 5, notes=tuple(f.notes), ext=float(f.ext), res=n, state="ready")
        self.created["model_textures"] += 2

    @staticmethod
    def _drop(e):
        for k in ("dist", "color"):
            if e.get(k) is not None:
                e[k].release()
                e[k] = None
        e["bytes"] = 0

    def _evict(self, now):
        while len(self._fields) > KEEP and now - next(iter(self._fields.values())).get("t_used", -math.inf) > 1.0:
            _, e = self._fields.popitem(last=False)
            self._stop(e)
            self._drop(e)

    @staticmethod
    def _stop(e):
        if e.get("cancel") is not None:
            e["cancel"].set()
        if e.get("fut") is not None:
            e["fut"].cancel()

    # ---------------------------------------------------------------- drawing
    def _target(self, size):
        t = self._tgts.get(size)
        if t is not None:
            self._tgts.move_to_end(size)
            t["t_used"] = time.monotonic()
            return t
        while len(self._tgts) >= TARGETS:
            self._release_target(self._tgts.popitem(last=False)[1])
        ctx = self.ctx
        surf = ctx.texture(size, 4, dtype="f1")
        geo = ctx.texture(size, 4, dtype="f2")
        aura = ctx.texture(size, 4, dtype="f2")
        csize = (max(-(-size[0] // COARSE), 1), max(-(-size[1] // COARSE), 1))
        coarse = ctx.texture(csize, 1, dtype="f4")
        surf.filter = aura.filter = (moderngl.LINEAR, moderngl.LINEAR)
        geo.filter = coarse.filter = (moderngl.NEAREST, moderngl.NEAREST)
        for x in (surf, geo, aura, coarse):
            x.repeat_x = x.repeat_y = False
        t = self._tgts[size] = dict(surf=surf, geo=geo, aura=aura, fbo=ctx.framebuffer([surf, geo, aura]), coarse=coarse,
                                    cfbo=ctx.framebuffer([coarse]), csize=csize, t_used=time.monotonic())
        self.created["model_target"] += 6
        return t

    @staticmethod
    def _release_target(t):
        for k in ("fbo", "cfbo", "surf", "geo", "aura", "coarse"):
            t[k].release()

    @staticmethod
    def _set(prog, name, value):
        u = prog.get(name, None)
        if u is not None:
            u.value = value

    def render(self, fa, fb, m, vals, view, size, skin=None):
        """March the blend of two fields (entries from `field`) into this size's pictures. `view` is the 4 x 4 view
        matrix the triangles would be drawn with (models.model_view / close_view); `m` the compositor's morph numbers
        (see `uniforms`); `skin` as Models.draw takes it. Returns (surface, geometry, guide lines / volumetric aura or None)."""
        mode = m.get("mode")
        mode = int(round(vals.get("morph_mode", 0))) if mode is None else int(mode)
        if _morph.is_fog(mode):
            return self._render_fog(fa, fb, m, vals, view, size, skin)
        (cprog, cvao), (fprog, fvao) = self._programs()
        tg = self._target(size)
        size_val = float(vals.get("size", 1.0))
        u = uniforms(vals, m, size_val)
        al = m.get("al")                                      # anchors: where the new form stands in the old one's space
        b_inv, b_scale = anchor_uniforms(al)
        if al is not None:
            u["m_rad"] = anchor_reach(u["m_rad"], al)
        view = np.asarray(view, np.float64)
        inv = np.linalg.inv(view)
        aspect = size[0] / float(size[1])
        ty = math.tan(self._models_fov() / 2.0)
        cam = inv[:3, 3]
        cam = cam / max(float(np.linalg.norm(cam)), 1.0e-9)
        ext = fa.get("ext", _sdf.EXT)
        res = fa.get("res", self.res)
        h = 2.0 * ext / res
        for prog, pix in ((cprog, 1.5 * 2.0 * ty / tg["csize"][1]), (fprog, 1.5 * 2.0 * ty / tg["csize"][1])):
            prog["mv"].write(view.T.astype(np.float32).tobytes()) if prog.get("mv", None) is not None else None
            prog["inv_mv"].write(inv.T.astype(np.float32).tobytes())
            self._set(prog, "m_tan", (ty * aspect, ty))
            self._set(prog, "m_ext", float(ext))
            self._set(prog, "m_edge", float(ext - 0.5 * h))
            self._set(prog, "m_pix", float(pix))
            self._set(prog, "m_cam", tuple(float(x) for x in cam))
            if prog.get("m_bi", None) is not None:
                prog["m_bi"].write(b_inv)
            self._set(prog, "m_bs", b_scale)
            for k, v in u.items():
                self._set(prog, k, v)
        self._set(fprog, "m_eps", float(0.6 * h))
        for k in _FLOATS:
            self._set(fprog, "u_" + k, float(vals.get(k, 0.0)))
        amt = float(vals.get("skin", 0.0)) if skin is not None else 0.0
        self._set(fprog, "skin_amt", amt)
        if amt > 0.0:
            mp = int(round(vals.get("mapping", 0)))
            self._set(fprog, "skin_map", 0 if mp == 3 else mp)
            self._set(fprog, "skin_frame", float(skin["frame"]))
            self._set(fprog, "skin_fmt", int(skin["fmt"]))
            self._set(fprog, "skin_alpha", int(skin["alpha"]))
            self._set(fprog, "skin_shift", float(skin["shift"]))
            self._set(fprog, "u_skin_scale", float(vals.get("skin_scale", 1.0)))
            from .models import skin_gain                     # (models imports this module)
            self._set(fprog, "u_skin_gain", skin_gain(vals.get("skin_gain", 1.0)))
            self._set(fprog, "u_skin_floor", skin_gain(vals.get("skin_floor", 0.0), 1.0, 0.0))
            skin["handle"].bind(SKIN_UNIT)
        fa["dist"].use(UNIT_FA)
        fb["dist"].use(UNIT_FB)
        fa["color"].use(UNIT_CA)
        fb["color"].use(UNIT_CB)
        ctx = self.ctx
        ctx.disable(moderngl.BLEND)
        ctx.disable(moderngl.DEPTH_TEST)
        tg["cfbo"].use()
        cvao.render(moderngl.TRIANGLES, vertices=3)
        tg["coarse"].use(UNIT_COARSE)
        tg["fbo"].use()
        fvao.render(moderngl.TRIANGLES, vertices=3)
        lines = u["m_lines"] * u["m_bump"] > 0.0
        return tg["surf"], tg["geo"], (tg["aura"] if lines else None)

    def _render_fog(self, fa, fb, m, vals, view, size, skin=None):
        """Single-pass volumetric smoke and fog morph (mode 10): Lean (venue11) uses fewer steps and 1 octave with no
        coarse pass or bloom; Full uses richer multi-octave volumetric wisps and backlit glowing edges."""
        tg = self._target(size)
        al = m.get("al")
        profile = m.get("fog_profile", self.fog_profile)
        u = fog_uniforms(vals, m, size, profile=profile, al=al)
        prog, vao = self._fog_program(u["lean"])
        b_inv, b_scale = anchor_uniforms(al)
        view = np.asarray(view, np.float64)
        inv = np.linalg.inv(view)
        aspect = size[0] / float(size[1])
        ty = math.tan(self._models_fov() / 2.0)
        cam = inv[:3, 3]
        cam = cam / max(float(np.linalg.norm(cam)), 1.0e-9)
        ext = fa.get("ext", _sdf.EXT)
        res = fa.get("res", self.res)
        h = 2.0 * ext / res
        if prog.get("mv", None) is not None:
            prog["mv"].write(view.T.astype(np.float32).tobytes())
        prog["inv_mv"].write(inv.T.astype(np.float32).tobytes())
        self._set(prog, "m_tan", (ty * aspect, ty))
        self._set(prog, "m_ext", float(ext))
        self._set(prog, "m_edge", float(ext - 0.5 * h))
        self._set(prog, "m_cam", tuple(float(x) for x in cam))
        self._set(prog, "m_eps", float(0.6 * h))
        if prog.get("m_bi", None) is not None:
            prog["m_bi"].write(b_inv)
        self._set(prog, "m_bs", b_scale)
        for k, v in u.items():
            if k not in ("lean", "steps", "octaves", "passes", "allow_bloom"):
                self._set(prog, k, v)
        for k in _FLOATS:
            self._set(prog, "u_" + k, float(vals.get(k, 0.0)))
        amt = float(vals.get("skin", 0.0)) if skin is not None else 0.0
        self._set(prog, "skin_amt", amt)
        if amt > 0.0:
            mp = int(round(vals.get("mapping", 0)))
            self._set(prog, "skin_map", 0 if mp == 3 else mp)
            self._set(prog, "skin_frame", float(skin["frame"]))
            self._set(prog, "skin_fmt", int(skin["fmt"]))
            self._set(prog, "skin_alpha", int(skin["alpha"]))
            self._set(prog, "skin_shift", float(skin["shift"]))
            self._set(prog, "u_skin_scale", float(vals.get("skin_scale", 1.0)))
            from .models import skin_gain
            self._set(prog, "u_skin_gain", skin_gain(vals.get("skin_gain", 1.0)))
            self._set(prog, "u_skin_floor", skin_gain(vals.get("skin_floor", 0.0), 1.0, 0.0))
            skin["handle"].bind(SKIN_UNIT)
        fa["dist"].use(UNIT_FA)
        fb["dist"].use(UNIT_FB)
        fa["color"].use(UNIT_CA)
        fb["color"].use(UNIT_CB)
        ctx = self.ctx
        ctx.disable(moderngl.BLEND)
        ctx.disable(moderngl.DEPTH_TEST)
        tg["fbo"].use()
        vao.render(moderngl.TRIANGLES, vertices=3)
        has_aura = u["f_density"] > 0.0 or u["f_edge_glow"] > 0.0
        return tg["surf"], tg["geo"], (tg["aura"] if has_aura else None)

    def _models_fov(self):
        from . import models
        return models.FOV_Y

    # ---------------------------------------------------------------- bookkeeping
    def tidy(self, now=None):
        """Let go of the render targets no morph has drawn into for IDLE_S (the fields stay: they take seconds to make)."""
        now = time.monotonic() if now is None else now
        for size in [s for s, t in self._tgts.items() if now - t["t_used"] > IDLE_S]:
            self._release_target(self._tgts.pop(size))

    def target_bytes(self):
        """Video memory of the render targets held now (surface 4, geometry 8, lines 8 bytes a pixel, and the small first pass)."""
        return sum(t["surf"].width * t["surf"].height * 20 + t["coarse"].width * t["coarse"].height * t["coarse"].components * 4
                   for t in self._tgts.values())

    def bytes(self):
        """Video memory of the fields (counted with the models' pictures)."""
        return sum(e.get("bytes", 0) for e in self._fields.values())

    def stats(self):
        return dict(fields=sum(1 for e in self._fields.values() if e["dist"] is not None),
                    making=sum(1 for e in self._fields.values() if e["fut"] is not None), bytes=self.bytes(), res=self.res)

    def notes(self):
        return [dict(clip_id=k, reason=r) for k, e in self._fields.items() if e["dist"] is not None for r in e.get("notes") or ()]

    def release(self):
        for e in self._fields.values():
            self._stop(e)
            self._drop(e)
        self._fields.clear()
        for t in self._tgts.values():
            self._release_target(t)
        self._tgts.clear()
        for prog, vao in self._progs or ():
            vao.release()
            prog.release()
        self._progs = None
        for prog, vao in self._fog_progs.values():
            vao.release()
            prog.release()
        self._fog_progs.clear()
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None
