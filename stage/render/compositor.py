"""The Stage compositor: draws one frame of the transport's plan with OpenGL (moderngl).

What it is: `Compositor(ctx, cache, size, resolve_path)` turns a plan (plain dicts from stage.transport.tick)
into pixels. Per layer it draws each clip (cover fit, transform, transition reveal), runs the clip's effects, adds
it into a layer buffer, runs the layer's effects and key, then blends the layer onto the output with its blend
mode and opacity. A layer entry that carries `"fx_layer": true` is an EFFECT LAYER: it draws no clip, and its
effects act on the composite of every layer below it (in the preview: the preview composite so far), mixed back by
the layer's opacity and its selection, the way an adjustment layer works. Any other layer with no draws (a clip
layer whose clip has stopped) draws nothing, whatever effects it carries.

A draw whose `motion.kind` is not "none" (see stage.render.motion) is drawn as `count` instances of its clip: the
clip picture is drawn once, whole (contain fit), its own effects run on it once, and then one instanced draw
composites the copies back to front with "over" into a clip buffer; the draw's transform moves that group and the
draw's transition reveal and opacity apply to the group as they would to a plain clip. Driven only by the
motion's phase, so the live output and the preview need no motion state.

Every shader is compiled in __init__; render targets are made once per output size and reused, so a running show
allocates no GL objects. A malformed plan entry is skipped and counted, never raised.

A draw's `reveal` may carry `fade` (0..1, default 1): inside an iris the incoming clip is mixed in by that much
instead of replacing the picture (an aperture is an iris with fade = progress and the clip's own opacity). A draw
whose `position` * `frames` falls between two frames mixes the two (frame_blend), only when that agrees with its
`frame`. One draw with no reveal on a layer is worked on in the clip buffers directly (no copy into the layer
buffer), and an effect whose values make it a no-op (or whose selection selects nothing) runs no pass.

Added 2026-12-06 (see DESIGN.md, "Renderer additions"): the plan's optional `comp_fx` is an effect chain run on the
finished mix before the output stage and the flash limiter; a draw whose clip id is "gen:<name>" is a generator drawn by
its own shader (no clip cache; controls from the draw's `gen`, sound from the plan's `audio`); a `depth` selection reads
the clip's depth map (`resolve_depth`, cached as "<clip id>#depth"); blends include the W3C separable modes and the luma
keys (thresholds from the layer's `values`); every effect has `mix`.

The output stage (both outputs): master, then soft highlights (a hue-preserving shoulder above highlight_knee) and
a 1 LSB animated dither before the 8-bit target; see stage.render.shaders. With linear_light the working buffers
hold linear light (an option; the encoded space is the approved look).

The screen output (render, not render_preview) ends with the output flash limiter (stage.render.flashlimit): the
finished picture is measured on a coarse grid every frame and read back through a fenced pixel buffer, and when
more than the allowed flashing covers enough of the picture the output is held toward a picture with the same
colours and fine detail whose luminance follows a slow, slew-limited per-cell envelope (the per-pixel bound on
flashes is unchanged; see flashlimit). Calm content passes through bit for bit.

What it is not: it decodes nothing (it samples the clip cache it is given, through the cache's own GLSL helper),
plays nothing (playheads and transitions come from the transport) and owns no window. It must be called from the
thread that owns the GL context.
"""
import json
import math
import sys
import time
import traceback
from collections import Counter, OrderedDict
from pathlib import Path

import moderngl
import numpy as np

from .. import effects as _fx
from .. import model as _md
from ..lean.bench import is_software_renderer
from . import flashlimit as _fl
from . import flow as _flow
from . import isf_gl as _isf_gl
from . import models as _models
from .. import morph as _morph
from .. import text as _tx
from . import motion as _mo
from . import shaders as _sh
from .models import Models as _Models
from .monitor import Monitor
from .readback import Readback
from .textlayer import TextLayers as _TextLayers

MAX_LAYERS, MAX_DRAWS, MAX_EFFECTS = 64, 8, 16
TRAIL_POOL, STATE_TTL, MAX_SIZES = 8, 120, 3
STROBE_MAX_HZ, STROBE_MIN_GAP_S, STROBE_DEFAULT_BPM = 2.9, 0.34, 180.0
SEL_KINDS = dict(all=0, luma=1, hue=2, radial=3, band=4, depth=5)
DEPTH_SUFFIX = "#depth"             # the cache id of a clip's depth map is its clip id plus this
DEPTH_UNIT = 5                      # texture unit of the depth map in every pass that can select by depth
DEPTH_RETRY_S = 10.0                # a clip whose depth map could not be found is looked up again after this
MAX_DEPTH_ISSUES = 8
BLUR_SIGMA = 0.06                   # blur radius 1 = a gaussian sigma of 6 % of the picture height
BLUR_FULL_MAX = 3.0                 # sigma in output pixels up to which the blur runs at full resolution
BLUR_LEVEL_MAX = 12.0               # above that, the smallest pyramid level where sigma is at most this many texels
HIST_EFFECTS = ("trails", "infinite_zoom")
FLOW_GENERATORS = ("liquid", "smoke")     # drawn from a live flow (stage.render.flow)
FLOW_EFFECTS = ("ripples", "apart")       # they bend the picture with live water or a flow; at rest they run no pass
KEYING_EFFECTS = ("chroma_key",)    # effects that make the clip's alpha themselves (no brightness key on an alpha layer)    # effects that feed back their last output (the trails pool)
KEY_PARAMS = tuple(p for p in _md.LAYER_PARAMS if p.name in ("key_threshold", "key_soft"))
KEY_DEFAULTS = dict(key_threshold=0.15, key_soft=0.1)
REVEALS = ("iris", "dive", "dive_out", "morph", "soup")
DEFAULT_FORMAT_ID = {"hap": 0, "hap_alpha": 1, "hap_q": 2}
CLIP_PARAMS = {p.name: p for p in _md.CLIP_PARAMS if p.name in ("scale", "x", "y", "rotate")}
DIVE_IN_FROM, DIVE_OUT_TO, DIVE_OUT_DIM = 0.35, 3.0, 0.6
GLOW_LEVELS = 4                     # blur pyramid: 1/2, 1/4, 1/8, 1/16 of the output
TRAILS_REF_FPS = 60.0               # trails controls are "per frame at 60 fps"; other rates are scaled to match
LIMIT_BATCH = 2                     # flash measurements per readback (every frame is measured; read every 2nd)
HIGHLIGHT_KNEE = 0.8                # soft highlights: pixels whose largest channel is at or below this are untouched
PREVIEW_RATE = 8.0                  # preview refreshes a second (the monitor thumbnails run at 8 a second too)
FLIGHT_MIPS = 8                     # mip levels built for a minifying effect's source
MINIFY_TAPS = 4                     # a shrunk clip is averaged over at most 4 x 4 samples per pixel
NEUTRAL = {                         # effect -> values -> True when the effect returns its input unchanged
    "glow": lambda v: v["amount"] <= 0.0, "hue": lambda v: v["amount"] % 1.0 == 0.0 and v["saturation"] == 1.0,
    "levels": lambda v: v["brightness"] == 1.0 and v["contrast"] == 1.0 and v["gamma"] == 1.0,
    "kaleidoscope": lambda v: v["mix"] <= 0.0, "displace": lambda v: v["amount"] <= 0.0,
    "zoom": lambda v: v["amount"] == 0.0, "camera": lambda v: v["amount"] == 0.0 and v["rotate"] == 0.0 and v["x"] == 0.0 and v["y"] == 0.0,
    "trails": lambda v: v["amount"] <= 0.0,
    "rgb_split": lambda v: v["amount"] <= 0.0, "edges": lambda v: v["amount"] <= 0.0,
    "pixelate": lambda v: v["size"] <= 1.0, "strobe": lambda v: v["amount"] <= 0.0 or v["on"] > 0.5,
    "invert": lambda v: v["amount"] <= 0.0, "tint": lambda v: v["amount"] <= 0.0,
    "fly_tunnel": lambda v: v["mix"] <= 0.0, "fly_plane": lambda v: v["mix"] <= 0.0,
    "fly_sphere": lambda v: v["mix"] <= 0.0, "fly_into": lambda v: v["mix"] <= 0.0, "fly_torus": lambda v: v["mix"] <= 0.0,
    "blur": lambda v: v["radius"] <= 0.0, "blur_dir": lambda v: v["amount"] <= 0.0,
    "blur_radial": lambda v: v["amount"] <= 0.0,
    "color": lambda v: v["hue"] % 1.0 == 0.0 and v["saturation"] == 1.0 and v["brightness"] == 0.0 and v["contrast"] == 1.0,
    "wave": lambda v: v["amp_x"] <= 0.0 and v["amp_y"] <= 0.0, "tile": lambda v: v["count_x"] <= 1.0 and v["count_y"] <= 1.0,
    "infinite_zoom": lambda v: v["amount"] <= 0.0, "vignette": lambda v: v["amount"] <= 0.0,
}
def _torus_tiles(vals):
    """fly_torus: whole tiles round the ring and round the tube, even when mirrored (mirrored tiles repeat every
    two), so a lap or a full roll comes back to the same picture with no seam."""
    out = []
    for k in ("repeat_u", "repeat_v"):
        n = max(1, int(round(vals[k])))
        if vals["mirror"] > 0.5 and n % 2:
            n += 1
        out.append(float(n))
    return out


MINIFYING = {                       # effect -> values -> True when it samples its source minified (mipmaps help)
    "fly_tunnel": lambda v: True, "fly_plane": lambda v: True, "fly_into": lambda v: True, "fly_torus": lambda v: True,
    "kaleidoscope": lambda v: v["zoom"] < 1.0, "zoom": lambda v: v["amount"] < 0.0,
    "tile": lambda v: v["count_x"] > 1.0 or v["count_y"] > 1.0, "kaleido_polar": lambda v: True,   # (its centre)
    "blur_dir": lambda v: True, "blur_radial": lambda v: True,      # long streaks: each tap reads a wider level
    "pixelate": lambda v: v["size"] > 8.0,                          # big blocks: each tap reads a wider level
}
MOTION_KINDS = ("pass", "approach", "recede", "orbit", "drift")
MOTION_MIPS = 8                     # mip levels of the clip picture for small motion instances (no shimmer)
MOTION_MAX = 1.0e4                  # instance positions and sizes are clamped to this (q units)


def _finite(v):
    if isinstance(v, bool):
        return float(v)
    if not isinstance(v, (int, float)):
        return None
    try:
        f = float(v)
    except (OverflowError, ValueError):
        return None
    return f if math.isfinite(f) else None


class _Skip(Exception):
    """A malformed piece of the plan: skip it and count it under `reason`."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


class _Targets:
    """Render targets for one output size: clip, layer and output ping-pong pairs, a glow blur pyramid (two
    buffers per level), and, for the screen output only, the flash limiter's measuring and holding buffers."""
    NAMES = ("C0", "C1", "L0", "L1", "O0", "O1", "X0")         # X0: a scratch buffer (the blur's first half)

    def __init__(self, ctx, w, h, created, dtype="f2"):
        self.ctx, self.created = ctx, created
        self.size = (w, h)
        self.dtype = dtype if dtype in ("f1", "f2") else "f2"
        self.tex, self.fbo = {}, {}
        self.nbytes = 0
        for n in self.NAMES:
            self._add(n, (w, h), self.dtype)
        self.glow = []
        for k in range(GLOW_LEVELS):
            size = (max(1, w >> (k + 1)), max(1, h >> (k + 1)))
            self._add("G%da" % k, size, self.dtype)
            self._add("G%db" % k, size, self.dtype)
            self._add("G%dc" % k, size, self.dtype)         # the glow's bright pyramid (shaders.GLOW_DOWN), unblurred
            self.glow.append(size)
        self.limiter = False

    def _add(self, n, size, dtype):
        t = self.ctx.texture(size, 4, dtype=dtype)
        t.repeat_x = t.repeat_y = False
        t.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.tex[n], self.fbo[n] = t, self.ctx.framebuffer([t])
        self.created["target"] += 2
        self.nbytes += size[0] * size[1] * 4 * (4 if dtype == "f4" else 2 if dtype == "f2" else 1)

    def with_limiter(self):
        """Make the limiter's buffers for this size once (the first screen frame at this size)."""
        if not self.limiter:
            w, h = self.size
            self._add("MA", ((w + 3) // 4, (h + 3) // 4), "f4")
            self._add("S0", (w, h), "f2")
            self._add("S1", (w, h), "f2")
            self.fbo["S0"].clear(0.0, 0.0, 0.0, 1.0)
            self.fbo["S1"].clear(0.0, 0.0, 0.0, 1.0)
            for n in ("P0", "P1", "PY"):              # the per-pixel flash counter's state (shaders.FLASH_PX) and
                self._add(n, (w, h), "f2")            # each pixel's measurements
                self.tex[n].filter = (moderngl.NEAREST, moderngl.NEAREST)
                self.fbo[n].clear(0.0, 0.0, 0.0, 0.0)
            for k in (0, 1):                          # FLASH_PX writes the next state and the measurements at once
                self.fbo["PX%d" % k] = self.ctx.framebuffer([self.tex["P%d" % k], self.tex["PY"]])
                self.created["target"] += 1
            self.px = 0                               # which of P0 / P1 holds the current state
            self.limiter = True
        return self

    def release(self):
        for o in list(self.fbo.values()) + list(self.tex.values()):
            o.release()


class _NoopTimer:
    """Zero-cost GPU timer substitute used in Lean Mode and software OpenGL."""
    ok, ms = False, None

    def begin(self):
        pass

    def end(self):
        pass

    def release(self):
        pass


class _GpuTimer:
    """GL_TIME_ELAPSED queries through PyOpenGL, read only when the result is available (never waits)."""

    def __init__(self):
        self.ok, self.ms = False, None
        try:
            from OpenGL import GL
            self.GL = GL
            self.ids = [int(i) for i in GL.glGenQueries(4)]
            self.busy = [False] * 4
            self.i, self.open = 0, False
            self.ok = True
        except Exception:
            self.ok = False

    def begin(self):
        if not self.ok:
            return
        try:
            self._poll()
            if not self.busy[self.i]:
                self.GL.glBeginQuery(self.GL.GL_TIME_ELAPSED, self.ids[self.i])
                self.open = True
        except Exception:
            self.ok = False

    def end(self):
        if not self.ok or not self.open:
            return
        try:
            self.GL.glEndQuery(self.GL.GL_TIME_ELAPSED)
            self.busy[self.i], self.open = True, False
            self.i = (self.i + 1) % 4
        except Exception:
            self.ok = False

    def _poll(self):
        GL = self.GL
        for k, q in enumerate(self.ids):
            if self.busy[k] and GL.glGetQueryObjectiv(q, GL.GL_QUERY_RESULT_AVAILABLE):
                self.ms = GL.glGetQueryObjectuiv(q, GL.GL_QUERY_RESULT) / 1.0e6
                self.busy[k] = False

    def release(self):
        if self.ok:
            try:
                self.GL.glDeleteQueries(len(self.ids), self.ids)
            except Exception:
                pass
        self.ok = False


def _uses_depth(effects):
    return isinstance(effects, list) and any(isinstance(e, dict) and isinstance(e.get("selection"), dict)
                                             and e["selection"].get("kind") == "depth" for e in effects)


def depth_ids(plan):
    """Cache ids of the depth maps a plan's depth selections need (clip id + DEPTH_SUFFIX): the app pins them with
    their clips, so a playing clip's map is never evicted under it."""
    out = set()
    if not isinstance(plan, dict):
        return out
    for group in (plan.get("layers"), plan.get("preview")):
        for lay in group if isinstance(group, list) else ():
            if not isinstance(lay, dict) or not isinstance(lay.get("draws"), list):
                continue
            sel = lay.get("selection")
            whole = _uses_depth(lay.get("effects")) or (isinstance(sel, dict) and sel.get("kind") == "depth")
            for d in lay["draws"]:
                if (isinstance(d, dict) and isinstance(d.get("clip_id"), str)
                        and not d["clip_id"].startswith((_fx.GEN_PREFIX, _fx.MODEL_PREFIX, "live:"))):     # no depth map for these
                    if whole or _uses_depth(d.get("effects")):
                        out.add(d["clip_id"] + DEPTH_SUFFIX)
    return out


class SidecarDepth:
    """clip id -> the path of its depth map, read from the clip's sidecar (`<folder>/<folder>.loop.json` beside the
    video `resolve_path` gives) through loopkit's own helper `control_map_paths` (FORMAT.md, "Control maps: depth").
    None when there is no video path, no sidecar, no `control_maps.depth` or no such file. Each clip's sidecar is read
    once (the compositor caches the answer and asks again after DEPTH_RETRY_S when it was None)."""

    def __init__(self, resolve_path):
        self.resolve_path = resolve_path

    def __call__(self, clip_id):
        import json
        from pathlib import Path
        from types import SimpleNamespace
        from loopkit.library import control_map_paths
        if not isinstance(clip_id, str) or clip_id.startswith(("live:", _fx.GEN_PREFIX, _fx.MODEL_PREFIX)):
            return None
        try:
            video = self.resolve_path(clip_id)
        except Exception:
            return None
        if not video or not isinstance(video, (str, Path)):
            return None
        video = Path(video)
        folder = video.parent
        for side in (folder / (folder.name + ".loop.json"), video.with_suffix(".loop.json")):
            try:
                data = json.loads(side.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict) or not isinstance(data.get("control_maps"), dict):
                return None
            try:
                maps = control_map_paths(SimpleNamespace(rel_sidecar=f"c/{side.name}", rel_video=f"c/{video.name}",
                                                         data=data))
            except Exception:
                return None
            rel = maps.get("depth")
            if not isinstance(rel, str):
                return None
            name = rel.split("/", 1)[1]
            if Path(name).name != name or name in ("", ".", ".."):     # a plain file name beside the clip only
                return None
            path = folder / name
            return str(path) if path.is_file() else None
        return None


def _sample_glsl(cache):
    s = getattr(cache, "SAMPLE_GLSL", None)
    if not isinstance(s, str):
        s = getattr(sys.modules.get(type(cache).__module__), "SAMPLE_GLSL", None)
    if not isinstance(s, str) or "stage_sample" not in s:
        raise ValueError("the clip cache provides no SAMPLE_GLSL defining stage_sample")
    return s


class Compositor:
    def __init__(self, ctx, cache, size=(1280, 720), resolve_path=None, flash_limit=True, soft_highlights=True,
                 highlight_knee=HIGHLIGHT_KNEE, dither=True, linear_light=False, frame_blend=True,
                 filter_minified=True, preview_rate=PREVIEW_RATE, resolve_depth=None, models_dir=None, lean=None):
        """flash_limit: the output flash limiter on the screen output. The product never forces it: callers pass the
        performer's opt-in setting (off unless switched on). The default here is only for tests and benchmarks.
        soft_highlights: a hue-preserving shoulder above highlight_knee (0.5..0.95) instead of a hard clip at 1.
        dither: 1 LSB animated triangular noise before the 8-bit output (no banding in dark gradients).
        linear_light: mix (fades, transitions, layer blends, glow blur) in linear light instead of the encoded
        space; effects and selections keep their meaning either way. A look choice: off is the approved look.
        frame_blend: a draw whose position falls between two frames mixes the two (smooth 24 / 30 fps on 60 Hz).
        filter_minified: mipmaps and exact footprints for the flights, a zoomed-out kaleidoscope or zoom, and
        supersampling for shrunk clips (no shimmer).
        preview_rate: render_preview draws at most this many times a second (None: every call); between refreshes
        it returns at once and the target keeps the last picture. A new set of preview clips refreshes at once.
        resolve_depth: clip id -> path of the clip's depth map video, or None (the depth selection). Default: read
        from the clip's sidecar beside the video resolve_path gives (SidecarDepth); no resolve_path, no depth.
        models_dir: the folder 3D model clips ("model:<name>" -> <models_dir>/<name>.glb) are read from (see
        stage.render.models); settable later as `models_dir`."""
        self.ctx, self.cache, self.resolve_path = ctx, cache, resolve_path
        if resolve_depth is None and resolve_path is not None:
            resolve_depth = SidecarDepth(resolve_path)
        self.resolve_depth = resolve_depth
        self._depth_paths = {}                       # clip id -> (path or None, when looked up)
        self._depth_issues = OrderedDict()           # clip id -> reason (a depth selection on a clip with no map)
        self._depth_ctx = None                       # the depth map and transform the selections of a pass use
        self._launch = None                          # which launch of its clip the chain works on (a new one starts its flow afresh)
        self.soft_highlights, self.dither, self.linear_light = bool(soft_highlights), bool(dither), bool(linear_light)
        k = _finite(highlight_knee)
        self.highlight_knee = min(max(k if k is not None else HIGHLIGHT_KNEE, 0.5), 0.95)
        self.frame_blend, self.filter_minified = bool(frame_blend), bool(filter_minified)
        # Optional Lean Mode profile or CapabilityGate (None or inactive -> 100% standard behavior)
        self._lean_profile = None
        self._lean_gate = None
        self._clip_allowed = {}
        self._working_dtype = "f2"
        self._render_scale = 1.0
        self._output_size = None
        self._preview_enabled = True
        self._monitor_enabled = True
        self._max_layers = MAX_LAYERS
        self._max_effects = MAX_EFFECTS
        self._max_motion_instances = _mo.MAX_COUNT
        self._blocked_effects = frozenset()
        self._blocked_generators = frozenset()
        self._degraded_transitions = {}
        self._wallover, self.wall_room = None, None    # the `blocks` transition; the engine's Room look state (stage.mapping.room), whose controls it takes
        self._relief_skins_enabled = True
        self._depth_disabled = False
        self._disable_gpu_timer = False
        if lean is not None:
            from ..lean.gate import CapabilityGate, LIVE_OK
            if isinstance(lean, CapabilityGate):
                self._lean_gate, self._lean_profile = lean, lean.profile
            else:
                self._lean_profile = lean
                self._lean_gate = CapabilityGate(lean)
            lp = self._lean_profile
            if getattr(lp, "active", False):
                self._working_dtype = lp.working_dtype
                self._render_scale = float(lp.render_scale)
                self._output_size = tuple(lp.output_size) if getattr(lp, "output_size", None) else None
                self._preview_enabled = bool(lp.preview_enabled)
                self._monitor_enabled = bool(lp.monitor_enabled)
                self._max_layers = min(MAX_LAYERS, max(1, int(lp.max_layers)))
                self._max_effects = min(MAX_EFFECTS, max(0, int(lp.max_effects_per_owner)))
                self._max_motion_instances = min(_mo.MAX_COUNT, max(1, int(lp.max_motion_instances)))
                self._blocked_effects = frozenset(self._lean_gate.blocked_effects())
                self._blocked_generators = frozenset(self._lean_gate.blocked_generators())
                self._degraded_transitions = dict(self._lean_gate.degraded_transitions())
                self._relief_skins_enabled = bool(lp.relief_skins_enabled)
                self._depth_disabled = self._lean_gate.classify_selection("depth").cost != LIVE_OK
                self._disable_gpu_timer = bool(lp.disable_gpu_timer)
                self.frame_blend = bool(lp.frame_blend)
                self.filter_minified = bool(lp.filter_minified)
        exts = getattr(ctx, "extensions", None) or set()
        ver = int(getattr(ctx, "version_code", 0) or 0)
        self._aniso_ok = (not self._disable_gpu_timer) and (
            ver >= 460 or "GL_EXT_texture_filter_anisotropic" in exts or "GL_ARB_texture_filter_anisotropic" in exts
        )
        # Software OpenGL (llvmpipe) says it can, but a tunnel shimmers twice as much with it as with mipmaps alone (0.076 against 0.038)
        name = str((getattr(ctx, "info", None) or {}).get("GL_RENDERER", ""))
        self._aniso_ok = self._aniso_ok and not is_software_renderer(name)
        r = _finite(preview_rate) if preview_rate is not None else None
        self.preview_rate = r if r is not None and r > 0.0 else None
        self.size = (int(size[0]), int(size[1]))
        self.created = Counter()                     # every GL object this compositor makes, by kind
        mod = sys.modules.get(type(cache).__module__)
        self._format_ids = getattr(cache, "FORMAT_ID", None) or getattr(mod, "FORMAT_ID", None) or DEFAULT_FORMAT_ID
        self.progs, self.vaos, self._uni = {}, {}, {}
        missing = [n for n in _fx.EFFECTS if n not in _sh.EFFECTS] + [n for n in _fx.GENERATORS if n not in _sh.GENERATORS]
        missing = [n for n in missing if not _fx.is_isf(n)]          # (those bring their own: stage.render.isf_gl)
        self.isf = _isf_gl.Isf(ctx)
        if missing:
            raise ValueError(f"stage.render: no shader for effect(s) or generator(s) {missing}")
        for name, src in _sh.all_fragments(_sample_glsl(cache)).items():
            try:
                prog = ctx.program(vertex_shader=_sh.VERTEX, fragment_shader=src)
            except moderngl.Error as e:
                raise RuntimeError(f"stage.render: shader {name!r} failed to compile:\n{e}") from None
            self.progs[name] = prog
            self.vaos[name] = ctx.vertex_array(prog, [])
            self.created["program"] += 2
            self._uni[name] = {}
            for uname, unit in (("src", 0), ("aux", 1), ("lay", 1), ("clip", 2), ("aux2", 2), ("aux3", 3),
                                ("aux4", 4), ("sel_depth", DEPTH_UNIT)):
                u = prog.get(uname, None)
                if u is not None:
                    u.value = unit
            for uname, v in (("lin_mode", 1.0 if self.linear_light else 0.0), ("fade", 1.0), ("fblend", 0.0),
                             ("straight", 0.0), ("taps", 1.0), ("soft_hl", 1.0 if self.soft_highlights else 0.0),
                             ("knee", self.highlight_knee), ("dmax", _fl.DETAIL_Y), ("u_mix", 1.0),
                             ("key_th", KEY_DEFAULTS["key_threshold"]), ("key_soft", KEY_DEFAULTS["key_soft"])):
                u = prog.get(uname, None)
                if u is not None:
                    u.value = v
        try:                                         # motion instances: own vertex shader, one instanced draw
            self._mprog = ctx.program(vertex_shader=_sh.MOTION_VERTEX, fragment_shader=_sh.MOTION_FRAGMENT)
        except moderngl.Error as e:
            raise RuntimeError(f"stage.render: shader 'motion' failed to compile:\n{e}") from None
        self._mvao = ctx.vertex_array(self._mprog, [])
        self.created["program"] += 2
        self._mprog["src"].value = 0
        self._minst_a = np.zeros((_mo.MAX_COUNT, 4), np.float32)
        self._minst_b = np.zeros((_mo.MAX_COUNT, 4), np.float32)
        self._targets = OrderedDict()
        self.flash_limit = bool(flash_limit)
        self._lim = _fl.LimiterLogic()
        self._lim_gen = 0                              # a switch-on starts a new generation: older readbacks are dropped
        self._grid = self._lim_rb = self._env_tex = None
        self._lim_reset()
        if self.flash_limit:
            self._limiter_objects()
        init_sz = self._scaled_size(*self.size)
        self._get_targets(*init_sz).with_limiter() if self.flash_limit else self._get_targets(*init_sz)
        self._state = {}                             # per effect instance: phase, strobe state, trails history
        self._hist_free, self._hist_total = [], 0
        self._frame_no = Counter()                   # per pass name
        self._clock = Counter()                      # seconds rendered, per pass name
        self._strobe_rise = {}                       # per pass: when ANY strobe last turned the picture on
        self._last_beat = {}
        self._last_wall = {}
        self.monitor = Monitor(ctx, self.created) if self._monitor_enabled else None
        self.timer = _NoopTimer() if self._disable_gpu_timer else _GpuTimer()
        self._skips = Counter()
        self._notes = Counter()
        self._last_error = None
        self._fs = dict(passes=0, skipped=0, draws=0, layers=0, instances=0)
        self._frames = 0
        self._size_last = None
        self._released = False
        self._now = time.monotonic                     # the preview's refresh clock (tests replace it)
        self._pv_last, self._pv_sig, self._pv_dt = None, None, 0.0
        self.final_output = None                     # (draw(fbo, size), (w, h)) of the last screen frame, for recording
        if self._lean_profile is not None and getattr(self._lean_profile, "active", False):
            lp = self._lean_profile
            self._models = _Models(
                ctx, self.created, models_dir, sample_glsl=_sample_glsl(cache),
                max_triangles=lp.model_max_triangles, decimate_models=lp.model_decimate_on_load,
                single_pass=lp.single_pass_shading, draw_triangles=lp.model_draw_triangles,
                corridor_enabled=lp.background_corridor_enabled,
            )
        else:
            self._models = _Models(ctx, self.created, models_dir, sample_glsl=_sample_glsl(cache))
        lean_on = getattr(self._lean_profile, "active", False)
        self._flow = _flow.Flow(ctx, self.created, lean=lean_on, fps_cap=getattr(self._lean_profile, "fps_cap", None) if lean_on else None)
        self._text = _TextLayers(ctx, max_px=128 if lean_on else 256)      # text cells (no font is read before one has text)
        self._figures = None                                               # scenes of figures (stage.play.draw), made when the first is shown

    # ------------------------------------------------------------------ public
    def render(self, plan, target, dt=None):
        """Draw one frame of plan["layers"] into target (a framebuffer, or None for the screen)."""
        self._models.tidy()                      # (the morphs' render targets, unused for a few seconds, are let go)
        p = plan if isinstance(plan, dict) else {}
        self._text.begin_frame(p.get("text_warm"))
        if not isinstance(plan, dict):
            self._skip("plan_not_dict")
        self.final_output = None
        self._render(p, p.get("layers"), target, "output", self._master(p), dt)

    def render_preview(self, plan, target, dt=None):
        """Draw plan["preview"] (the cued clips) into target. The master fader is not applied to the preview. With a
        preview_rate, between refreshes this returns at once (finished monitor copies are still collected) and the
        target keeps its last picture; a different set of preview clips, or another target, refreshes at once."""
        if not self._preview_enabled:
            return
        p = plan if isinstance(plan, dict) else {}
        rate = self.preview_rate
        if rate is not None:
            f = None
            for v in (dt, p.get("dt")):
                f = _finite(v)
                if f is not None and f >= 0.0:
                    break
                f = None
            self._pv_dt += min(f, 1.0) if f is not None else 1.0 / 60.0
            now, sig = self._now(), (id(target), self._preview_sig(p.get("preview")))
            if self._pv_last is not None and sig == self._pv_sig and now - self._pv_last < 1.0 / rate - 1.0e-3:
                if self.monitor is not None:
                    try:
                        self.monitor.collect("preview")
                    except Exception:
                        self._notes["monitor_error"] += 1
                return
            self._pv_last, self._pv_sig = now, sig
            dt, self._pv_dt = min(self._pv_dt, 1.0), 0.0       # stateful preview effects see the time that passed
        self._render(p, p.get("preview"), target, "preview", 1.0, dt)

    @staticmethod
    def _preview_sig(layers):
        """Which clips the preview shows (a change refreshes the preview at once)."""
        if not isinstance(layers, list):
            return None
        out = []
        for lay in layers:
            ds = lay.get("draws") if isinstance(lay, dict) else None
            out.append(tuple(d.get("clip_id") if isinstance(d, dict) and isinstance(d.get("clip_id"), str) else None
                             for d in ds) if isinstance(ds, list) else None)
        return tuple(out)

    def set_flash_limit(self, on):
        """Switch the output flash limiter on or off between frames (no restart). Switched on, it makes its GL objects
        the first time and starts from a clean state (no old measurements, hold or per-pixel history); switched off,
        the output is exactly that of a compositor built with flash_limit=False and nothing is released (a later
        switch-on reuses it). The limiter weights (projection mapping, extra outputs) are kept either way."""
        on = bool(on)
        if on == self.flash_limit:
            return
        self._lim_reset()
        if on:
            self._limiter_objects()
            for t in self._targets.values():           # the per-pixel counters start empty
                if t.limiter:
                    for n in ("P0", "P1", "PY"):
                        t.fbo[n].clear(0.0, 0.0, 0.0, 0.0)
        self.flash_limit = on

    def watch_speed(self, on):
        """Let the live fluids step down to smaller fields when the pictures keep coming late (a live show in Lean Mode). Off by default:
        a bake or a video render takes the time it needs, and must look the same every time."""
        self._flow.watch = bool(on)

    def _lim_reset(self):
        """A clean limiter state (the weights are kept); readbacks still in flight belong to the old generation."""
        w = self._lim.weights
        self._lim = _fl.LimiterLogic()
        self._lim.weights = w
        self._lim_gen += 1
        self._lim_t = 0.0                              # the limiter's clock: seconds of screen output
        self._lim_live = False                         # the held state holds a picture
        self._lim_s = 0                                # which of S0 / S1 holds it
        self._lim_ms = None
        self._lim_tags = []                            # timestamps of the grids in the atlas not yet read back
        self._env = _fl.Envelope()                     # the held luminance per cell (see flashlimit)

    def _limiter_objects(self):
        """The limiter's own GL objects (made once, the first time it is on)."""
        if self._grid is not None:
            return
        ctx = self.ctx
        atlas = (_fl.GRID[0], _fl.GRID[1] * LIMIT_BATCH)
        gt = ctx.texture(atlas, 4, dtype="f4")
        gt.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self._grid = (gt, ctx.framebuffer([gt]))
        self._lim_rb = Readback(ctx, self.created, atlas, dtype="f4", ring=4)
        et = ctx.texture(_fl.GRID, 1, dtype="f4")      # the envelope, one texel per cell, interpolated smoothly
        et.filter = (moderngl.LINEAR, moderngl.LINEAR)
        et.repeat_x = et.repeat_y = False
        self._env_tex = et
        self.created["limiter"] += 3

    def set_limiter_weights(self, weights):
        """Projection mapping (stage.mapping.output_pass): the share of the projector each limiter cell covers once the
        picture rendered here is mapped, or None when it is shown as rendered. See flashlimit.LimiterLogic.weights."""
        w = None if weights is None else np.asarray(weights, np.float64)
        self._lim.weights = w if w is None or w.ndim == 2 else w.ravel()     # 2-D: one row per output (several projectors)

    @property
    def models_dir(self):
        """The folder 3D model clips are read from (None: a model clip draws nothing and says why in stats)."""
        return self._models.models_dir

    @models_dir.setter
    def models_dir(self, path):
        self._models.models_dir = path

    def figures(self):
        if self._figures is None:
            from ..play.draw import Drawer
            self._figures = Drawer(self.ctx, self._models.models_dir, plain=bool(getattr(self._lean_profile, "active", False)))
        return self._figures

    def figures_monitor(self, show):
        """The picture of the Figures tab: the working scene alone, on black (the panel draws the room behind it). Only while somebody looks."""
        if self.monitor is None or show is None:
            return
        W, H = show.things.output

        def draw(fbo):
            tex = self.figures().draw(show, fbo.size)
            fbo.use()
            fbo.clear(0.0, 0.0, 0.0, 1.0)
            if tex is not None:
                self._figures.lay(tex, fbo, fbo.size, 1.0)
        self.monitor.step("figures", W, H, draw)

    def monitor_jpeg(self, name):
        if self.monitor is None or name not in ("output", "preview", "figures"):
            return None
        return self.monitor.jpeg(name)

    def monitor_jpeg_at(self, name):
        return self.monitor.jpeg_at(name) if name in ("output", "preview") else None

    def stats(self):
        in_use = sum(1 for s in self._state.values() if s.get("hist") is not None)
        return dict(frames=self._frames, size_last=self._size_last, passes_last=self._fs["passes"], draws_last=self._fs["draws"],
                    layers_last=self._fs["layers"], instances_last=self._fs["instances"], skipped_last=self._fs["skipped"],
                    skipped_total=sum(self._skips.values()), skipped=dict(self._skips), notes=dict(self._notes),
                    programs=len(self.progs), gpu_ms=self.timer.ms, vram_bytes=self._vram(),
                    gl_objects_created=sum(self.created.values()), gl_created=dict(self.created),
                    trails_pool=dict(in_use=in_use, total=self._hist_total, cap=TRAIL_POOL),
                    states=len(self._state), monitor_jpegs=self.monitor.encoded if self.monitor is not None else 0, last_error=self._last_error,
                    depth_issues=[dict(clip_id=k, reason=v) for k, v in self._depth_issues.items()],
                    models=self._models.stats(), text=self._text.stats(), isf=self.isf.stats(), flow=self._flow.stats(),
                    flash_limit=dict(enabled=self.flash_limit, engaged=self._lim.engaged,
                                     strength=self._lim.strength, hot_cells=self._lim.hot_cells,
                                     engaged_s=self._lim.engaged_s, events=self._lim.events,
                                     measure_lag_ms=self._lim_ms))

    def release(self):
        if self._released:
            return
        self._released = True
        if self._wallover is not None:
            self._wallover.release()
            self._wallover = None
        self._models.release()
        self._text.release()
        if self._figures is not None:
            self._figures.release()
            self._figures = None
        for s in self._state.values():
            if s.get("isf") is not None:
                s["isf"].release()
            if s.get("flow") is not None:
                s["flow"].release()
        self.isf.release()
        self._flow.release()
        if self.monitor is not None:
            self.monitor.release()
        self.timer.release()
        if self._grid is not None:
            self._lim_rb.release()
            self._grid[1].release()
            self._grid[0].release()
            self._env_tex.release()
        for t in self._targets.values():
            t.release()
        self._targets.clear()
        for s in self._state.values():
            if s.get("hist") is not None:
                self._hist_free.append(s["hist"])
        for h in self._hist_free:
            h["fbo"].release()
            h["tex"].release()
        self._hist_free, self._state = [], {}
        self._mvao.release()
        self._mprog.release()
        for v in self.vaos.values():
            v.release()
        for p in self.progs.values():
            p.release()

    # ------------------------------------------------------------------ frame
    def _skip(self, reason):
        self._skips[reason] += 1
        self._fs["skipped"] += 1

    def _master(self, plan):
        m = _finite(plan.get("master", 1.0))
        if m is None:
            self._skip("bad_master")
            return 1.0
        return min(max(m, 0.0), 1.0)

    def _vram(self):
        mon_b = self.monitor.bytes_held() if self.monitor is not None else 0
        n = sum(t.nbytes for t in self._targets.values()) + mon_b + self._models.texture_bytes() + self._text.texture_bytes() + self.isf.nbytes() + self._flow.nbytes()
        hs = [s["hist"] for s in self._state.values() if s.get("hist") is not None] + self._hist_free
        b_px = 4 if self._working_dtype == "f1" else 8
        return n + sum(h["size"][0] * h["size"][1] * b_px for h in hs)

    def _scaled_size(self, w, h):
        cap = getattr(self, "_output_size", None)
        if cap is not None:
            mw, mh = max(int(cap[0]), 2), max(int(cap[1]), 2)
            if w > mw or h > mh:
                ratio = min(mw / float(w), mh / float(h))
                w = min(mw, max(2, int(round(w * ratio / 2.0)) * 2))
                h = min(mh, max(2, int(round(h * ratio / 2.0)) * 2))
        if self._render_scale >= 0.999:
            return w, h
        from ..lean.budgets import scaled_size
        return scaled_size((w, h), self._render_scale)

    def _get_targets(self, w, h):
        t = self._targets.get((w, h))
        if t is None:
            t = self._targets[(w, h)] = _Targets(self.ctx, w, h, self.created, dtype=self._working_dtype)
            while len(self._targets) > MAX_SIZES:
                _, old = self._targets.popitem(last=False)
                old.release()
        else:
            self._targets.move_to_end((w, h))
        return t

    def _frame_dt(self, plan, dt, name):
        now = time.monotonic()
        last, self._last_wall[name] = self._last_wall.get(name), now
        for v in (dt, plan.get("dt")):
            f = _finite(v)
            if f is not None and f >= 0.0:
                return min(f, 1.0)
        return min(max(now - last, 0.0), 0.25) if last is not None else 1.0 / 60.0

    def _render(self, plan, layers, target, name, master, dt):
        self._fs = dict(passes=0, skipped=0, draws=0, layers=0, instances=0)
        if target is None:
            target = self.ctx.screen
        try:                    # the viewport, not the attachment size: a screen can be drawn into part of a window
            w, h = (int(v) for v in target.viewport[2:4])
        except Exception:
            self._skip("no_target")
            return
        if w <= 0 or h <= 0:
            self._skip("no_target")
            return
        self._frames += 1
        self._frame_no[name] += 1
        self.timer.begin()
        self.isf.begin_frame()
        ctx = self.ctx
        ctx.disable(moderngl.BLEND | moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        rw, rh = self._scaled_size(w, h)
        tg = self._get_targets(rw, rh)
        beat = _finite(plan.get("beat"))
        last = self._last_beat.get(name)
        dbeat = beat - last if beat is not None and last is not None else 0.0
        if not -8.0 <= dbeat <= 8.0:
            dbeat = 0.0
        if beat is not None:
            self._last_beat[name] = beat
        bpm = _finite(plan.get("bpm"))
        fs = dict(name=name, w=rw, h=rh, tg=tg, beat=beat if beat is not None else 0.0, has_beat=beat is not None,
                  dbeat=dbeat, bpm=bpm if bpm is not None and bpm > 0.0 else None,
                  dt=self._frame_dt(plan, dt, name), o=0, audio=self._audio(plan.get("audio")))
        self._clock[name] += fs["dt"]
        tg.fbo["O0"].clear(0.0, 0.0, 0.0, 0.0)
        if layers is not None and not isinstance(layers, list):
            self._skip("layers_not_list")
            layers = []
        at = -1
        for i, layer in enumerate(layers or ()):
            if self._max_layers < MAX_LAYERS and isinstance(layer, dict) and layer.get("draws") == [] and layer.get("fx_layer") is not True:
                continue                             # Lean Mode's few layers are the ones that draw: an empty one takes no place
            at = i if self._max_layers >= MAX_LAYERS else at + 1
            if at >= self._max_layers:
                self._skip("lean_layer_cap" if self._max_layers < MAX_LAYERS else "too_many_layers")
                continue
            try:
                self._layer(layer, fs)
            except _Skip as s:
                self._skip(s.reason)
            except Exception as e:
                self._skip("layer_error")
                self._last_error = "".join(traceback.format_exception_only(type(e), e)).strip()
        out_tex = tg.tex["O%d" % fs["o"]]
        # the composition's own effect chain: on the finished mix, before the output stage and the flash limiter
        # (both outputs; the chain ping-pongs in the layer buffers, which are free now)
        cfx = plan.get("comp_fx")
        if cfx is not None:
            self._depth_ctx = self._launch = None    # no clip here: a depth selection acts as the whole picture
            try:
                ci = self._chain(cfx, "L", 1, (name, "comp"), fs, src=out_tex)
                if self._chain_ran:
                    out_tex = tg.tex["L%d" % ci]
            except Exception as e:
                self._skip("comp_fx_error")
                self._last_error = "".join(traceback.format_exception_only(type(e), e)).strip()
        wall = plan.get("wall")                      # the `blocks` transition covers the finished mix, unless the measured walls show it
        if wall is not None and not wall.get("room") and name == "output" and not self._degraded_transitions:
            try:
                if self._wallover is None:
                    from .wallover import WallOver
                    self._wallover = WallOver(self.ctx, self.models_dir)
                to = next(k for k in ("L0", "L1") if tg.tex[k] is not out_tex)
                self._wallover.draw(out_tex, tg.fbo[to], tg.size, plan, fs["dt"], self.wall_room)
                out_tex = tg.tex[to]
            except Exception as e:                   # the scenes still change, without the wall
                self._skip("wall_error")
                self._last_error = "".join(traceback.format_exception_only(type(e), e)).strip()
        elif wall is None and name == "output":
            if self._wallover is not None:
                self._wallover.ran = False
            elif self.wall_room is not None and self.wall_room.soon == "picture" and not self._degraded_transitions:
                try:
                    from .wallover import WallOver
                    self._wallover = WallOver(self.ctx, self.models_dir)
                    self._wallover.warm(tg.size, self.wall_room)
                except Exception as e:
                    self._skip("wall_error")
                    self._last_error = "".join(traceback.format_exception_only(type(e), e)).strip()
        hold, held = 0.0, None
        try:
            if self.flash_limit and name == "output":
                hold, held = self._limit(tg.with_limiter(), out_tex, master, fs["dt"])

            frame_idx = float(self._frame_no[name] % 64)

            def final(fbo, size=None, master=master):   # another master: the lights' sample (stage.render.lightsample)
                self._set("final", "master", master)
                self._set("final", "hold", hold)
                self._set("final", "dither", 1.0 if self.dither else 0.0)
                self._set("final", "frame_idx", frame_idx)
                texs = ((0, out_tex),) if held is None else ((0, out_tex), (1, held))
                self._pass("final", fbo, texs, size or fbo.size)

            final(target, (w, h))
            if name == "output":             # valid until the next render or render_preview (they reuse the buffers)
                self.final_output = (final, (w, h))
            self._size_last = (w, h)
            if self.monitor is not None:
                try:                            # a rate-limited preview: every refresh is also a thumbnail
                    force = name == "preview" and self.preview_rate is not None and \
                        self.preview_rate <= 1.0 / self.monitor.period + 1e-6
                    self.monitor.step(name, w, h, final, force=force)
                except Exception as e:                   # a thumbnail must never cost the show its frame
                    self._notes["monitor_error"] += 1
                    self._last_error = "".join(traceback.format_exception_only(type(e), e)).strip()
        finally:
            try:
                target.use()        # leave the caller's framebuffer current: moderngl rebinds the last one used
            except Exception:
                pass
            self.timer.end()
            self._gc(name)

    def _audio(self, raw):
        """The plan's optional sound packet {level, bands: [8]} as clean numbers in 0..1 (zeros when missing)."""
        level, bands = 0.0, [0.0] * 8
        if isinstance(raw, dict):
            f = _finite(raw.get("level"))
            level = min(max(f, 0.0), 1.0) if f is not None else 0.0
            b = raw.get("bands")
            if isinstance(b, (list, tuple)):
                for i, v in enumerate(b[:8]):
                    f = _finite(v)
                    bands[i] = min(max(f, 0.0), 1.0) if f is not None else 0.0
        elif raw is not None:
            self._skip("audio_not_dict")
        return level, tuple(bands)

    def _limit(self, tg, out_tex, master, dt):
        """The output flash limiter for this frame. Returns (hold strength, held texture or None)."""
        lim = self._lim
        self._lim_t += dt
        for (gen, tags), data in self._lim_rb.poll():  # batches of earlier frames, oldest first
            if gen != self._lim_gen:
                continue                              # measured before the last switch-on
            g = np.frombuffer(data, np.float32).reshape(LIMIT_BATCH, _fl.CELLS, 4)
            for k, t in enumerate(tags):
                lim.push(t, g[k, :, 0], g[k, :, 1], g[k, :, 2])
                self._env.push(t, g[k, :, 0])
                self._lim_ms = (self._lim_t - t) * 1000.0  # how old the newest measurement is
        held_before = self._lim.strength > 0.0
        s = lim.step(dt)
        env = self._env.step(dt, holding=held_before and s > 0.0)
        # every pixel's own flash counter (a fine pattern that inverts leaves the cell means still), then the grid
        p_cur = "P%d" % tg.px
        f = "flash_px"
        self._set(f, "master", master)
        self._set(f, "red_ratio", _fl.RED_RATIO)
        self._set(f, "decay", math.exp(-max(dt, 0.0) / _fl.PX_TAU_S))
        self._set(f, "px_hot", _fl.PX_HOT)
        self._set(f, "th_y", _fl.DELTA_Y)
        self._set(f, "th_r", _fl.DELTA_RED)
        self._set(f, "dark", _fl.DARK_MAX)
        self._pass(f, tg.fbo["PX%d" % (1 - tg.px)], ((0, out_tex), (1, tg.tex[p_cur])), tg.size)
        tg.px = 1 - tg.px
        self._pass("measure_a", tg.fbo["MA"], ((0, tg.tex["PY"]),), tg.tex["MA"].size)
        k = len(self._lim_tags)
        self._set("measure_b", "grid", (float(_fl.GRID[0]), float(_fl.GRID[1])))
        self._set("measure_b", "row0", k * _fl.GRID[1])
        self._grid[1].viewport = (0, k * _fl.GRID[1], _fl.GRID[0], _fl.GRID[1])
        self._pass("measure_b", self._grid[1], ((0, tg.tex["MA"]),), _fl.GRID)
        self._lim_tags.append(self._lim_t)
        if len(self._lim_tags) == LIMIT_BATCH:
            self._grid[1].viewport = (0, 0) + self._grid[0].size
            if not self._lim_rb.start(self._grid[1], (self._lim_gen, tuple(self._lim_tags))):
                self._notes["limiter_readback_full"] += 1
            self._lim_tags = []
        if s <= 0.0:
            self._lim_live = False
            return 0.0, None
        if env is None:                               # engaged before any measurement came back: cannot happen
            env = np.zeros(_fl.CELLS)                 # (engaging needs measurements), but never hold garbage
        self._env_tex.write(np.ascontiguousarray(env, np.float32).tobytes())
        cap_y, cap_r, alpha = _fl.rise_caps(dt)
        cur = "S%d" % self._lim_s
        nxt = "S%d" % (1 - self._lim_s)
        self._set("limit", "master", master)
        self._set("limit", "cap_r", cap_r)
        self._set("limit", "init", 0.0 if self._lim_live else 1.0)
        self._set("limit", "row0", k * _fl.GRID[1])
        self._set("limit", "grid", (float(_fl.GRID[0]), float(_fl.GRID[1])))
        self._pass("limit", tg.fbo[nxt], ((0, out_tex), (1, tg.tex[cur]), (2, self._env_tex), (3, self._grid[0])),
                   tg.size)
        self._lim_s, self._lim_live = 1 - self._lim_s, True
        return s, tg.tex[nxt]

    # ------------------------------------------------------------------ GL helpers
    def _set(self, prog, name, value):
        cache = self._uni[prog]
        u = cache.get(name, 0)
        if u == 0:
            u = cache[name] = self.progs[prog].get(name, None)
        if u is not None:
            u.value = value

    def _pass(self, prog, fbo, textures, size):
        w, h = size
        self._set(prog, "res", (float(w), float(h)))
        self._set(prog, "aspect", w / float(h))
        fbo.use()
        for unit, tex in textures:
            tex.use(unit)
        self.vaos[prog].render(moderngl.TRIANGLES, vertices=3)
        self._fs["passes"] += 1

    def _values(self, params, raw):
        out = {}
        if raw is None:
            raw = {}
        elif not isinstance(raw, dict):
            self._skip("values_not_dict")
            raw = {}
        for p in params:
            v = raw.get(p.name, p.default)
            f = _finite(v)
            if f is None:
                self._skip("bad_value")
                f = float(p.default)
            if p.wrap:
                span = p.hi - p.lo
                f = p.lo + (f - p.lo) % span if span > 0 else p.lo
            else:
                f = min(max(f, p.lo), p.hi)
            if p.kind in ("int", "bool"):
                f = float(round(f))
            out[p.name] = f
        return out

    def _selection(self, sel):
        """(kind id, six floats) for a selection dict. Unknown or missing kinds act as 'all' and are counted."""
        if sel is None:
            return 0, (0.0,) * 6
        if not isinstance(sel, dict):
            self._skip("selection_not_dict")
            return 0, (0.0,) * 6
        kind = sel.get("kind", "all")
        if kind == "matte":
            self._notes["matte_unavailable"] += 1
            return 0, (0.0,) * 6
        if kind not in SEL_KINDS or kind not in _fx.SELECTIONS:
            self._skip("unknown_selection")
            return 0, (0.0,) * 6
        if kind == "all":
            return 0, (0.0,) * 6
        vals = self._values(_fx.SELECTIONS[kind]["params"], sel.get("values"))
        nums = [vals[p.name] for p in _fx.SELECTIONS[kind]["params"]]
        if kind == "depth":                          # the depth map of the clip this pass works on
            if self._depth_disabled:
                self._notes["lean_depth_disabled"] += 1
                return 0, (0.0,) * 6
            dm = self._depth_map(self._depth_ctx)
            if dm is None:
                return 0, (0.0,) * 6                 # no map (an issue is reported) or still loading: everything
            return SEL_KINDS[kind], tuple(nums + [0.0] * (6 - len(nums))), dm
        return SEL_KINDS[kind], tuple(nums + [0.0] * (6 - len(nums)))

    def _set_selection(self, prog, sel):
        kind, nums = sel[0], sel[1]
        self._set(prog, "sel_kind", kind)
        if kind:
            self._set(prog, "sel_p", nums)
        if kind == SEL_KINDS["depth"]:
            hd, frame, ctx = sel[2]
            self._set(prog, "dep_frame", float(frame))
            self._set(prog, "dep_a", ctx["a"])
            self._set(prog, "dep_b", ctx["b"])
            self._set(prog, "dep_fit", ctx["fit"])
            hd.bind(DEPTH_UNIT)

    # ------------------------------------------------------------------ depth maps
    def _depth_issue(self, cid, reason):
        if self._depth_issues.get(cid) != reason:
            self._depth_issues.pop(cid, None)
            self._depth_issues[cid] = reason
            while len(self._depth_issues) > MAX_DEPTH_ISSUES:
                self._depth_issues.popitem(last=False)
        self._notes["depth_unavailable"] += 1

    def _depth_map(self, ctx):
        """(handle, frame, ctx) of the depth map for a pass's clip context, or None: no clip (the composition chain,
        an effect layer), no map in the sidecar, a map that failed to load (each reported in stats()["depth_issues"])
        or one still loading (quietly: the selection acts as the whole picture until it is there)."""
        if ctx is None:
            self._notes["depth_no_clip"] += 1
            return None
        cid = ctx["cid"]
        if ctx.get("reason"):
            self._depth_issue(cid, ctx["reason"])
            return None
        now = time.monotonic()
        hit = self._depth_paths.get(cid)
        if hit is None or (hit[0] is None and now - hit[1] > DEPTH_RETRY_S):
            path = None
            if self.resolve_depth is not None:
                try:
                    path = self.resolve_depth(cid)
                except Exception:
                    path = None
            hit = self._depth_paths[cid] = (str(path) if path else None, now)
            if len(self._depth_paths) > 512:
                self._depth_paths.clear()
        if hit[0] is None:
            self._depth_issue(cid, "the clip has no depth map (no control_maps.depth in its sidecar)")
            return None
        did = cid + DEPTH_SUFFIX
        self.cache.want(did, hit[0])
        hd = self.cache.get(did)
        if hd is None:
            st = getattr(self.cache, "status", None)
            s = st(did) if callable(st) else None
            if getattr(s, "state", None) == "failed":
                self._depth_issue(cid, "the depth map failed to load: %s" % (getattr(s, "error", None) or "unknown error"))
            else:
                self._notes["depth_loading"] += 1
            return None
        ready = int(hd.frames_ready)
        if ready < 1:
            return None
        self._depth_issues.pop(cid, None)
        return hd, min(int(ctx["frame"]), ready - 1), ctx

    # ------------------------------------------------------------------ state store
    def _st(self, key, name):
        st = self._state.get(key)
        if st is None:
            st = self._state[key] = dict(pass_=name, phase=0.0)
        st["used"] = self._frame_no[name]
        return st

    def _gc(self, name):
        now = self._frame_no[name]
        for k in [k for k, s in self._state.items() if s["pass_"] == name and now - s["used"] > STATE_TTL]:
            s = self._state.pop(k)
            if s.get("hist") is not None:
                self._hist_free.append(s["hist"])
            if s.get("isf") is not None:
                s["isf"].release()
            if s.get("flow") is not None:
                s["flow"].release()
        for s in self._state.values():                # its place in the chain went to another effect
            i = s.get("isf")
            if i is not None and s["pass_"] == name and i.used is not None and now - i.used > STATE_TTL:
                s.pop("isf").release()

    def _acquire_hist(self, size):
        for i, h in enumerate(self._hist_free):
            if h["size"] == size:
                return self._hist_free.pop(i)
        if self._hist_free:                           # a free buffer of another size: replace it (no growth)
            old = self._hist_free.pop(0)
            old["fbo"].release()
            old["tex"].release()
        elif self._hist_total < TRAIL_POOL:
            self._hist_total += 1
        else:
            return None
        tex = self.ctx.texture(size, 4, dtype=self._working_dtype)
        tex.repeat_x = tex.repeat_y = False
        tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.created["trails"] += 2
        return dict(size=size, tex=tex, fbo=self.ctx.framebuffer([tex]))

    # ------------------------------------------------------------------ layers
    def _layer(self, layer, fs):
        if not isinstance(layer, dict):
            raise _Skip("layer_not_dict")
        op = _finite(layer.get("opacity"))
        if op is None:
            raise _Skip("bad_layer_opacity")
        op = min(max(op, 0.0), 1.0)
        draws = layer.get("draws")
        if not isinstance(draws, list):
            raise _Skip("draws_not_list")
        if op <= 0.0:
            return
        if layer.get("fx_layer") is True:            # only a layer the transport marks is an effect layer
            if draws:
                self._notes["fx_layer_draws_ignored"] += 1
            self._effect_layer(layer, op, fs)
            return
        if not draws:                                # e.g. a clip layer whose clip stopped: nothing, effects or not
            return
        blend = layer.get("blend")
        if blend not in _fx.BLENDS or ("comp_%s" % blend) not in self.progs:
            raise _Skip("unknown_blend")
        uid = layer.get("uid", layer.get("layer"))
        try:
            hash(uid)
        except TypeError:
            uid = repr(uid)
        tg = fs["tg"]
        # one draw with no reveal: the layer works straight on the clip buffers (no copy into the layer buffer)
        lay = dict(i=0, blend=blend, direct=len(draws) == 1 and isinstance(draws[0], dict)
                   and draws[0].get("reveal") is None)
        if not lay["direct"]:
            tg.fbo["L0"].clear(0.0, 0.0, 0.0, 0.0)
        drawn = 0
        for di, d in enumerate(draws):
            if di >= MAX_DRAWS:
                self._skip("too_many_draws")
                break
            try:
                drawn += self._draw(d, uid, lay, fs)
            except _Skip as s:
                self._skip(s.reason)
            except Exception as e:
                self._skip("draw_error")
                self._last_error = "".join(traceback.format_exception_only(type(e), e)).strip()
        if not drawn:
            return
        self._fs["layers"] += 1
        effects = layer.get("effects")
        # the layer's effects and key work on the picture of its (last) clip: a depth selection uses that clip's map,
        # unless the clip travels with a motion (its instances are no longer where the map says)
        self._depth_ctx = lay.get("depth")
        sel = self._selection(layer.get("selection"))
        pair, li = "L", lay["i"]
        if lay.get("c") is not None:                  # the direct path: the picture is in C<ci>, at draw opacity dop
            ci, dop = lay["c"]
            no_fx = not (isinstance(effects, list) and any(isinstance(e, dict) and e.get("enabled", True) is not False
                                                          for e in effects))
            if dop >= 1.0:
                pair, li = "C", ci                    # exactly the picture the layer buffer would have held
            elif no_fx and not sel[0] and blend in ("add", "alpha"):
                pair, li, op = "C", ci, op * dop      # these blends are linear in the layer: fold the opacity in
            else:
                tg.fbo["L0"].clear(0.0, 0.0, 0.0, 0.0)
                self._set("blend_add", "op", dop)
                self._pass("blend_add", tg.fbo["L1"], ((0, tg.tex["C%d" % ci]), (1, tg.tex["L0"])), tg.size)
                li = 1
        self._launch = None
        li = self._chain(effects, pair, li, (fs["name"], uid, "layer"), fs)
        if sel[0]:
            self._set_selection("key", sel)
            self._pass("key", tg.fbo["%s%d" % (pair, 1 - li)], ((0, tg.tex["%s%d" % (pair, li)]),), tg.size)
            li = 1 - li
        prog = "comp_" + blend
        self._set(prog, "op", op)
        if blend in _fx.KEY_BLENDS:
            raw = layer.get("values")
            kv = self._values(KEY_PARAMS, raw if isinstance(raw, dict) else None) if KEY_PARAMS else {}
            if not isinstance(raw, dict) or "key_threshold" not in raw:
                kv["key_threshold"] = KEY_DEFAULTS["key_threshold"]
            if not isinstance(raw, dict) or "key_soft" not in raw:
                kv["key_soft"] = KEY_DEFAULTS["key_soft"]
            self._set(prog, "key_th", kv["key_threshold"])
            self._set(prog, "key_soft", kv["key_soft"])
        o = fs["o"]
        self._pass(prog, tg.fbo["O%d" % (1 - o)], ((0, tg.tex["%s%d" % (pair, li)]), (1, tg.tex["O%d" % o])), tg.size)
        fs["o"] = 1 - o

    def _effect_layer(self, layer, op, fs):
        """No clip, some effects: O = mix(O, chain(O), opacity * layer selection mask computed from O). The chain
        reads O directly and ping-pongs in the layer buffers; one last pass mixes into the other output buffer, so
        no copy of O is ever made. The blend mode is ignored."""
        effects = layer.get("effects")
        if not isinstance(effects, list) or not any(isinstance(e, dict) and e.get("enabled", True) is not False
                                                    for e in effects):
            return
        uid = layer.get("uid", layer.get("layer"))
        try:
            hash(uid)
        except TypeError:
            uid = repr(uid)
        tg, o = fs["tg"], fs["o"]
        self._depth_ctx = self._launch = None        # the composite has no single clip: depth acts as everything
        i = self._chain(effects, "L", 1, (fs["name"], uid, "below"), fs, src=tg.tex["O%d" % o])
        if not self._chain_ran:
            return
        self._fs["layers"] += 1
        self._set("fxlayer", "op", op)
        self._set_selection("fxlayer", self._selection(layer.get("selection")))
        self._pass("fxlayer", tg.fbo["O%d" % (1 - o)], ((0, tg.tex["L%d" % i]), (1, tg.tex["O%d" % o])), tg.size)
        fs["o"] = 1 - o

    def _clip_ok_for_lean(self, cid, path=None, handle=None):
        """True when clip `cid` is within Lean Mode resolution and single-clip VRAM limits."""
        gate = getattr(self, "_lean_gate", None)
        prof = getattr(self, "_lean_profile", None)
        if gate is None or not getattr(prof, "active", False) or cid.startswith("live:"):
            return True
        allowed = getattr(self, "_clip_allowed", None)
        if allowed is None:
            allowed = self._clip_allowed = {}
        cached = allowed.get(cid)
        if cached is not None:
            if not cached:
                self._notes["lean_clip_blocked"] += 1
            return cached
        info = None
        if handle is not None:
            w, h = int(getattr(handle, "width", 0) or 0), int(getattr(handle, "height", 0) or 0)
            if w > 0 and h > 0:
                info = dict(id=cid, width=w, height=h, frames=int(getattr(handle, "frames", 1) or 1),
                            codec=str(getattr(handle, "format", None) or "hap"))
        elif path:
            try:
                sc_path = Path(path).with_suffix(".loop.json")
                if sc_path.is_file():
                    raw = json.loads(sc_path.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        w, h = int(raw.get("width") or 0), int(raw.get("height") or 0)
                        if w > 0 and h > 0:
                            info = dict(id=cid, width=w, height=h, frames=int(raw.get("frames") or 1),
                                        codec=str(raw.get("codec") or "hap"))
            except Exception:
                info = None
        if info is None:
            return True
        ok = gate.classify_clip(info).cost == "live-ok"
        allowed[cid] = ok
        if not ok:
            self._notes["lean_clip_blocked"] += 1
        return ok

    def _dive_transform(self, reveal, fs):
        """Return (zc, zf, bright) for dive / dive_out reveals, bypassed when dive is degraded."""
        if reveal is None or "dive" in self._degraded_transitions:
            return (0.0, 0.0), 1.0, 1.0
        if reveal["kind"] == "dive":
            e = 1.0 - (1.0 - reveal["progress"]) ** 2
            return (reveal["x"], reveal["y"]), max(DIVE_IN_FROM + (1.0 - DIVE_IN_FROM) * e, self._dive_cover(reveal, fs)), 1.0
        if reveal["kind"] == "dive_out":
            p = reveal["progress"]
            return (reveal["x"], reveal["y"]), 1.0 + (DIVE_OUT_TO - 1.0) * p, 1.0 - (1.0 - DIVE_OUT_DIM) * p
        return (0.0, 0.0), 1.0, 1.0

    def _handle(self, cid):
        if not self._clip_ok_for_lean(cid):
            return None
        if self.resolve_path is not None:
            try:
                path = self.resolve_path(cid)
            except Exception:
                path = None
            if path:
                if not self._clip_ok_for_lean(cid, path=path):
                    return None
                self.cache.want(cid, path)
        h = self.cache.get(cid)
        if h is None:
            st = getattr(self.cache, "status", None)
            s = st(cid) if callable(st) else None
            self._notes["clip_failed" if getattr(s, "state", None) == "failed" else "clip_not_ready"] += 1
            return None
        if not self._clip_ok_for_lean(cid, handle=h):
            return None
        return h

    def _draw(self, d, uid, lay, fs):
        if not isinstance(d, dict):
            raise _Skip("draw_not_dict")
        cid = d.get("clip_id")
        if not isinstance(cid, str) or not cid:
            raise _Skip("bad_clip_id")
        op = _finite(d.get("opacity"))
        if op is None:
            raise _Skip("bad_draw_opacity")
        op = min(max(op, 0.0), 1.0)
        frame = _finite(d.get("frame"))
        if frame is None:
            raise _Skip("bad_frame")
        reveal = d.get("reveal")
        if reveal is not None:
            if not isinstance(reveal, dict) or reveal.get("kind") not in REVEALS:
                raise _Skip("bad_reveal")
            rv = dict(kind=reveal["kind"])
            for k, lo, hi, dflt in (("progress", 0.0, 1.0, 1.0), ("soft", 0.0, 1.0, 0.05), ("x", -1.0, 1.0, 0.0),
                                    ("y", -1.0, 1.0, 0.0), ("fade", 0.0, 1.0, 1.0)):
                f = _finite(reveal.get(k, dflt))
                if f is None:
                    self._skip("bad_value")
                    f = dflt
                rv[k] = min(max(f, lo), hi)
            reveal = rv
        additive = reveal is None or reveal["kind"] == "dive_out"
        if additive and op <= 0.0:
            return 0
        gname = _fx.gen_name(cid)
        if gname is None and cid.startswith(_fx.GEN_PREFIX):
            raise _Skip("unknown_generator")
        if gname is None and cid.startswith(_fx.MODEL_PREFIX):
            raise _Skip("bad_model_name")
        if gname is not None:                         # a generator: drawn by its own shader, no clip cache
            if gname != _fx.MODEL_BANK and gname in self._blocked_generators:
                self._notes["lean_generator_blocked"] += 1
                return 0
            return self._gen_draw(d, gname, cid, uid, lay, fs, op, reveal, additive)
        h = self._handle(cid)
        if h is None:
            return 0
        ready, total = int(h.frames_ready), int(h.frames)
        if ready < 1 or h.width <= 0 or h.height <= 0:
            return 0
        f = int(min(max(frame, 0.0), ready - 1, max(total - 1, 0)))
        tv = self._values(CLIP_PARAMS.values(), d.get("values"))
        fmt_name = getattr(h, "format", None)
        fid = getattr(h, "format_id", None)
        if not isinstance(fid, int):
            fid = self._format_ids.get(fmt_name, 0) if isinstance(self._format_ids, dict) else 0
        clip_alpha = fmt_name == "hap_alpha" or bool(getattr(h, "has_alpha", False))
        zc, zf, bright = self._dive_transform(reveal, fs)
        tg = fs["tg"]
        s = self._set
        mo = self._motion_of(d)
        f2, fb = self._blend_frames(d, f, ready, total)
        f, f2, fb = self._stream_layers(h, f, f2, fb)
        s("draw", "frame", float(f))
        s("draw", "frame2", float(f2))
        s("draw", "fblend", fb)
        s("draw", "fmt", int(fid))
        s("draw", "straight", 1.0 if clip_alpha and not getattr(h, "premultiplied", False) else 0.0)
        s("draw", "clip_aspect", h.width / float(h.height))
        s("draw", "taps", self._taps(h, tg.size, tv["scale"] * zf if mo is None else 1.0, mo is not None))
        if mo is None:
            s("draw", "fit", 0.0)
            s("draw", "tr", (tv["x"], tv["y"]))
            s("draw", "scale", tv["scale"])
            s("draw", "turn", tv["rotate"])
            s("draw", "zc", zc)
            s("draw", "zf", zf)
            s("draw", "bright", bright)
            luma_key = lay["blend"] == "alpha" and not clip_alpha and not self._keys_itself(d)
            late_key = luma_key and self._has_effects(d)       # keyed after the draw's effects (see LUMAKEY)
            s("draw", "luma_alpha", 1.0 if luma_key and not late_key else 0.0)
        else:                       # the whole picture, once, untransformed: the instances carry the transform
            late_key = False
            s("draw", "fit", 1.0)
            s("draw", "tr", (0.0, 0.0))
            s("draw", "scale", 1.0)
            s("draw", "turn", 0.0)
            s("draw", "zc", (0.0, 0.0))
            s("draw", "zf", 1.0)
            s("draw", "bright", 1.0)
            s("draw", "luma_alpha", 0.0)            # an opaque clip is opaque inside its rectangle; a key can clear it
        h.bind(2)
        self._pass("draw", tg.fbo["C0"], (), tg.size)
        self._fs["draws"] += 1
        # what a depth selection needs to find this clip's depth map and place it as DRAW placed the clip (looked up
        # only when a depth selection is used). The clip's own effects see the picture as drawn here (a motion's
        # source is drawn whole and untransformed); the layer's see it after the motion: no map fits that.
        ca = h.width / float(h.height)
        if mo is None:
            dctx = dict(cid=cid, frame=f, a=(tv["x"], tv["y"], tv["scale"], tv["rotate"]), b=(ca, zc[0], zc[1], zf), fit=0.0)
        else:
            dctx = dict(cid=cid, frame=f, a=(0.0, 0.0, 1.0, 0.0), b=(ca, 0.0, 0.0, 1.0), fit=1.0)
        self._depth_ctx = dctx
        lay["depth"] = dctx if mo is None else dict(cid=cid, reason="the clip travels with a motion")
        self._launch = d.get("launch")
        ci = self._chain(d.get("effects"), "C", 0, (fs["name"], uid, cid), fs)
        if late_key:
            ci = self._lumakey(ci, tg)
        if mo is not None:
            ci = self._instances(mo, ci, h.width / float(h.height), tv, zc, zf, bright, fs)
        return self._finish_draw(ci, lay, fs, op, reveal, additive)

    def _gen_draw(self, d, gname, cid, uid, lay, fs, op, reveal, additive):
        """A generator in place of a clip: its shader draws into C0 with the draw's transform (a transition's zoom and
        brightness too), then the draw goes on like a clip's. Generators do not travel with motions."""
        tv = self._values(CLIP_PARAMS.values(), d.get("values"))
        raw = d.get("gen")
        vals = self._values(_fx.GEN_SPECS[gname]["params"], raw if isinstance(raw, dict) or raw is None else "x")
        zc, zf, bright = self._dive_transform(reveal, fs)
        st = self._st((fs["name"], uid, cid, "gen"), fs["name"])
        if self._once(st, fs):                        # speed is cycles per 4 beats, integrated (no jump when driven)
            step = fs["dbeat"] if fs["has_beat"] else fs["dt"] * (fs["bpm"] or 120.0) / 60.0
            st["phase"] = (st["phase"] + vals.get("speed", 0.0) * step / 4.0) % _mo.MOTION_PERIOD
            st["beat"] = (st.get("beat", 0.0) + step) % _mo.MOTION_PERIOD
            if gname == _fx.MODEL_BANK:               # the skin's scroll and the flight, integrated like the turn
                st["skin_shift"] = (st.get("skin_shift", 0.0) + vals.get("skin_scroll", 0.0) * step / 4.0) % _mo.MOTION_PERIOD
                st["fly_v"] = _models.fly_speed_step(st.get("fly_v"), vals.get("fly_speed", 0.0), fs["dt"], vals.get("fly_glide", 0.0))
                st["fly_pos"] = (st.get("fly_pos", 0.0) + st["fly_v"] * step / 4.0) % 1.0    # lengths flown, wrapped
                st["cruise"] = _models.cruise_step(st.get("cruise", (0.0, 0.0)), vals.get("cruise", 0.0), step)   # close flight
                self._morph_step(st, vals, step, fs)
        prog, s, held = "gen_" + gname, self._set, None
        tg = fs["tg"]
        textures = ()
        if gname == _tx.GEN:                          # a text: its letters first, as masks, then placed like a generator
            spec = d.get("text")
            xf = dict(tr=(tv["x"], tv["y"]), scale=tv["scale"], turn=tv["rotate"], zc=zc, zf=zf)
            masks = self._text.draw((fs["name"], uid, spec.get("id")), spec, vals, xf, tg.size) if isinstance(spec, dict) else None
            if masks is None:
                return 0                              # nothing typed, or its letters are still being made
            s(prog, "masks", 0)
            textures = ((0, masks),)
        if gname in ("room_neon", "room_blocks", "room_hands", "room_shadows", "room_sanctuary", "room_lamps"):      # looks on the real room: the output pass draws them on the wall; preview and recordings do not have them
            return 0
        if gname == "room_scene":                     # figures in the room: drawn at the projector's own places, so nothing moves them but the room
            spec = d.get("figures")
            if not isinstance(spec, dict) or spec["mapped"] and fs["name"] != "preview":
                return 0                              # with real surfaces the output pass draws them on the wall (stage.mapping.output_pass)
            tex = self.figures().draw(spec["show"], tg.size)
            if tex is None:
                return 0
            prog, textures, vals = "gen_isf", ((0, tex),), {}
            zc, zf, bright, tv = (0.0, 0.0), 1.0, bright * vals.get("light", raw.get("light", 1.0) if isinstance(raw, dict) else 1.0), dict(tv, x=0.0, y=0.0, scale=1.0, rotate=0.0)
        if _fx.is_isf(gname):                         # an ISF shader draws its own picture; it is then placed like any other
            tex = self.isf.run(gname, st, vals, tg.size, fs["dt"], self._frame_no[fs["name"]], bands=fs["audio"])
            if tex is None:
                self._notes["isf_not_ready"] += 1
                return 0
            prog, textures, vals = "gen_isf", ((0, tex),), {}
        if gname in FLOW_GENERATORS:                  # liquid and smoke: the flow moves on, then its picture is placed
            fst = self._st((fs["name"], uid, cid, "flow", d.get("launch")), fs["name"])
            got = self._flow.ink(fst, gname, vals, tg.size, fs["dt"], self._clock[fs["name"]], advance=self._once(fst, fs))
            if got is None:
                self._notes["flow_full"] += 1
                return 0
            textures = ((0, got[0]), (1, got[1]), (2, got[2]))
            for k, v in got[3].items():
                s(prog, k, v)
            held = fst["flow"]
            s(prog, "hold", self._flow.hold(held, vals, fs["dt"]))
            if held.last is not None:
                textures += ((3, held.last.tex["last"]),)
        if gname == _fx.MODEL_BANK:                   # a 3D model: drawn with depth first, then placed like a generator
            wob = vals["wobble"] * _models.WOBBLE_MAX * math.sin(math.pi * st.get("beat", 0.0))
            beat = st.get("beat", 0.0)
            scene = d.get("scene") if _models.scene_parse(d.get("scene")) is not None else None
            if scene is not None:                     # a 3D scene: no fly-through, no copies (DESIGN.md "3D scenes")
                vals = dict(vals, fly=0.0, copies=1, spread=0.0)
            morph, spin = self._morph(d, vals, st, fs, uid)
            warm = d.get("morph_warm")
            pics = self._models.draw(cid, vals, spin * 2.0 * math.pi, wob, tg.size, beat=beat,
                                     skin=self._skin(d.get("skin"), vals, st), fly_pos=st.get("fly_pos", 0.0),
                                     cell=(fs["name"], uid), scene=scene, cruise=st.get("cruise", (0.0, 0.0))[0],
                                     morph=morph, warm=warm if isinstance(warm, (list, tuple)) else None,
                                     pose=d.get("pose"), wrap=d.get("wrap"))
            if pics is None:
                return 0                              # loading, or it cannot be read (stats()["models"]["issues"])
            if pics.pose is not None:                 # the camera stood at the projector (models.pose_view): the picture
                tv = dict(tv, x=0.0, y=0.0, scale=1.0, rotate=0.0)     # goes out as drawn, or it misses the object:
                zc, zf = (0.0, 0.0), 1.0                               # no placement, no transition zoom
                vals = dict(vals, size=1.0)
                at = _models.pose_parse(d.get("pose"))[1]
                s(prog, "inset_px", (tg.size[0] / at[0], tg.size[1] / at[1]))
            else:
                vals = dict(vals, inset=0.0)          # no real object to stay inside of
            s(prog, "m_dist", pics.pose if pics.pose is not None else _models.LOOK_DIST)
            textures = tuple((u, t) for u, t in zip((2, 3, 4, _models.BLOOM_UNIT), pics) if t is not None)
            s(prog, "mres", (float(tg.size[0]), float(tg.size[1])))
            s(prog, "mbeat", beat)
            s(prog, "has_aura", 1.0 if pics.aura is not None else 0.0)
            s(prog, "has_bloom", 1.0 if pics.bloom is not None else 0.0)
            s(prog, "bloom_tex", _models.BLOOM_UNIT)
            fl = pics.fly                             # a fly-through: the far plane and view angle (the fog, the edges)
            s(prog, "fly_far", fl[0] if fl else 0.0)
            s(prog, "fly_tan", (fl[1], fl[2]) if fl else (0.0, 0.0))
            s(prog, "fly_ydir", fl[3] if fl else (0.0, 0.0, 0.0))
        for k, v in vals.items():
            s(prog, "u_" + k, v)
        s(prog, "phase", st["phase"])
        s(prog, "level", fs["audio"][0])
        s(prog, "bands", fs["audio"][1])
        s(prog, "tr", (tv["x"], tv["y"]))
        s(prog, "scale", tv["scale"])
        s(prog, "turn", tv["rotate"])
        s(prog, "zc", zc)
        s(prog, "zf", zf)
        s(prog, "bright", bright)
        luma_key = lay["blend"] == "alpha" and not self._keys_itself(d) and gname not in (_fx.MODEL_BANK, _tx.GEN, "room_scene")   # these have alpha
        late_key = luma_key and self._has_effects(d)                    # keyed after its effects (see LUMAKEY)
        s(prog, "luma_alpha", 1.0 if luma_key and not late_key else 0.0)
        self._pass(prog, tg.fbo["C0"], textures, tg.size)
        if held is not None:
            self._flow.keep(held, tg.tex["C0"], tg.size, self._working_dtype)
        self._fs["draws"] += 1
        self._depth_ctx = dict(cid=cid, reason="a generator or 3D model has no depth map")
        lay["depth"] = self._depth_ctx
        self._launch = d.get("launch")
        ci = self._chain(d.get("effects"), "C", 0, (fs["name"], uid, cid), fs)
        if late_key:
            ci = self._lumakey(ci, tg)
        return self._finish_draw(ci, lay, fs, op, reveal, additive)

    @staticmethod
    def _morph_step(st, vals, step, fs):
        """A model clip's morph state, once a frame: the forms travelled by `morph_speed`, the waves' slow phase, and
        the bass and the highs followed smoothly (the bass slowly: its waves are large and slow)."""
        st["morph_trav"] = (st.get("morph_trav", 0.0) + vals.get("morph_speed", 0.0) * step / 4.0) % 60.0
        st["morph_wph"] = (st.get("morph_wph", 0.0) + step * 0.6) % (2.0 * math.pi * 1000.0)
        bands = fs["audio"][1]
        low, high = max(bands[0], bands[1]), max(bands[5], bands[6], bands[7])
        dt = min(max(float(fs["dt"]), 0.0), 0.25)
        for key, x, tau in (("morph_low", low, 0.30), ("morph_high", high, 0.07)):
            old = st.get(key, 0.0)
            st[key] = old + (x - old) * (1.0 - math.exp(-dt / tau))

    def _morph(self, d, vals, st, fs, uid):
        """(what Models.draw needs to draw this clip as a 3D morph, or None; the spin to draw it at, in turns). A
        transition's morph (its `pos`) carries the leaving clip's spin over into this clip's, the short way round."""
        spin = st["phase"]
        mo = _morph.parse(d.get("morph"))
        if mo is None:
            return None, spin
        models = mo["models"]
        i, j, t, bump = _morph.place(len(models), mo["pos"], vals.get("morph", 0.0), st.get("morph_trav", 0.0),
                                     vals.get("morph_snap", 0.6))
        if mo["pos"] is not None and mo["back"] is not None:
            old = self._state.get((fs["name"], uid, mo["back"]["clip_id"], "gen"))
            if old is not None and old is not st:
                p = min(max(mo["pos"], 0.0), 1.0)
                s = p * p * (3.0 - 2.0 * p)
                a = old.get("phase", 0.0)
                spin = a + (((spin - a + 0.5) % 1.0) - 0.5) * s
        u = _morph.share(len(models), mo["pos"], vals.get("morph", 0.0), st.get("morph_trav", 0.0))
        return dict(a=models[i], b=models[j], t=t, u=u, bump=bump, mode=mo["mode"], low=st.get("morph_low", 0.0),
                    high=st.get("morph_high", 0.0), wph=st.get("morph_wph", 0.0), beat=st.get("beat", 0.0),
                    transition=mo["pos"] is not None, mesh=[d.get("clip_id")] if mo["pos"] is not None else None), spin

    def _skin(self, skin, vals, st):
        """What Models.draw needs to wrap the draw's skin clip onto a model: dict(handle, frame, fmt, alpha, shift),
        or None (no skin, `skin` at 0, a malformed one, or the clip has no frame ready yet: the model is drawn plain)."""
        if not isinstance(skin, dict) or vals.get("skin", 0.0) <= 0.0:
            return None
        cid, frame = skin.get("clip_id"), _finite(skin.get("frame"))
        if not isinstance(cid, str) or not cid or frame is None or cid.startswith((_fx.GEN_PREFIX, _fx.MODEL_PREFIX)):
            return None
        h = self._handle(cid)
        if h is None:
            return None
        ready, total = int(h.frames_ready), int(h.frames)
        if ready < 1 or h.width <= 0 or h.height <= 0:
            return None
        fmt_name = getattr(h, "format", None)
        fid = getattr(h, "format_id", None)
        if not isinstance(fid, int):
            fid = self._format_ids.get(fmt_name, 0) if isinstance(self._format_ids, dict) else 0
        has_alpha = fmt_name == "hap_alpha" or bool(getattr(h, "has_alpha", False))
        alpha = 0 if not has_alpha else 2 if getattr(h, "premultiplied", False) else 1
        fi = int(min(max(frame, 0.0), ready - 1, max(total - 1, 0)))
        if getattr(h, "streaming", False):
            fi = h.layer_for(fi)
        return dict(handle=h, frame=float(fi), fmt=fid,
                    alpha=alpha, shift=st.get("skin_shift", 0.0))

    @staticmethod
    def _has_effects(d):
        e = d.get("effects")
        return isinstance(e, list) and any(isinstance(x, dict) and x.get("enabled", True) is not False for x in e)

    @staticmethod
    def _keys_itself(d):
        """A draw whose effects include a chroma key gets its alpha from that key, not from its brightness (else the
        dark parts of a keyed subject would vanish with the green)."""
        e = d.get("effects")
        return isinstance(e, list) and any(isinstance(x, dict) and x.get("enabled", True) is not False
                                           and x.get("type") in KEYING_EFFECTS for x in e)

    def _lumakey(self, ci, tg):
        """The brightness key of an opaque picture on an alpha layer, after its effects: C<ci> -> C<1 - ci>."""
        self._pass("lumakey", tg.fbo["C%d" % (1 - ci)], ((0, tg.tex["C%d" % ci]),), tg.size)
        return 1 - ci

    def _finish_draw(self, ci, lay, fs, op, reveal, additive):
        """Hand the finished clip picture in C<ci> to its layer: directly (see _layer) or through its reveal."""
        tg, s = fs["tg"], self._set
        if lay.get("direct"):                         # the layer takes the picture from C<ci> (see _layer)
            lay["c"] = (ci, op)
            return 1
        li = lay["i"]
        src, dst = tg.tex["C%d" % ci], tg.fbo["L%d" % (1 - li)]
        texs = ((0, src), (1, tg.tex["L%d" % li]))
        if additive:
            s("blend_add", "op", op)
            self._pass("blend_add", dst, texs, tg.size)
        elif reveal["kind"] in self._degraded_transitions:
            # Lean Mode: degrade morph/soup/dive to a linear crossfade mix(A, B * op, progress)
            self._notes["lean_transition_degraded"] += 1
            s("blend_iris", "op", op)
            s("blend_iris", "radius", 1.0e6)
            s("blend_iris", "width", 1.0e-3)
            s("blend_iris", "ctr", (0.0, 0.0))
            s("blend_iris", "fade", reveal["progress"])
            self._pass("blend_iris", dst, texs, tg.size)
        elif reveal["kind"] == "morph":
            p = reveal["progress"]
            s("blend_morph", "op", op)
            s("blend_morph", "prog", p)
            s("blend_morph", "amp", 0.03 * math.sin(math.pi * p) if 0.0 < p < 1.0 else 0.0)
            self._pass("blend_morph", dst, texs, tg.size)
        elif reveal["kind"] == "soup":
            s("blend_soup", "op", op)
            s("blend_soup", "prog", reveal["progress"])
            s("blend_soup", "soft", min(max(float(reveal.get("soft", 0.3)), 0.02), 1.0))
            self._pass("blend_soup", dst, texs, tg.size)
        else:
            radius, width = self._iris(reveal, fs)
            s("blend_iris", "op", op)
            s("blend_iris", "radius", radius)
            s("blend_iris", "width", width)
            s("blend_iris", "ctr", (reveal["x"], reveal["y"]))
            s("blend_iris", "fade", reveal["fade"])
            self._pass("blend_iris", dst, texs, tg.size)
        lay["i"] = 1 - li
        return 1

    @staticmethod
    def _stream_layers(h, f, f2, fb):
        """A streamed long clip (stage.decode.cache, `layer_for`) keeps a ring of frames: the texture layers that hold
        frame f (and its blend partner, left out when it is not in the ring). A whole clip: unchanged."""
        lf = getattr(h, "layer_for", None)
        if not callable(lf) or not getattr(h, "streaming", False):
            return f, f2, fb
        l1 = lf(f)
        l2 = lf(f2, peek=True) if fb > 0.0 else None
        return (l1, l1, 0.0) if l2 is None else (l1, l2, fb)

    def _blend_frames(self, d, f, ready, total):
        """(second frame, its weight) for frame blending: the draw's position * frames, wrapped at the loop end, falls
        between frame f and the next. Only when the plan's frame agrees with its position (a plan that sets frame
        alone keeps an exact single frame) and the next frame is loaded."""
        if not self.frame_blend or total < 2:
            return f, 0.0
        pos, n = _finite(d.get("position")), d.get("frames")
        n = None if isinstance(n, bool) else _finite(n)          # NaN or inf frames: no blending, never a raise
        if pos is None or n is None or abs(n) > 1.0e9 or int(n) != total:
            return f, 0.0
        x = (pos % 1.0) * total
        i0 = int(math.floor(x))
        frac = x - i0
        if i0 % total != f or frac < 1.0e-6:
            return f, 0.0
        f2 = (f + 1) % total                          # the last frame blends into the first (a loop)
        return (f2, frac) if f2 < ready else (f, 0.0)

    def _taps(self, h, size, zoom, contain):
        """Samples per axis for a shrunk picture: the clip's texels per output pixel, rounded up (1 = one sample)."""
        if not self.filter_minified or zoom <= 0.0:
            return 1.0
        w, hh = size
        a, ca = w / float(hh), h.width / float(h.height)
        cover_y = (1.0 if ca >= a else a / ca) if not contain else (a / ca if ca >= a else 1.0)
        fp = h.height / (hh * cover_y * zoom)          # clip texels per output pixel, vertically (and horizontally)
        return float(min(max(math.ceil(fp - 0.2), 1), MINIFY_TAPS))

    @classmethod
    def _dive_cover(cls, rv, fs):
        """The smallest zoom (about the reveal centre) at which the incoming picture, which covers the screen at
        zoom 1, still covers the visible part of the opening circle's bounding box (soft edge included)."""
        radius, width = cls._iris(rv, fs)
        r = radius + 0.5 * width
        if r <= 0.0:
            return 0.0
        a = fs["w"] / float(fs["h"])
        need = 0.0
        for c, half in ((rv["x"] * a, a), (rv["y"], 1.0)):
            lo, hi = max(c - r, -half), min(c + r, half)          # the box, clipped to the screen
            for reach, room in ((c - lo, c + half), (hi - c, half - c)):
                if reach > 0.0:
                    need = max(need, reach / room if room > 1e-9 else 1.0)
        return min(need, 1.0)

    @staticmethod
    def _iris(rv, fs):
        """Circle radius and edge width (aspect units: 1 = half the screen height) for an iris at rv's progress.
        The radius eases with the square root of progress so the opened AREA grows evenly in time; at progress 1
        the whole soft edge has passed the corner farthest from the centre."""
        a = fs["w"] / float(fs["h"])
        cx, cy = rv["x"] * a, rv["y"]
        far = max(math.hypot(sx * a - cx, sy - cy) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0))
        width = max(rv["soft"] * 2.0 * a, 2.0 / fs["h"])
        p = rv["progress"]
        if p <= 0.0:
            return -width, width
        return -0.5 * width + (far + width) * math.sqrt(p), width

    # ------------------------------------------------------------------ motions
    def _motion_of(self, d):
        """(kind, clamped values, phase) of a draw's motion, or None for "none", a missing or a broken motion."""
        m = d.get("motion")
        if m is None:
            return None
        if not isinstance(m, dict):
            self._skip("motion_not_dict")
            return None
        kind = m.get("kind", "none")
        if kind == "none":
            return None
        if not isinstance(kind, str) or kind not in MOTION_KINDS or kind not in _fx.MOTIONS:
            self._skip("unknown_motion")
            return None
        vals = self._values(_fx.MOTIONS[kind]["params"], m.get("values"))
        ph = _finite(m.get("phase", 0.0))
        if ph is None:
            self._skip("bad_value")
            ph = 0.0
        return kind, vals, ph % _mo.MOTION_PERIOD

    def _instances(self, mo, ci, pic_aspect, tv, zc, zf, bright, fs):
        """Composite the instances of the clip picture in C<ci> back to front ("over", premultiplied) into the
        other clip buffer, in ONE instanced draw; returns that buffer's index. The draw's transform (scale, rotate,
        x, y) and a dive's zoom move the whole group; instances outside the frame are culled here."""
        tg = fs["tg"]
        w, h = tg.size
        a = w / float(h)
        insts = _mo.instances(mo[0], mo[1], mo[2], a, pic_aspect)
        if len(insts) > self._max_motion_instances:
            insts = insts[-self._max_motion_instances:]
        sc, turn = tv["scale"], tv["rotate"] * 2.0 * math.pi
        cs, sn = math.cos(turn), math.sin(turn)
        tx, ty = tv["x"] * a, tv["y"]
        zx, zy = zc[0] * a, zc[1]
        diag = math.hypot(pic_aspect, 1.0)
        A, B = self._minst_a, self._minst_b
        n = 0
        for x, y, hq, rot, al, br in insts:
            if not al > 1.0 / 1024.0:
                continue
            x, y, hq = x * sc, y * sc, hq * sc
            x, y = cs * x - sn * y + tx, sn * x + cs * y + ty
            x, y, hq = zx + (x - zx) * zf, zy + (y - zy) * zf, hq * zf
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(hq)) or hq <= 0.0:
                continue
            r = hq * diag
            if abs(x) - r >= a or abs(y) - r >= 1.0:              # wholly outside the frame
                continue
            A[n] = (min(max(x, -MOTION_MAX), MOTION_MAX), min(max(y, -MOTION_MAX), MOTION_MAX),
                    min(hq, MOTION_MAX), rot + turn)
            B[n] = (min(max(al, 0.0), 1.0), br * bright, 0.0, 0.0)
            n += 1
        src, dst = tg.tex["C%d" % ci], tg.fbo["C%d" % (1 - ci)]
        dst.clear(0.0, 0.0, 0.0, 0.0)
        self._fs["instances"] += n
        if n:
            ctx, p = self.ctx, self._mprog
            if self.filter_minified:
                src.build_mipmaps(0, MOTION_MIPS)
                src.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            p["inst_a"].write(A.tobytes())
            p["inst_b"].write(B.tobytes())
            p["aspect"].value = a
            p["pic_aspect"].value = pic_aspect
            hs = (a, a / pic_aspect) if pic_aspect >= a else (pic_aspect, 1.0)    # the contain fit of DRAW
            p["pic_half"].value = (0.5 * hs[0] / a, 0.5 * hs[1])
            p["px"].value = 2.0 / h                    # one pixel in q units: a one-pixel antialiased rim
            dst.use()
            src.use(0)
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
            try:
                self._mvao.render(moderngl.TRIANGLES, vertices=6, instances=n)
            finally:
                ctx.disable(moderngl.BLEND)
                ctx.blend_func = moderngl.DEFAULT_BLENDING
                src.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self._fs["passes"] += 1
        return 1 - ci

    # ------------------------------------------------------------------ effects
    def _chain(self, effects, pair, i, key, fs, src=None):
        """Run an effect chain ping-ponging between pair+'0' and pair+'1'. Returns the index holding the result.
        src: a texture the FIRST pass reads instead of pair+i (its output lands in pair+(1-i)). Sets _chain_ran."""
        self._chain_ran = 0
        if effects is None:
            return i
        if not isinstance(effects, list):
            self._skip("effects_not_list")
            return i
        for n, e in enumerate(effects):
            if n >= self._max_effects:
                self._skip("lean_effect_cap" if self._max_effects < MAX_EFFECTS else "too_many_effects")
                break
            if isinstance(e, dict) and e.get("enabled", True) is False:
                if e.get("type") in HIST_EFFECTS and (key + (n,)) in self._state:
                    self._state[key + (n,)]["stale"] = True       # bypassed: its history stops following the picture
                continue
            try:
                if self._effect(e, pair, i, key + (n,), fs, src if not self._chain_ran else None):
                    i = 1 - i
                    self._chain_ran += 1
            except _Skip as s:
                self._skip(s.reason)
            except Exception as ex:
                self._skip("effect_error")
                self._last_error = "".join(traceback.format_exception_only(type(ex), ex)).strip()
        return i

    def _effect(self, e, pair, i, key, fs, src=None):
        if not isinstance(e, dict):
            raise _Skip("effect_not_dict")
        typ = e.get("type")
        if not isinstance(typ, str) or typ not in _fx.EFFECTS:
            raise _Skip("unknown_effect")
        isf = _fx.is_isf(typ)
        if typ in self._blocked_effects or (isf and getattr(self._lean_profile, "active", False)):
            self._notes["lean_effect_blocked"] += 1
            return False
        vals = self._values(_fx.EFFECTS[typ]["params"], e.get("values"))
        if typ == "fly_torus" and not self._relief_skins_enabled:
            vals["relief"] = 0.0
        sel = self._selection(e.get("selection"))
        tg = fs["tg"]
        prog = "fx_" + typ
        src_tex = src if src is not None else tg.tex["%s%d" % (pair, i)]
        dst = tg.fbo["%s%d" % (pair, 1 - i)]
        if isf:
            return self._isf_effect(typ, vals, sel, src_tex, dst, key, fs)
        aux = held = None
        st = None
        # state that moves with time whether or not the pass runs this frame
        if typ == "strobe":
            vals["on"] = self._strobe(self._st(key, fs["name"]), vals, fs)
        elif typ in ("fly_tunnel", "fly_into"):
            st = self._st(key, fs["name"])
            if self._once(st, fs):                    # fly_tunnel: two tiles (the period of mirrored tiling)
                st["phase"] = (st["phase"] + vals["travel"] * fs["dbeat"]) % (2.0 if typ == "fly_tunnel" else 1.0)
            self._set(prog, "phase", st["phase"])
        elif typ == "fly_torus":
            st = self._st(key, fs["name"])
            ring, tube = _torus_tiles(vals)
            if self._once(st, fs):                    # travel is tiles a beat along the ring, drift turns a beat
                st["phase"] = (st["phase"] + vals["travel"] * fs["dbeat"] / ring) % 1.0
                st["vphase"] = (st.get("vphase", 0.0) + vals["drift"] * fs["dbeat"]) % 1.0
            for k, v in (("phase", st["phase"]), ("vphase", st.get("vphase", 0.0)), ("ring_tiles", ring),
                         ("tube_tiles", tube)):
                self._set(prog, k, v)
        elif typ == "fly_plane":
            st = self._st(key, fs["name"])
            pos = st.setdefault("pos", [0.0, 0.0])
            if self._once(st, fs):                    # travel along the current heading, each axis wrapped
                a, d = vals["heading"] * 2.0 * math.pi, vals["travel"] * fs["dbeat"]
                pos[0] = (pos[0] - math.sin(a) * d) % 2.0        # two tiles: the period of mirrored tiling
                pos[1] = (pos[1] + math.cos(a) * d) % 2.0
            self._set(prog, "pos", (pos[0], pos[1]))
        elif typ == "displace":
            st = self._st(key, fs["name"])
            if self._once(st, fs):
                st["phase"] = (st["phase"] + vals["speed"] * fs["dbeat"]) % 64.0
            self._set(prog, "phase", st["phase"])
        elif typ == "trails":
            k = min(max(fs["dt"] * TRAILS_REF_FPS, 0.0), 6.0)     # the same look per second at any frame rate
            vals["amount"] = vals["amount"] ** k if vals["amount"] > 0.0 else 0.0
            vals["zoom"] = 2.0 * ((1.0 + 0.5 * vals["zoom"]) ** k - 1.0)
            vals["rotate"] *= k
            vals["hue_drift"] *= k
        elif typ == "infinite_zoom":                   # per frame at 60 fps, like trails
            k = min(max(fs["dt"] * TRAILS_REF_FPS, 0.0), 6.0)
            vals["amount"] = vals["amount"] ** k if vals["amount"] > 0.0 else 0.0
            vals["zoom"] = (1.0 + vals["zoom"]) ** k - 1.0
            vals["rotate"] *= k
        # an effect that would return its input costs nothing (decided from the values, on the CPU): mix 0 for every
        # effect, its own neutral values for some
        if vals.get("mix", 1.0) <= 0.0 or (typ in NEUTRAL and NEUTRAL[typ](vals)) or self._selects_nothing(sel):
            if typ in HIST_EFFECTS:
                self._st(key, fs["name"])["stale"] = True             # the history stops following the picture
            self._notes["effect_noop"] += 1
            return False
        if typ in FLOW_EFFECTS:
            fst = self._st(key + ("flow", self._launch), fs["name"])
            got = self._flow.bend(fst, typ, vals, src_tex, (tg.fbo["X0"], tg.tex["X0"]), tg.size, fs["dt"], self._clock[fs["name"]],
                                  advance=self._once(fst, fs))
            if got is None:                                   # everything at rest, or no room for one more
                self._notes["effect_noop"] += 1
                return False
            aux, held = got[0], fst["flow"]
            for k, v in got[1].items():
                self._set(prog, k, v)
            self._set(prog, "hold", self._flow.hold(held, vals, fs["dt"]))
        if typ == "glow":
            # a pyramid: each level is the previous one at half size, blurred with taps one texel apart (no gaps)
            # the bright pyramid (each level the power mean of the one above, so thin lines keep their peak), then
            # each level blurred with taps one texel apart (no gaps)
            g, gd = "glow_blur", "glow_down"
            self._set(gd, "u_threshold", vals["threshold"])
            self._set_selection(gd, sel)                               # the selection limits what EMITS light
            self._set(g, "bright_pass", 0.0)
            prev = src_tex
            for k, size in enumerate(tg.glow):
                self._set(gd, "bright_pass", 1.0 if k == 0 else 0.0)
                self._pass(gd, tg.fbo["G%dc" % k], ((0, prev),), size)
                prev = tg.tex["G%dc" % k]
                self._set(g, "dir", (1.0, 0.0))
                self._pass(g, tg.fbo["G%da" % k], ((0, prev),), size)
                self._set(g, "dir", (0.0, 1.0))
                self._pass(g, tg.fbo["G%db" % k], ((0, tg.tex["G%da" % k]),), size)
            centre = vals["radius"] * (GLOW_LEVELS - 1)
            gw = [math.exp(-((k - centre) ** 2) / 0.7) for k in range(GLOW_LEVELS)]
            self._set(prog, "gw", tuple(x / sum(gw) for x in gw))
            aux = [tg.tex["G%db" % k] for k in range(GLOW_LEVELS)]
        elif typ == "blur":
            aux = self._blur_prepass(vals, src_tex, tg, prog)
        elif typ in HIST_EFFECTS:
            st = self._st(key, fs["name"])
            hist = st.get("hist")
            if hist is not None and hist["size"] != tg.size:
                self._hist_free.append(hist)
                hist = st["hist"] = None
            if hist is None:
                hist = self._acquire_hist(tg.size)
                if hist is None:
                    self._notes["trails_pool_full"] += 1
                    return False
                hist["fbo"].clear(0.0, 0.0, 0.0, 0.0)
                st["hist"] = hist
            elif st.pop("stale", False):
                hist["fbo"].clear(0.0, 0.0, 0.0, 0.0)  # back from amount 0: start clean, never from an old frame
            st.pop("stale", None)
            aux = hist["tex"]
        for k, v in vals.items():
            self._set(prog, "u_" + k, v)
        self._set(prog, "beat", fs["beat"])
        self._set_selection(prog, sel)
        if aux is None:
            texs = ((0, src_tex),)
        elif isinstance(aux, list):
            texs = ((0, src_tex),) + tuple((1 + k, t) for k, t in enumerate(aux))
        else:
            texs = ((0, src_tex), (1, aux))
        if held is not None and held.last is not None:
            texs += ((3, held.last.tex["last"]),)
        mip = self.filter_minified and typ in MINIFYING and MINIFYING[typ](vals)
        if mip:                                       # mipmaps (and anisotropy) for a minified, warped lookup
            src_tex.build_mipmaps(0, FLIGHT_MIPS)
            src_tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            if self._aniso_ok:
                try:
                    src_tex.anisotropy = 8.0
                except Exception:
                    self._aniso_ok = False
        try:
            self._pass(prog, dst, texs, tg.size)
        finally:
            if mip:
                src_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
                if self._aniso_ok:
                    try:
                        src_tex.anisotropy = 1.0
                    except Exception:
                        self._aniso_ok = False
        if held is not None:
            self._flow.keep(held, tg.tex["%s%d" % (pair, 1 - i)], tg.size, self._working_dtype)
        if typ in HIST_EFFECTS:
            self.ctx.copy_framebuffer(st["hist"]["fbo"], dst)
        return True

    def _isf_effect(self, typ, vals, sel, src_tex, dst, key, fs):
        """An ISF filter in place of a built-in effect: the same wet / dry and selection. A shader that is still being
        checked, or was left out (stats()["isf"]["issues"]), lets the picture through unchanged."""
        if vals["mix"] <= 0.0 or self._selects_nothing(sel):
            self._notes["effect_noop"] += 1
            return False
        if self.isf.program(typ) is None:
            self._notes["isf_not_ready"] += 1
            return False
        tg = fs["tg"]
        self._pass("isf_in", tg.fbo["X0"], ((0, src_tex),), tg.size)
        tex = self.isf.run(typ, self._st(key, fs["name"]), vals, tg.size, fs["dt"], self._frame_no[fs["name"]],
                           source=tg.tex["X0"], bands=fs["audio"])
        if tex is None:
            return False
        self._set("isf_mix", "u_mix", vals["mix"])
        self._set_selection("isf_mix", sel)
        self._pass("isf_mix", dst, ((0, src_tex), (1, tex)), tg.size)
        return True

    def _blur_prepass(self, vals, src_tex, tg, prog):
        """The first half of the separable gaussian (see shaders "blur"). Returns the texture the effect pass reads.
        Small radii: horizontal at full size into X0; the effect pass does the vertical half. Large radii: both halves
        at the smallest pyramid level where sigma is at most BLUR_LEVEL_MAX texels (1/2, 1/4, 1/8 size); the effect
        pass scales the result back up."""
        w, h = tg.size
        sigma = vals["radius"] * BLUR_SIGMA * h
        b = "blur_1d"
        if sigma <= BLUR_FULL_MAX:
            taps = int(min(math.ceil(3.0 * sigma), 64))
            self._set(b, "dir", (1.0 / w, 0.0))
            self._set(b, "sigma", sigma)
            self._set(b, "ntaps", taps)
            self._pass(b, tg.fbo["X0"], ((0, src_tex),), tg.size)
            self._set(prog, "blur_v", 1.0)
            self._set(prog, "vdir", (0.0, 1.0 / h))
            self._set(prog, "vsigma", sigma)
            self._set(prog, "vtaps", taps)
            return tg.tex["X0"]
        k = 1
        while k < GLOW_LEVELS - 1 and sigma / (1 << k) > BLUR_LEVEL_MAX:
            k += 1
        size = tg.glow[k - 1]
        # halve the picture step by step down to that level first (one bilinear tap per texel is the 2 x 2 average):
        # straight from full size, the gaussian's taps would land on some source rows only, and a thin line would
        # double or vanish as it moved by a pixel
        self._set(b, "ntaps", 0)
        prev = src_tex
        for j in range(k):
            self._pass(b, tg.fbo["G%db" % j], ((0, prev),), tg.glow[j])
            prev = tg.tex["G%db" % j]
        sl = sigma * size[1] / float(h)                 # sigma in texels of that level
        taps = int(min(math.ceil(3.0 * sl), 64))
        self._set(b, "sigma", sl)
        self._set(b, "ntaps", taps)
        self._set(b, "dir", (1.0 / size[0], 0.0))
        self._pass(b, tg.fbo["G%da" % (k - 1)], ((0, prev),), size)
        self._set(b, "dir", (0.0, 1.0 / size[1]))
        self._pass(b, tg.fbo["G%db" % (k - 1)], ((0, tg.tex["G%da" % (k - 1)]),), size)
        self._set(prog, "blur_v", 0.0)
        return tg.tex["G%db" % (k - 1)]

    @staticmethod
    def _selects_nothing(sel):
        """True when a selection's mask is 0 everywhere, whatever the picture (decided from its numbers)."""
        kind, p = sel[0], sel[1]
        if kind == 1:                                 # luma: (lo, hi, soft, invert); both edges shut the band
            s = max(p[2], 1.0e-5)
            nothing = p[0] > 0.0 and p[1] < 1.0 and p[0] - 0.5 * s >= p[1] + 0.5 * s
            inv = p[3]
        elif kind == 3:                               # radial: (x, y, radius, width, soft, invert)
            nothing, inv = p[2] <= 0.0 or p[3] <= 0.0, p[5]
        elif kind == 4:                               # band: (position, width, angle, soft, invert)
            nothing, inv = p[1] <= 0.0, p[4]
        else:
            return False
        return nothing and inv <= 0.5

    def _once(self, st, fs):
        """True the first time an effect instance is visited in a frame: its state advances at most once a frame
        even when the same clip is drawn twice (a clip re-launched over itself in a transition)."""
        f = self._frame_no[fs["name"]]
        if st.get("frame") == f:
            return False
        st["frame"] = f
        return True

    def _strobe(self, st, vals, fs):
        """1.0 (picture on) or 0.0 (darkened). Never more than STROBE_MAX_HZ flashes a second from strobes: the
        period is held at the limit for the current tempo, an instance advances once a frame, and one gate per
        pass (shared by EVERY strobe) refuses a new flash within STROBE_MIN_GAP_S of the last one, so staggered
        strobes on several layers cannot add up. The output flash limiter is the real protection; this keeps
        the strobe itself honest."""
        if not self._once(st, fs):
            return 1.0 if st.get("on", True) else 0.0
        bps = (fs["bpm"] or STROBE_DEFAULT_BPM) / 60.0
        rate = vals["rate_beats"]
        rate_eff = max(rate, bps / STROBE_MAX_HZ)
        if rate_eff == rate and fs["has_beat"]:
            st["phase"] = (fs["beat"] / rate) % 1.0             # locked to the beat
        else:
            step = fs["dbeat"] if fs["has_beat"] else fs["dt"] * bps
            st["phase"] = (st["phase"] + max(step, 0.0) / rate_eff) % 1.0
        now = self._clock[fs["name"]]
        want = st["phase"] < vals["duty"]
        on = st.get("on", True)
        if want and not on:
            if now - self._strobe_rise.get(fs["name"], -1e9) >= STROBE_MIN_GAP_S:
                on = True
                self._strobe_rise[fs["name"]] = now
        elif not want:
            on = False
        st["on"] = on
        return 1.0 if on else 0.0
