"""The mapped output stage: what goes to the output window when projection mapping is on.

    mo = MappingOutput(ctx, store, program_size=(1280, 720))
    mode = mo.render(comp, plan, target, fw, fh, dt)       # "direct" | "mapped" | "fallback" | "skip"

DIRECT (no surfaces and no edge blend on the window's output): the compositor draws the plan straight into the window
exactly as without mapping (the same calls, so the picture is bit for bit the same; tested), at the window's size.

MAPPED: the compositor draws the plan into the PROGRAM target (an RGBA8 texture at the program size, `--program-size`,
independent of the projector), then the surface pass (stage.mapping.surface_render) draws every surface onto the
window at the window's size, and, when an edge blend is set, a blend pass multiplies the edge bands and lifts the
black level. With blend on and no surfaces, the program picture fills the window as one implicit full-frame surface.

SEVERAL WINDOWS (two or three projectors, stage.extra_outputs): `MappingOutput.extra_outputs` lists the outputs other
windows show. The program is then rendered ONCE into the program target every frame, the limiter gets one weights row
per output, a GPU fence is dropped (`take_fence`), and each other window's `OutputView` (made with `for_window` on its
own context, over the same program texture) waits on it and draws its own output.

Calibration aids come last, over everything, in the window only: the test grid, the black-level bars and the white
edge-finding frame (one blended full-window pass), then the surface outlines and numbers. They are never in the program
target, so the preview monitor and the recorder (which take the compositor's final pass) never see them.

Where the flash limiter sits, and why mapping cannot bring flashing back
--------------------------------------------------------------------------
The limiter stays where it was: inside the compositor's final pass, on the PROGRAM picture, before mapping. It sees
the full picture (also the parts no surface shows), and holding the program holds every surface at once.

1. Detection. The limiter's area rule (25 % of the picture) is judged on the program; mapping can magnify a small part
   of it (a surface whose source is a small rectangle can fill the wall). So the mapped path gives the limiter WEIGHTS
   (stage.mapping.coverage: the share of the projector each limiter cell covers, overlaps adding up) and the limiter
   engages when either the plain share of flashing cells OR the weighted share reaches the threshold. Mapping can
   therefore only make it engage sooner, never later; with no mapping the weights are None and nothing changes.
2. Holding. Once engaged, the limiter's guarantee is per PIXEL of the program (flashlimit: the held luminance is a
   slew-limited envelope plus bounded detail). Every mapped pixel is a fixed weighted average of program pixels
   (bilinear sampling, feather, opacity and premultiplied "over" all have non-negative weights that sum to at most 1)
   times a fixed gain of at most 1 (brightness is capped at 1.0, the blend factor is at most 1), plus a constant
   (the black-level lift, applied in LINEAR light as y' = l + (1 - l) y, so it is itself a gain under 1 plus a
   constant; done in encoded values it stretched dark steps by up to 1.9 times, review round 3, B2). The weights do not change from frame to frame unless the operator edits the mapping. A fixed
   average of signals that each change slowly and boundedly changes no faster and by no more, and a gain of at most 1
   only shrinks changes, so a held program stays held on the wall.
3. What mapping draws by itself is steady: solid colours, the edge glow (fixed colour, no picture or sound in it; its
   comets pass any point about every 4.5 s), the outlines (no marching), and the aids, whose levels fade and can turn
   round only after resting at 0 or 1 (stage.mapping.outputs.AidFader: at most about one flash a second however fast
   they are switched).

What is NOT covered: the operator's own edits (dragging a corner, undo / redo, adding the first surface) change the
picture at the speed of the hands. A person hammering undo / redo between two very different layouts faster than
three times a second could make a flash the limiter never sees.
"""
import math
import time

import moderngl
import numpy as np

from ..safety import DARK
from . import coverage as _cov
from . import nearfield as _near
from .. import walltrans as _wt
from . import outputs as _out
from . import room as _room
from . import room_layers as _layers
from . import surfaces as S
from . import warp as _warp
from .surface_render import SurfaceRenderer
from .wallscreen import WallPainter

FULL_VS = """
#version 330
void main(){
  vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""

# Edge blend (and the plain stretch used by the fallback): the picture times the blend factor of each edge band, then
# the black-level lift outside the bands. Widths are window pixels; edges: left, right, top, bottom (top = high gl y).
BLEND_FS = """
#version 330
uniform sampler2D src;
uniform vec2 fb;
uniform vec4 bw;            // band width per edge, px (0 = no band)
uniform vec4 bg;            // gamma per edge
uniform vec4 bl;            // black-level lift per edge
out vec4 f;
float curve(float x){ x = clamp(x, 0.0, 1.0); return x < 0.5 ? 0.5 * (2.0 * x) * (2.0 * x) : 1.0 - 0.5 * (2.0 - 2.0 * x) * (2.0 - 2.0 * x); }
float fac(float d, float w, float g){ return w <= 0.0 ? 1.0 : pow(max(curve(d / w), 0.0), 1.0 / g); }
float inband(float d, float w){ return (w > 0.0 && d < w) ? 1.0 : 0.0; }
vec3 lin(vec3 c){ return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), c)); }
vec3 enc(vec3 c){ return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c)); }
void main(){
  vec2 p = gl_FragCoord.xy;
  vec3 c = texture(src, p / fb).rgb;
  vec4 d = vec4(p.x, fb.x - p.x, fb.y - p.y, p.y);
  float k = fac(d.x, bw.x, bg.x) * fac(d.y, bw.y, bg.y) * fac(d.z, bw.z, bg.z) * fac(d.w, bw.w, bg.w);
  // the lift only where no band is (inside ANY band the overlap supplies the doubled black itself)
  float band = max(max(inband(d.x, bw.x), inband(d.y, bw.y)), max(inband(d.z, bw.z), inband(d.w, bw.w)));
  float L = band > 0.0 ? 0.0 : max(max(bl.x, bl.y), max(bl.z, bl.w));
  c *= k;                                      // a gain of at most 1: it only shrinks luminance steps
  if (L > 0.0) {
    // in LINEAR light: y' = y + Ll (1 - y) shrinks every step by (1 - Ll); black lands where it always did (L encoded)
    float Ll = lin(vec3(L)).x;
    vec3 y = lin(clamp(c, 0.0, 1.0));
    c = enc(y + Ll * (1.0 - y));
  }
  f = vec4(c, 1.0);
}
"""

# Whole-window calibration aids, premultiplied, blended over the picture: black-level bars, the white frame, the grid,
# and the crosshairs of an object calibration (stage.mapping.objects): the show dimmed to 15 % so the real object is
# seen by the room's light, a thin cross with an open middle and a ring on the selected point, a numbered dot on each
# other point, a hollow dot where the current fit puts each landmark not used yet. Nothing of it is brighter than
# CROSS_PEAK (190 / 255, the root program's limit for patterns held on a wall). Its lines are one window pixel wide
# and soft-edged, so a nudge of a tenth of a pixel shows.
LINE_MAX = 104                                  # lines it draws (stage.mapping.objects: LINES_MAX and MAX_EDGES)
CROSS_MAX = 32                                  # points, and ghosts, the aid draws
CROSS_PEAK = 190.0 / 255.0
CROSS_DIM = 0.85
AIDS_FS = """
#version 330
uniform vec2 fb;
uniform float gridA, blackA, whiteA;
uniform float crossA;
uniform int cross_n, cross_sel, ghost_n;
uniform vec2 cross_pts[CROSS_MAX];            // window pixels, y up
uniform vec2 ghost_pts[CROSS_MAX];
uniform int line_n, line_own;                 // lines to draw: the first line_own are the model's, the others were laid by hand
uniform vec4 line_pts[LINE_MAX];
out vec4 f;
const int DIGITS[10] = int[10](DIGIT_BITS);   // 3 x 5 cells a digit, by rows from the top
void over(inout vec3 C, inout float A, vec3 c, float a){ C = c * a + C * (1.0 - a); A = a + A * (1.0 - a); }
float digit(vec2 q, int d){                   // q: pixels from the digit's bottom left; a cell is 2 px
  ivec2 c = ivec2(floor(q / 2.0));
  if (q.x < 0.0 || q.y < 0.0 || c.x > 2 || c.y > 4) return 0.0;
  return float((DIGITS[d] >> (14 - ((4 - c.y) * 3 + c.x))) & 1);
}
float arm(float across, float along){         // a line one pixel wide from 6 to 40 px out, soft at its sides and ends
  return clamp(1.0 - across, 0.0, 1.0) * clamp(along - 5.5, 0.0, 1.0) * clamp(40.5 - along, 0.0, 1.0);
}
void main(){
  vec2 p = gl_FragCoord.xy;
  vec3 C = vec3(0.0); float A = 0.0;
  if (blackA > 0.0) {                       // 16 bars: top half 0..15 / 255 (near black), bottom half 0..255 in 16 steps
    float k = floor(clamp(p.x / fb.x, 0.0, 0.99999) * 16.0);
    float v = p.y >= fb.y * 0.5 ? k / 255.0 : k * 17.0 / 255.0;
    over(C, A, vec3(v), blackA);
  }
  if (whiteA > 0.0) over(C, A, vec3(1.0), whiteA);
  if (gridA > 0.0) {
    vec2 c = fb * 0.5;
    float cell = max(8.0, floor(fb.y / 10.0 + 0.5));
    vec2 q = abs(p - c);
    vec2 dl = abs(mod(q + 0.5 * cell, cell) - 0.5 * cell);       // distance to the nearest grid line
    float g = (min(dl.x, dl.y) < 0.75) ? 1.0 : 0.0;
    float ring = abs(length(p - c) - 0.45 * fb.y) < 1.0 ? 1.0 : 0.0;
    float cross_ = (q.x < 1.5 || q.y < 1.5) ? 1.0 : 0.0;
    float border = min(min(p.x, fb.x - p.x), min(p.y, fb.y - p.y)) < 2.5 ? 1.0 : 0.0;
    vec3 col = vec3(0.55);
    float a = g * 0.85;
    if (ring > 0.0) { col = vec3(0.10, 0.85, 1.0); a = 1.0; }
    if (cross_ > 0.0) { col = vec3(1.0); a = 1.0; }
    if (border > 0.0) { col = vec3(1.0, 0.80, 0.10); a = 1.0; }
    over(C, A, col, a * gridA);
  }
  if (crossA > 0.0) {
    over(C, A, vec3(0.0), CROSS_DIM * crossA);
    for (int i = 0; i < line_n; i++) {          // one pixel wide and soft, so a tenth of a pixel shows
      vec2 a = line_pts[i].xy, e = line_pts[i].zw - a;
      float t = clamp(dot(p - a, e) / max(dot(e, e), 1e-6), 0.0, 1.0);
      float m = clamp(1.25 - distance(p, a + t * e), 0.0, 1.0);
      over(C, A, (i < line_own ? vec3(0.45, 0.80, 1.0) : vec3(0.35, 1.0, 0.6)) * CROSS_PEAK, m * crossA);
    }
    for (int i = 0; i < ghost_n; i++) {
      float d = length(p - ghost_pts[i]);
      over(C, A, vec3(0.45, 0.80, 1.0) * CROSS_PEAK, clamp(1.5 - abs(d - 5.0), 0.0, 1.0) * crossA);
    }
    for (int i = 0; i < cross_n; i++) {
      vec2 q = p - cross_pts[i];
      if (i == cross_sel) {
        vec2 a = abs(q);
        float m = max(max(arm(a.x, a.y), arm(a.y, a.x)), clamp(1.0 - abs(length(q) - 14.0), 0.0, 1.0));
        over(C, A, vec3(CROSS_PEAK), m * crossA);
      } else {
        float m = clamp(3.5 - length(q), 0.0, 1.0);
        int n = i + 1;
        vec2 t = q - vec2(6.0, 8.0);
        if (n >= 10) { m = max(m, digit(t, n / 10)); t.x -= 8.0; }
        m = max(m, digit(t, n - (n / 10) * 10));
        over(C, A, vec3(1.0, 0.80, 0.25) * CROSS_PEAK, m * crossA);
      }
    }
  }
  f = vec4(C, A);                            // over() keeps C premultiplied already
}
""".replace("CROSS_MAX", str(CROSS_MAX)).replace("LINE_MAX", str(LINE_MAX)).replace("CROSS_PEAK", repr(round(CROSS_PEAK, 6))).replace(
    "CROSS_DIM", repr(CROSS_DIM)).replace("DIGIT_BITS", "31599, 11415, 29671, 29647, 23497, 31183, 31215, 29257, 31727, 31695")


def blend_uniforms(o, fw, fh):
    """(widths, gammas, lifts) as 4-tuples (left, right, top, bottom) in window pixels for output o."""
    sx, sy = fw / float(o.size[0]), fh / float(o.size[1])
    b = o.blend
    w = (b["left"]["width"] * sx, b["right"]["width"] * sx, b["top"]["width"] * sy, b["bottom"]["width"] * sy)
    g = tuple(b[e]["gamma"] for e in S.EDGES)
    lift = tuple(b[e]["lift"] for e in S.EDGES)
    return w, g, lift


def make_fence():
    """A GPU fence after the commands issued so far on the current context, flushed so another context sharing its
    objects can wait for it (glWaitSync: the wait is on the GPU, the CPU never stalls). None when PyOpenGL cannot."""
    try:
        from OpenGL.raw.GL.VERSION.GL_1_0 import glFlush
        from OpenGL.raw.GL.VERSION.GL_3_2 import glFenceSync
        f = glFenceSync(0x9117, 0)                         # GL_SYNC_GPU_COMMANDS_COMPLETE
        glFlush()
        return f
    except Exception:
        return None


def _finish(ctx):
    """No fence could be made: finish the program render on the CPU before another context samples it."""
    try:
        ctx.finish()
    except Exception:
        pass


def wait_fence(f):
    """On the current (other) context: the GPU waits until the fence has passed before running what follows."""
    if f is None:
        return False
    try:
        from OpenGL.raw.GL.VERSION.GL_3_2 import glWaitSync
        glWaitSync(f, 0, 0xFFFFFFFFFFFFFFFF)               # GL_TIMEOUT_IGNORED
        return True
    except Exception:
        return False


def delete_fence(f):
    if f is None:
        return
    try:
        from OpenGL.raw.GL.VERSION.GL_3_2 import glDeleteSync
        glDeleteSync(f)
    except Exception:
        pass


class OutputView:
    """One window's share of the output stage: draws ONE output (its surfaces, edge blend and calibration aids) from a
    program texture into that window's framebuffer. Everything here belongs to one GL context: the surface pass, the
    blend and aids programs and their vertex arrays, the intermediate target of the blend. A second window (a second
    projector) gets its own OutputView on its own context over the SAME program texture (see `for_window`).

        view = OutputView.for_window(ctx2, store, mapping_output, index=1)
        mode = view.draw(ctx2.screen, fw, fh, dt)          # "mapped" | "stretch" | "fallback" | "skip"

    "stretch": the output has no surfaces and no edge blend, so the whole program picture fills the window.
    """

    def __init__(self, ctx, store, program_tex, program_size, index=None, log=print, now=time.monotonic):
        self.ctx, self.store, self.log, self._now = ctx, store, log, now
        self.owner = self                                  # the view whose `master` this one follows: the main window's
        self.master = 1.0                                  # the show's, of the last program picture: a freeze holds it with that picture
        self.index = index                                 # None: the store's active output (the main window)
        self.program_size = (int(program_size[0]), int(program_size[1]))
        self.program_tex = program_tex
        self.surf = SurfaceRenderer(ctx)
        self._over, self._warmed, self._ran = None, False, False       # the wall of a `blocks` transition, which may lie over any look
        self._blocks, self.block_rays = None, 2            # the living wall: made when it is first shown; samples a pixel
        self._ill = None                                   # the illusions on a measured room, made when one is first shown
        self._neon = None                                  # neon contours, made when first shown
        self._figures = None                               # scenes of figures (stage.play.draw), made when first shown
        self._rests, self._block_programs = {}, None        # looks that could not be drawn: when each is tried again; the programs of all block walls
        self._cell_walls, self._lay = {}, None             # block walls of cells in the grid, by clip; what lays looks over the picture (stage.mapping.laying)
        self._fairy, self._fairy_said = None, ""           # (what hides them, their painter), made when the first one is seen
        self._depth, self._depth_said, self._depth_of, self._depth_bad = None, "", None, None      # neon that knows depth: (its lines, who draws them), and what is on the card
        self._forms, self._form_said = None, ""            # the looks on the measured form: made when one is first shown
        self._ways_tex = None                              # ... and of the insides of the things
        self._near = self._near_tex = None                 # the room look's distances: made when it is first switched on
        self.blend_prog = ctx.program(vertex_shader=FULL_VS, fragment_shader=BLEND_FS)
        self.aids_prog = ctx.program(vertex_shader=FULL_VS, fragment_shader=AIDS_FS)
        self.blend_vao = ctx.vertex_array(self.blend_prog, [])
        self.aids_vao = ctx.vertex_array(self.aids_prog, [])
        self.blend_prog["src"].value = 0
        self.mapped = None                                 # (size, texture, framebuffer) for the blend's input
        self.aids = _out.Aids()
        self.gate = S.OutputGate()
        self.t = 0.0
        self._full = None                                  # (size, SurfaceSet): the implicit full-frame surface
        self._wrapped = None                               # an external texture this view made (for_window)
        self._cross = None                                 # the crosshair aid's last points (kept while it fades out)
        self._warp_said = ""
        self.painter = None                                # draws a wall scan's pictures while there are any
        self.last = dict(mode="direct", surfaces=0)

    @classmethod
    def for_window(cls, ctx, store, owner, index, log=print):
        """A view on another window's context over `owner`'s program texture (contexts made with share=)."""
        tex = owner.program_tex
        ext = ctx.external_texture(tex.glo, tex.size, tex.components, 0, "f1")
        ext.filter = (moderngl.LINEAR, moderngl.LINEAR)
        ext.repeat_x = ext.repeat_y = False
        v = cls(ctx, store, ext, owner.program_size, index=index, log=log)
        v._wrapped = ext
        v.owner = owner
        return v

    def output(self):
        return self.store.output(self.index)

    def draw(self, target, fw, fh, dt):
        """This view's output from the program texture into `target` (fw x fh). The aids and outlines last."""
        dt = float(dt) if dt is not None else 1.0 / 60.0
        self.t += dt
        o = self.output()
        levels = self.aids.step(dt, self._switches())
        if fw <= 0 or fh <= 0:
            return "skip"
        sset = o.set
        blend_on = _out.blend_active(o.blend)
        if sset.surfaces or blend_on or self._room_on() or self._fairies_on() or self._looks_on():
            mode = self._draw_mapped(o, target, fw, fh, blend_on, self._now())
        else:
            self._blend(self.program_tex, target, fw, fh, ((0.0,) * 4, (1.0,) * 4, (0.0,) * 4))
            mode = "stretch"
        if self.owner is self and self.store.seen.want:
            self._keep(target, fw, fh, o)
        self._safe_aids(target, fw, fh, levels, sset)
        self._wall(target, fw, fh)
        self.last = dict(mode=mode, surfaces=len(sset.surfaces))
        return mode

    def release(self):
        for obj in (self.surf, self.painter):
            if obj is not None:
                obj.release()
        if self._near_tex is not None:
            self._near_tex[0].release()
            self._near_tex = None
        self._load_ways(None)
        if self._blocks is not None:
            self._blocks.release()
            self._blocks = None
        if self._ill is not None:
            self._ill.release()
            self._ill = None
        if self._neon is not None:
            self._neon.release()
            self._neon = None
        for w in self._cell_walls.values():
            w.release()
        self._cell_walls = {}
        if self._over is not None:
            self._over.release()
            self._over = None
        for p in self._block_programs or ():
            p.release()
        self._block_programs = None
        if self._lay is not None:
            self._lay.release()
            self._lay = None
        if self._forms is not None:
            self._forms.release()
            self._forms = None
        if self._depth is not None:
            self._depth[0].close()
            if self._depth[1] is not None:
                self._depth[1].release()
            self._depth, self._depth_of, self._depth_bad = None, None, None
        if self._figures is not None:
            self._figures.release()
            self._figures = None
        for part in self._fairy or ():
            part.release()
        self._fairy = None
        if self._over is not None:
            self._over.release()
            self._over = None
        if self.mapped is not None:
            self.mapped[2].release()
            self.mapped[1].release()
            self.mapped = None
        for obj in (self.blend_vao, self.aids_vao, self.blend_prog, self.aids_prog):
            obj.release()
        self._wrapped = None                               # never released here: the GL texture is the owner's

    # ------------------------------------------------------------------ parts
    def _switches(self):
        """The store's aid switches, and `cross`: an object calibration is running on the output this view shows (and
        the show is not blacked out: dark means dark). Its points are kept for the fade out."""
        store = self.store
        cal = getattr(store, "objcal", None)
        aid = cal.aid() if cal is not None else None
        mine = aid is not None and aid["output"] == (store.active if self.index is None else self.index)
        if mine:
            self._cross = aid
        return dict(store.aids, cross=mine and not getattr(store, "dark", False))

    def _room_on(self):
        r = getattr(self.store, "room", None)
        return r is not None and (r.on or (r.soon == "room" and not r.lean))

    def _looks_on(self):
        """Room looks in the grid: they need the mapped picture to lie on, also where nothing was drawn."""
        return self.owner is self and any(x.kind != "figures" for x in self.store.room.over)

    def _fairies_on(self):
        s = getattr(self.store, "fairies", None)
        return s is not None and s.showing and self.owner is self

    def _room(self, sset, size=None):
        """This frame's room look for the surface pass, or None. The distances are worked out beside the show; until the first ones are
        ready the surfaces show the picture as they would without it."""
        if not self._room_on():
            return None
        if self._near is None:
            self._near = _near.NearField()
        v = self.store.room.values
        eyes = int(v["room_kind"] + 0.5) == 1 or any(s.get("look") == "eyes" for s in sset.surfaces)
        inside = v["room_things"] > 0.5 or any(s.get("look") in _room.INSIDE for s in sset.surfaces)
        if self.owner is self:
            self.store.room.depth_says = ""
        if size is not None and (int(v["room_kind"] + 0.5) == _room.DEPTH_KIND or any(s.get("look") == "depth" for s in sset.surfaces)):
            self._depth_lines(sset)                                 # both are worked out side by side, not one after the other
        self._near.want(sset, v["room_size"] * _room.EYE_WIDE if eyes else 0.0, _room.MOST_EYES, inside)
        f = self._near.ready()
        if f is None and self._near_tex is None and self.store.room.in_room:           # a transition does not wait: until they are ready there is no margin
            f = _near.nowhere(sset)
        if f is not None:
            h, w = f.near.shape[:2]
            if self._near_tex is not None and self._near_tex[0].size != (w, h):
                self._near_tex[0].release()
                self._near_tex = None
            data = f.near.astype("f2").tobytes()
            if self._near_tex is None:
                tex = self.ctx.texture((w, h), 2, data, dtype="f2")
                tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
                tex.repeat_x = tex.repeat_y = False
            else:
                tex = self._near_tex[0]
                tex.write(data)
            self._near_tex = (tex, f)
            self._load_ways(f.ways)
        if self._near_tex is None:
            return None
        tex, f = self._near_tex
        kinds = dict(f.kinds)
        if self.store.room.play.on and self.owner is self:                 # one Finder for the main projector: what is touched is given in its pixels
            self.store.room.things.want(sset)
        looks = {s["id"]: _room.shown(s, kinds.get(s["id"], "wall"), v["room_kind"], v["room_things"]) for s in sset.enabled()}
        if self._ways_tex is None:                         # not ready, no things, or no OpenCV: they keep the film
            looks = {k: 0 if 3 < x < _room.BLOCKS else x for k, x in looks.items()}
        r, over = self.store.room, {}
        if not r.values["room_on"] > 0.002:                 # only the transition: every surface goes on showing the film
            looks = dict.fromkeys(looks, 0)
        if r.gone or r.in_room and r.run["phase"] >= _wt.BREAK and not r.wall["looked"]:      # the wall that was there has broken away
            looks = {k: 0 if x == _room.BLOCKS else x for k, x in looks.items()}
        if r.in_room:
            k = _wt._smooth((r.run["phase"] - _wt.SWEEP) / 0.06) if r.run["shows"] else 1.0
            over = {s["id"]: k for s in sset.enabled() if s["content"] == "main" and kinds.get(s["id"], "wall") == "wall"}
        wallover = self._transition_wall(size) if over else self._warm(size)
        if wallover is None:
            over = {}
        elif over and _wt.SWEEP + 0.06 <= r.run["phase"] < _wt.BREAK:                          # behind the whole wall nobody sees them
            looks = {k: 0 if k in over else x for k, x in looks.items()}
        if _room.BLOCKS not in looks.values():
            wall = None
        elif over and r.run["shows"] and not r.wall["looked"]:
            wall = wallover                                 # the wall that was there is the transition's own
        else:
            wall = self._living_wall(size)
        if wall is None:                                   # not on this output: the film
            looks = {k: 0 if x == _room.BLOCKS else x for k, x in looks.items()}
        if r.play.much > 0 and wall is not None and not over and self.owner is self:      # the hands that play with the blocks, before the wall and before the things they touch
            hands = self._neon_picture(sset, size, alone=True)
            if hands is not None:
                wallover, over = hands, {s["id"]: 2.0 + r.play.much for s in sset.enabled() if s["content"] == "main"}
        neon = self._neon_picture(sset, size) if _room._neon.LOOK in looks.values() else None
        if neon is None:                                   # Lean Mode: plain lines; else its shapes are not ready yet
            looks = {k: int(bool(self.store.room.lean)) if x == _room._neon.LOOK else x for k, x in looks.items()}
        forms = self._on_the_form(sset, size, {x for x in looks.values() if _room.BLOCKS < x < _room._neon.LOOK})
        forms.update(self._illusions(sset, size, {x for x in looks.values() if x > _room.DEPTH}))
        if _room.DEPTH in looks.values():
            pic = self._depth_picture(sset, size)
            forms = forms if pic is None else {**forms, _room.DEPTH: pic}
        looks = {k: 0 if x > _room.BLOCKS and x != _room._neon.LOOK and x not in forms else x for k, x in looks.items()}
        spots, W, H = dict(f.spots), *f.output
        seen = (self.store.room.watch[0] * W, (1.0 - self.store.room.watch[1]) * H)
        eyed = {s["id"]: _room.eye_uniforms(self.store.room, S.size(s["corners"]), spots.get(s["id"], ()), _on_square(sset, s, seen), grand=s.get("role") == "cloth")
                for s in sset.enabled() if looks.get(s["id"]) == 3}
        return dict(_room.uniforms(self.store.room, f.counts), walls={k for k, x in kinds.items() if x == "wall" and (looks.get(k, 0) <= _room.BLOCKS or looks.get(k) == _room._neon.LOOK)} if v["room_things"] > 0.5 else (), step_back=v["room_walls"],
                    tex=tex, wall=wall, wallover=wallover, over=over, neon=neon, forms=forms, ways=self._ways_tex, output=f.output, looks={k: v for k, v in looks.items() if v or k in over}, eyes=eyed)

    def _film_place(self, sset):
        """For surfaces that show a film made for the viewers' place: which room, and which place."""
        if not any(s["source"]["mode"] == "seen" for s in sset.surfaces):
            sset.film = None
            return
        from . import blocks as B
        r = self.store.room
        g, v = r.geometry(tuple(sset.output)), r.values
        sset.film = (g, tuple(B.viewer(g, 1.0, v["room_vx"], v["room_vy"], v["room_vz"]))) if g.measured else None

    def _keep(self, target, fw, fh, o):
        """This very picture, for a photo of it. Never the reason for a broken frame."""
        try:
            self.store.seen.capture(target, int(fw), int(fh), o.size)
        except Exception as ex:
            self.store.seen.want = False
            self.log(f"[stage] seen from a photo: {type(ex).__name__}: {ex}")

    def _living_wall(self, size):
        """The texture with the blocks for this window, or None: they are drawn for the projector whose room was measured, the main one, and not in Lean Mode."""
        r = self.store.room
        if size is None or self.owner is not self or r.lean:
            return None
        from . import blocks as B
        if self._blocks is None:
            self._blocks = self._new_blocks()
        g = r.geometry(tuple(self.output().size))
        s = B.settings(r.values, g, r.t, r.dt, r.beat, calm=bool(getattr(self.store, "limited", False)), model=r.model, rays=self.block_rays, rise=r.rise)
        arms = r.sweeps.hands.openings if r.play.much > 0 else ()
        if r.touches.count or arms:
            s["touches"] = r.touches.solid(g, arms)
            self._stamp(s["touches"], r.touches, r.space(tuple(self.output().size)))
        tex = self._blocks.draw(g, size, s, self.program_tex)
        return tex

    def _new_blocks(self):
        from . import blocks as B
        if self._block_programs is None:                           # every wall draws with the same ones: a second one costs no compiling in the middle of a show
            self._block_programs = B.programs(self.ctx)
        return B.Blocks(self.ctx, getattr(self.store, "models_dir", None), self._block_programs)

    def _warm(self, size):
        """No transition runs. One may come: everything it needs is made now, or its first frame would stumble."""
        self._ran = False
        r = self.store.room
        if r.soon != "room" or self._warmed or size is None or self.owner is not self or r.lean:
            return None
        self._warmed = True
        self._over = self._over or self._new_blocks()
        self._over.warm(r, r.geometry(tuple(self.output().size)), size)
        return None

    def _transition_wall(self, size):
        """The wall of the running `blocks` transition, made of what the controls said when it began."""
        r = self.store.room
        if size is None or self.owner is not self or r.lean:
            return None
        from . import blocks as B
        if not self._ran:
            self._ran = True
            if r.run["shows"]:                             # the wall that is there goes on as this one
                self._over, self._blocks = self._blocks, self._over
            self._over = self._over or self._new_blocks()
            if not r.run["shows"]:
                self._over.flat()
        g, w = r.geometry(tuple(self.output().size)), r.wall
        s = B.settings(w["values"], g, r.t, r.dt, r.beat, calm=bool(getattr(self.store, "limited", False)), model=w["model"], rays=self.block_rays, run=r.run, rise=w["rise"])
        return self._over.draw(g, size, s, self.program_tex, run=r.run)

    def _stamp(self, uniforms, touches, space):
        """The shape of a hand that pressed into the blocks, for their shader."""
        shape = next((a.touch.shape for a in touches.each.values() if a.code == "print"), None)
        if shape is not None:
            from . import neon as N
            if self._neon is None:
                self._neon = N.Neon(self.ctx, getattr(self.store, "models_dir", None))
            self._neon.stamped(shape, space).use(12)
        uniforms["stamp"] = 12

    def _neon_picture(self, sset, size, alone=False):
        r = self.store.room
        if size is None or r.lean:
            return None
        from . import neon as N
        if self._neon is None:
            self._neon = N.Neon(self.ctx, getattr(self.store, "models_dir", None))
        s = N.settings(r.values, r.sweeps, r.t, r.space(tuple(sset.output)), r.watch, r.model, r.sweeps.hands if self.owner is self else None)
        if self.owner is self and (r.touches.count or r.touches.ball or r.play.much > 0):          # a hand, or something else, is at the real things
            s.update(touches=r.touches.uniforms(tuple(sset.output), s["line"][0]))
            r.play.dress(s)
        if alone:
            s.update(alone=True, model="", holes=())          # there the blocks part round the arms
        return self._neon.draw(sset, size, s, self._neon.measured_form(r.room_file, sset))

    def _depth_lines(self, sset):
        """The lines of neon in depth: asked for, and given when they are there."""
        r = self.store.room
        if self.owner is not self or r.lean or r.form_file is None:
            return None
        from . import depthsource
        if self._depth is None:
            self._depth = [depthsource.Source(), None]
        source = self._depth[0]
        lines = source.get(r.form_file.parent, sset)
        if source.error != self._depth_said:
            self._depth_said = source.error
            if source.error:
                self.log(f"[stage] neon in depth: {source.error}")
        r.depth_says = source.error.partition(": ")[2] or source.error if source.error else "working" if source.busy else ""
        return lines

    def _depth_loaded(self, lines):
        """Who draws neon in depth, with these lines on the card."""
        from . import depthneon as D
        if self._depth[1] is None:
            self._depth[1] = D.DepthNeon(self.ctx)
        if self._depth_of is not lines:
            self._depth[1].use(lines)
            self._depth_of = lines
        return self._depth[1]

    def _depth_ahead(self, o):
        """In a BLACKOUT nothing is drawn, so nothing would be asked for either, and the look would come a second late. So its lines, and the distances to the outlines, are fetched in the dark, and put on
        the card there, where the one long picture this costs is black. Only when it is chosen, or was shown before: nobody pays for a look he does not use."""
        r = getattr(self.store, "room", None)
        if r is None or self.owner is not self or not getattr(self.store, "dark", False) or r.lean or not r.on or r.form_file is None:
            return
        sset = self._draw_set(o)
        wanted = int(r.values["room_kind"] + 0.5) == _room.DEPTH_KIND or any(s.get("look") == "depth" for s in sset.enabled())
        try:
            if not wanted and self._depth is None and not (r.form_file.parent / "depth_lines.npz").exists():
                return
            if wanted:
                self._room(sset)                                           # the distances, without a picture
            lines = self._depth_lines(sset)
            if not wanted:
                r.depth_says = ""
            if lines is not None and self._depth_bad is not lines:
                self._depth_loaded(lines)
        except Exception as ex:                                            # noqa: BLE001  never the reason for a broken frame
            self._say_once(f"neon in depth, ahead: {type(ex).__name__}: {ex}")

    def _depth_picture(self, sset, size):
        """Neon that knows depth; None on other windows, in Lean Mode, and until its lines are worked out."""
        lines = None if size is None else self._depth_lines(sset)
        if lines is None:
            return None
        from . import depthneon as D
        r = self.store.room
        if self._depth_bad is lines:
            r.depth_says = "the graphics card refuses it"
            return None
        try:                                                               # whatever the card says to this: the mapping goes on, with the film where the look would be
            return self._depth_loaded(lines).draw(size, D.settings(r.values, r.t, r.passed, r.loud))
        except Exception as ex:                                            # noqa: BLE001
            self._depth_bad, self._depth_of = lines, None
            r.depth_says = "the graphics card refuses it"
            self.log(f"[stage] neon in depth cannot be drawn: {type(ex).__name__}: {ex}"[:400])
            return None

    def _on_the_form(self, sset, size, wanted):
        """{the shader's number: texture} of the looks on the measured form that are shown now; none on other windows, in Lean Mode, or until the form is read."""
        r = self.store.room
        if not wanted or size is None or self.owner is not self or r.lean:
            return {}
        from . import forms as M
        if self._forms is None:
            self._forms = M.Forms(self.ctx)
        f = self._forms.source.get(r.form_file, sset)
        if self._forms.source.error != self._form_said:
            self._form_said = self._forms.source.error
            if self._form_said:
                self.log(f"[stage] measured form: {self._form_said}: a form guessed from the outlines is used")
        if f is None:
            return {}
        s = M.settings(r.values, f, r.t, r.phase, r.beat, calm=bool(getattr(self.store, "limited", False)))
        return {n: self._forms.draw(f, size, k, s) for k, n in _room.FORMS.items() if n in wanted}

    def _illusion(self, kind, sset, size, v, t, beat):
        """One illusion's light as a texture, or None: not this window, Lean Mode, no measured room, or not ready yet."""
        r = self.store.room
        if size is None or self.owner is not self or r.lean:
            return None
        from . import illusion_room as Q
        if self._ill is None:
            self._ill = Q.Pictures(self.ctx)
        place = self._ill.source.get(r.space_file, sset)
        if place is None:
            if self._ill.source.error:
                self._say_once(f"{kind}: {self._ill.source.error}")
            return None
        tex = self._ill.draw(kind, place, size, v, t, beat, calm=bool(getattr(self.store, "limited", False)))
        if tex is None:
            self._say_once("sanctuary: nothing in the map is a cloth: choose `cloth` under In the room for the surface it shall open in")
        return tex

    def _ahead(self, o):
        """The room for the illusions takes seconds to work out, and the wall would be black meanwhile. So it is begun, beside the show, as soon as any Room look is on, also in a BLACKOUT."""
        r = getattr(self.store, "room", None)
        if r is None or self.owner is not self:
            return
        sset, names, k = self._draw_set(o), _room._ill.LOOKS, int(round(r.values["room_kind"]))
        kinds = {x.kind for x in r.over if x.kind in names} | ({s.get("look") for s in sset.enabled() if s.get("look") in names} | ({_room.KINDS[k]} & set(names)) if r.on else set())
        if r.lean or r.space_file is None or not (r.on or kinds):
            r.space_says = ""
            return
        try:
            if self._ill is None:
                from . import illusion_room as Q
                self._ill = Q.Pictures(self.ctx)
            self._ill.source.get(r.space_file, sset)
            r.space_says = self._ill.source.says(kinds) if kinds else ""
        except Exception as ex:                                   # never the reason for a broken frame
            self._say_once(f"room for the illusions: {type(ex).__name__}: {ex}")

    def _illusions(self, sset, size, wanted):
        r, out = self.store.room, {}
        for k, n in _room._ill.LOOKS.items():
            tex = self._illusion(k, sset, size, r.values, r.t, r.beat) if n in wanted else None
            if tex is not None:
                out[n] = tex
        return out

    def _fairies(self, target, fw, fh, o):
        """Small ones that live behind the mapped things, over whatever is shown (stage.mapping.fairies). On the main window's output, whose things they know. Never the reason for a broken frame."""
        s = getattr(self.store, "fairies", None)
        if s is None or not s.showing or self._fairy == () or s.level <= DARK or self.owner is not self or getattr(self.store, "dark", False):
            return
        try:
            got = s.picture(tuple(o.size))
            if got is None or got[0] is None and got[1] is None:
                return
            if self._fairy is None:
                from . import fairy_draw, hiding
                self._fairy = ()                             # a card that refuses their programs is not asked again in every frame
                veil = hiding.Veil(self.ctx)
                self._fairy = (veil, fairy_draw.Painter(self.ctx, veil))
            self._fairy[0].load(s.life.cover)
            target.use()
            self._fairy[1].draw(tuple(o.size), (int(fw), int(fh)), *got, level=s.level, margin=s.values["fairy_edge"])
        except Exception as ex:
            said = f"{type(ex).__name__}: {ex}"[:200]
            if said != self._fairy_said:
                self._fairy_said = said
                self.log(f"[stage] fairies: {said}")

    def _load_ways(self, a):
        t = self._ways_tex
        if t is not None and (a is None or t.size != (a.shape[1], a.shape[0])):
            t.release()
            t = None
        if a is not None:
            if t is None:
                t = self.ctx.texture((a.shape[1], a.shape[0]), 4, a.tobytes(), dtype="f4")
                t.filter, t.repeat_x, t.repeat_y = (moderngl.LINEAR, moderngl.LINEAR), False, False
            else:
                t.write(a.tobytes())
        self._ways_tex = t

    def _draw_set(self, o):
        return o.set if o.set.surfaces else self._full_set(o.size)

    def _draw_mapped(self, o, target, fw, fh, blend_on, now):
        """Surfaces (or the implicit full frame) and the edge blend; a failure draws the stretched picture this frame."""
        self._ahead(o)
        self._depth_ahead(o)
        if getattr(self.store, "dark", False):
            # BLACKOUT: the show's picture is black already, but a surface with a plain colour, a lit edge or the blend's lifted black is not
            target.use()
            self.ctx.viewport = (0, 0, fw, fh)
            target.clear(0.0, 0.0, 0.0, 1.0)
            return "mapped"
        mode = self._draw_surfaces(o, target, fw, fh, blend_on, now)
        if self._cell_walls:
            self._tidy_walls()
        return mode

    def _over_all(self, target, size):
        """What lies over everything on the wall, at the projector's own places, in the grid's order (room_layers). An error costs one of them, never the others and never the frame."""
        if self.owner is not self:
            return
        now = time.monotonic()
        for x in self.store.room.over:
            if now < self._rests.get(x.uid, 0.0):
                continue
            try:
                if x.kind == "figures":
                    self._lay_figures(x, target, size)
                elif x.kind in _layers.DRAWN:
                    self._lay_look(x, target, size)
            except Exception as ex:
                if x.kind != "figures":                         # a look that cannot be made is not tried again in every frame; the others go on
                    self._rests = {**{k: t for k, t in self._rests.items() if t > now}, x.uid: now + 2.0}
                self._say_once(f"{x.kind}: {type(ex).__name__}: {ex}")

    def _lay_look(self, x, target, size):
        """A room look of the grid: drawn for the projector's own pixels, then laid over what is there with its layer's blend."""
        cell, o, main = x.source["cell"], self.output(), self.store.room
        answers = main.answers == x.uid and main.touches.count > 0  # figures touch things: this is the look that answers with its light
        sset = self._draw_set(o)
        if x.kind in _room._ill.LOOKS:
            tex = self._illusion(x.kind, sset, size, cell.values, cell.t, cell.beat)
            if tex is not None:
                if self._lay is None:
                    from .laying import Laying
                    self._lay = Laying(self.ctx)
                self._lay.over(tex, target, size, x.much, self.owner.master, x.blend, None, (0.0,) * 4)
            return
        from . import neon as N
        if self._neon is None:                                     # one painter serves them all, one after the other: the shapes are on the card once
            self._neon = N.Neon(self.ctx, getattr(self.store, "models_dir", None))
        if not self._neon.known(sset):                             # still being worked out
            if self._neon.fields.error:
                self._say_once(f"room looks: the shapes of the mapping cannot be worked out: {self._neon.fields.error}")
            return
        if x.kind == "blocks":
            from . import blocks as B
            wall = self._cell_walls.get(x.uid)
            if wall is None:
                wall = self._cell_walls[x.uid] = self._new_blocks()
            g = main.geometry(tuple(o.size))
            s = B.settings(cell.values, g, cell.t, cell.dt, cell.beat, calm=bool(getattr(self.store, "limited", False)), model=main.model, rays=self.block_rays)
            if answers:
                s["touches"] = main.touches.solid(g)
                self._stamp(s["touches"], main.touches, main.space(tuple(sset.output)))
            tex = wall.draw(g, size, dict(s, joints=1.0, missing=0.14), self.program_tex)
        else:
            hands = cell.sweeps.hands if x.kind == "hands" else None
            s = N.settings(cell.values, cell.sweeps, cell.t, main.space(tuple(o.size)), cell.watch, "", hands)
            if x.kind == "hands":
                s.update(alone=True, clears=0.72)                      # what is below them dims near them, as the neon wall does
            elif answers:
                s.update(touches=main.touches.uniforms(tuple(sset.output), s["line"][0]))
            tex = self._neon.draw(sset, size, s, None)
        if tex is None:
            return
        if self._lay is None:
            from .laying import Laying
            self._lay = Laying(self.ctx)
        self._lay.over(tex, target, size, x.much, self.owner.master, x.blend, self._neon.field if x.kind == "blocks" else None,
                       (max(cell.sweeps.act[0], 0.002), cell.sweeps.act[1], cell.t / 24.0 % 1.0, 0.8) if x.kind == "blocks" else (0.0,) * 4)

    def _tidy_walls(self):
        """The block walls of cells that have not been drawn for a while go."""
        cells = self.store.room.cells
        for uid in [u for u in self._cell_walls if cells is None or u not in cells.all]:
            self._cell_walls.pop(uid).release()

    def _lay_figures(self, x, target, size):
        if self._figures is None:
            from ..play.draw import Drawer
            self._figures = Drawer(self.ctx, getattr(self.store, "models_dir", None), plain=bool(self.store.room.lean))
        tex = self._figures.draw(x.source["show"], size)
        if tex is not None:
            self._figures.lay(tex, target, size, x.much * self.owner.master)

    def _say_once(self, text):
        said = self.__dict__.setdefault("_said", set())
        if text[:120] not in said and len(said) < 16:
            said.add(text[:120])
            self.log(f"[stage] {text}")

    def _draw_surfaces(self, o, target, fw, fh, blend_on, now):
        draw_set = self._draw_set(o)
        self.surf.level = level = self.owner.master
        try:
            if self.gate.fails >= self.gate.MAX_FAILS and now < self.gate.retry_at:
                raise _Waiting()
            self.surf.room = self._room(draw_set, (int(fw), int(fh)))
            self._film_place(draw_set)
            self.surf.steady = bool(getattr(self.store, "limited", False))
            if blend_on:
                tex, fbo = self._mapped_target(fw, fh)
                self.surf.render(draw_set, self.program_tex, fbo, (fw, fh), self.t)
                self._fairies(fbo, fw, fh, o)
                self._over_all(fbo, (int(fw), int(fh)))        # before the edge blend: where two projectors overlap, it has to dim them, too
                w, g, lift = blend_uniforms(o, fw, fh)
                if level <= DARK:                          # at master 0 the audience sees nothing: the lifted black goes out too
                    lift = (0.0,) * 4
                self._blend(tex, target, fw, fh, (w, g, lift))
            else:
                self.surf.render(draw_set, self.program_tex, target, (fw, fh), self.t)
                self._fairies(target, fw, fh, o)
                self._over_all(target, (int(fw), int(fh)))
            self.gate.ok()
            if self.surf.warp_error != self._warp_said:    # a curved surface the GPU refused is drawn as its plain quad
                self._warp_said = self.surf.warp_error
                if self._warp_said:
                    self.log(f"[stage] mapping: {self._warp_said}: shown with its four corners only")
            return "mapped"
        except Exception as ex:
            if not isinstance(ex, _Waiting):
                self.log(self.gate.failed(now, f"{type(ex).__name__}: {ex}"))
            try:                                           # this frame: the program picture, stretched
                self._blend(self.program_tex, target, fw, fh, ((0.0,) * 4, (1.0,) * 4, (0.0,) * 4))
            except Exception:
                pass
            return "fallback"

    def _full_set(self, size):
        if self._full is None or self._full[0] != tuple(size):
            st = S.SurfaceSet(size, [S.new_surface(1, size, "Full frame")])
            st.frame_aspect = self.program_size[0] / self.program_size[1]
            self._full = (tuple(size), st)
        return self._full[1]

    def _mapped_target(self, fw, fh):
        if self.mapped is None or self.mapped[0] != (fw, fh):
            tex = self.ctx.texture((fw, fh), 4)            # the new one first: a failure leaves the old one usable
            try:
                tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
                tex.repeat_x = tex.repeat_y = False
                fbo = self.ctx.framebuffer([tex])
            except BaseException:
                tex.release()
                raise
            old, self.mapped = self.mapped, ((fw, fh), tex, fbo)
            if old is not None:
                old[2].release()
                old[1].release()
        return self.mapped[1], self.mapped[2]

    def _safe_aids(self, target, fw, fh, levels, sset):
        """The aids and outlines never take the output down (fonts or Pillow missing, a texture refused): logged once
        per kind of error, the picture under them is already drawn. None of them in a BLACKOUT."""
        if getattr(self.store, "dark", False):
            return
        try:
            self._aids(target, fw, fh, levels, sset)
        except Exception as ex:
            seen = self.__dict__.setdefault("_aid_errors", set())
            key = f"{type(ex).__name__}: {ex}"[:120]
            if key not in seen and len(seen) < 16:
                seen.add(key)
                self.log(f"[stage] calibration aids: {key}")

    def _blend(self, tex, target, fw, fh, uni):
        w, g, lift = uni
        p = self.blend_prog
        target.use()
        self.ctx.viewport = (0, 0, fw, fh)
        self.ctx.disable(moderngl.BLEND)
        p["fb"].value = (float(fw), float(fh))
        p["bw"].value = tuple(float(x) for x in w)
        p["bg"].value = tuple(float(x) for x in g)
        p["bl"].value = tuple(float(x) for x in lift)
        tex.use(0)
        self.blend_vao.render(moderngl.TRIANGLES, vertices=3)

    def _aids(self, target, fw, fh, levels, sset):
        cross = levels.get("cross", 0.0) if self._cross is not None else 0.0
        if levels["grid"] > 0.0 or levels["black"] > 0.0 or levels["white"] > 0.0 or cross > 0.0:
            p = self.aids_prog
            target.use()
            self.ctx.viewport = (0, 0, fw, fh)
            p["fb"].value = (float(fw), float(fh))
            p["gridA"].value = float(levels["grid"])
            p["blackA"].value = float(levels["black"])
            p["whiteA"].value = float(levels["white"])
            p["crossA"].value = float(cross)
            if cross > 0.0:
                self._cross_uniforms(p, fw, fh)
            self.ctx.enable(moderngl.BLEND)
            self.ctx.blend_func = (moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)
            try:
                self.aids_vao.render(moderngl.TRIANGLES, vertices=3)
            finally:
                self.ctx.disable(moderngl.BLEND)
                self.ctx.blend_func = moderngl.DEFAULT_BLENDING
        if levels["grid"] > 0.0 and any(_warp.active(s) for s in sset.surfaces):
            self.surf.render_test_grid(sset, target, (fw, fh), levels["grid"])
        if levels["heat"] > 0.0 and any(_warp.active(s) for s in sset.surfaces):
            self.surf.render_heat(sset, target, (fw, fh), levels["heat"], self.program_tex)
        if levels["outline"] > 0.0 and sset.surfaces:
            self.surf.render_overlay(sset, target, (fw, fh), levels["outline"], self.store.aids.get("surface_grid", False))


    def _wall(self, target, fw, fh):
        """The pictures of a wall scan, over everything; the other projectors go black meanwhile."""
        fr = self.store.wall.frame(self.store.active if self.index is None else self.index, (fw, fh), getattr(self.store, "dark", False))
        if fr is None:
            if self.painter is not None:
                self.painter.release()
                self.painter = None
            return
        if self.painter is None:
            self.painter = WallPainter(self.ctx)
        self.painter.draw(target, fw, fh, fr)

    def _cross_uniforms(self, p, fw, fh):
        """The crosshair aid's points, from the session's output pixels (y down) to this window's (y up)."""
        aid = self._cross
        ow, oh = aid["size"]
        kx, ky = fw / float(ow), fh / float(oh)

        def pack(pts):
            a = np.zeros((CROSS_MAX, 2), "f4")
            for i, (x, y) in enumerate(pts[:CROSS_MAX]):
                a[i] = (x * kx, fh - y * ky)
            return a.tobytes()
        p["cross_n"].value = min(len(aid["points"]), CROSS_MAX)
        p["cross_sel"].value = -1 if aid["selected"] is None else int(aid["selected"])
        p["ghost_n"].value = min(len(aid["ghosts"]), CROSS_MAX)
        p["cross_pts"].write(pack(aid["points"]))
        p["ghost_pts"].write(pack(aid["ghosts"]))
        own, laid = aid.get("lines") or [], aid.get("placed") or []
        rows = own[:LINE_MAX - len(laid)] + laid
        a = np.zeros((LINE_MAX, 4), "f4")
        for i, (x1, y1, x2, y2) in enumerate(rows):
            a[i] = (x1 * kx, fh - y1 * ky, x2 * kx, fh - y2 * ky)
        p["line_n"].value, p["line_own"].value = len(rows), len(rows) - len(laid)
        p["line_pts"].write(a.tobytes())


def _on_square(sset, s, at):
    """A point of the output on a surface's own square, v up; far to that side when the square's plane never gets there."""
    try:
        u, v = S.apply_h(sset.local_matrix(s), at)
        if -40 < u < 40 and -40 < v < 40:
            return (float(u), float(1.0 - v))
    except (ValueError, ZeroDivisionError):
        pass
    cx, cy = (sum(p[k] for p in s["corners"]) / 4 for k in (0, 1))
    return (0.5 + (at[0] - cx) / 300.0, 0.5 - (at[1] - cy) / 300.0)


class _Waiting(Exception):
    """The gate is waiting to retry the mapped pass (after MAX_FAILS failures)."""


class MappingOutput(OutputView):
    """The main window's output stage. It owns the PROGRAM target (the texture every window samples) and the
    compositor call, and draws the main window's output. With other windows attached (`extra_outputs`: the outputs
    they show) it always renders the program once into the target, gives the limiter one weights row per output and
    drops a fence the other contexts wait on before they sample (`take_fence`)."""

    def __init__(self, ctx, store, program_size=(1280, 720), log=print, now=time.monotonic):
        program_size = (int(program_size[0]), int(program_size[1]))
        tex = ctx.texture(program_size, 4)
        tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        tex.repeat_x = tex.repeat_y = False
        super().__init__(ctx, store, tex, program_size, index=None, log=log, now=now)
        self.program_fbo = ctx.framebuffer([self.program_tex])
        self.program_fbo.clear(0.0, 0.0, 0.0, 1.0)
        self._wkey, self._weights_set = None, False
        self.extra_outputs = []                            # outputs other windows show (stage.app sets it each frame)
        self.want_program = False                          # draw the program target even with one window and no mapping
        self.fence = None
        self.program_frames = 0                            # how many times the program target was drawn

    # ------------------------------------------------------------------ public
    def render(self, comp, plan, target, fw, fh, dt):
        """One frame into `target` (the window's framebuffer; an fbo in tests) of size fw x fh. Returns the path taken."""
        m = plan.get("master", 1.0)
        self.master = min(max(float(m), 0.0), 1.0) if isinstance(m, (int, float)) and math.isfinite(m) else 1.0
        if self.extra_outputs or self.want_program:
            return self._render_shared(comp, plan, target, fw, fh, dt)
        dt = float(dt) if dt is not None else 1.0 / 60.0
        self.t += dt
        store = self.store
        o = store.output()
        levels = self.aids.step(dt, self._switches())
        sset = o.set
        blend_on = _out.blend_active(o.blend)
        now = self._now()
        path = self.gate.plan((fw, fh), bool(sset.surfaces) or blend_on or self._room_on() or self._fairies_on() or self._looks_on(), True, now)
        if path == "skip":
            return "skip"
        if path == "mapped":
            draw_set = self._draw_set(o)
            self._weights(comp, [draw_set])
            comp.render(plan, self.program_fbo, dt=dt)       # the limiter runs here, on the program picture
            self.program_frames += 1
            mode = self._draw_mapped(o, target, fw, fh, blend_on, now)
        else:
            self._weights(comp, None)
            self._direct(comp, plan, target, fw, fh, dt)
            mode = self.gate.mode                              # "direct", or "fallback" while the gate waits to retry
        if store.seen.want:
            self._keep(target, fw, fh, o)
        self._safe_aids(target, fw, fh, levels, sset)
        self._wall(target, fw, fh)
        store.render_mode = mode
        self.last = dict(mode=mode, surfaces=len(sset.surfaces))
        try:
            target.use()
        except Exception:
            pass
        store.room.after()
        return mode

    def redraw(self, target, fw, fh, dt):
        """Several windows, frozen: the main window's output again from the program target as it is (no compositor)."""
        mode = self.draw(target, fw, fh, dt)
        self.store.render_mode = mode
        return mode

    def take_fence(self):
        f, self.fence = self.fence, None
        return f

    def release(self):
        delete_fence(self.take_fence())
        super().release()
        for obj in (self.program_fbo, self.program_tex):
            obj.release()

    # ------------------------------------------------------------------ parts
    def _render_shared(self, comp, plan, target, fw, fh, dt):
        """Several windows: the program is rendered ONCE, here, whether or not the main window is visible."""
        store = self.store
        sets = [self._draw_set(store.output())]
        for k in self.extra_outputs:
            try:
                sets.append(self._extra_set(k))
            except ValueError:
                pass
        self._weights(comp, sets)
        comp.render(plan, self.program_fbo, dt=dt)
        self.program_frames += 1
        delete_fence(self.fence)
        self.fence = make_fence()
        if self.fence is None:
            _finish(self.ctx)                              # without a fence the others could sample a half-drawn frame
        mode = self.draw(target, fw, fh, dt)
        store.render_mode = mode
        try:
            target.use()
        except Exception:
            pass
        store.room.after()
        return mode

    def _extra_set(self, k):
        o = self.store.output(k)
        if o.set.surfaces:
            return o.set
        st = S.SurfaceSet(o.size, [S.new_surface(1, o.size, "Full frame")])
        st.frame_aspect = self.program_size[0] / self.program_size[1]
        return st

    def _direct(self, comp, plan, target, fw, fh, dt):
        """Exactly what the program does without mapping."""
        target.use()
        self.ctx.viewport = (0, 0, fw, fh)
        comp.render(plan, None if target is self.ctx.screen else target, dt=dt)

    def _weights(self, comp, ssets):
        """None: the picture is shown as rendered. One set: the old 1-D weights. Several: one row per output."""
        setter = getattr(comp, "set_limiter_weights", None)
        if setter is None:
            return
        if ssets is None:
            if self._weights_set:
                setter(None)
                self._weights_set, self._wkey = False, None
            return
        key = (tuple(_cov.weights_key(s) for s in ssets), self.program_size)
        if key != self._wkey or not self._weights_set:
            if len(ssets) == 1:
                setter(_cov.cell_weights(ssets[0], self.program_size))
            else:
                setter(_cov.output_weights(ssets, self.program_size))
            self._wkey, self._weights_set = key, True
