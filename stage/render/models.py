"""3D model clips on the GPU: load each `.glb` once (on a worker thread), keep its triangles in a vertex buffer, and draw
it with a depth buffer into two pictures the compositor's `gen_model` pass reads (see shaders.MODEL_*).

A model whose file changes is read again (checked at most every RECHECK_S seconds), so a model re-exported under the
same name shows its new shape without touching the show. A file that cannot be read is reported in `issues` with the
reason and read again once the file changes. At most KEEP models stay on the GPU: the one used longest ago is let go.

Besides the two pictures, `draw` makes (only when their controls are up, so a plain model costs what it did):
- the see-through shells (`xray`, `echo`): the triangles again, added on top of each other with no depth test;
- the bloom (`glow`): the model's light at half size, blurred over four more halvings.
`copies` and the shells are instances of the one vertex buffer; a heavy model gets fewer of them (DRAW_TRIANGLES).
A skin (a clip wrapped onto the surface) is sampled by the surface shader: the compositor hands `draw` the clip's
handle, frame and format.
"""
import math
import threading
import time
from collections import OrderedDict, namedtuple
from concurrent.futures import ThreadPoolExecutor

import moderngl
import numpy as np

from .. import anchors as _an
from .. import faces as _faces
from .. import meshes as _mesh
from . import morphs as _morphs
from . import percepts as _percepts
from .. import morph as _morph_plan
from ..mapping import pose as _pose
from . import shaders as _sh

RECHECK_S = 2.0
ANCHOR_CENTRE = 0.7             # at the middle of an aligned change the anchors' middle is drawn this far towards the picture's middle


def anchored_view(view, xform, centre, k):
    """The view of a model in an anchor-aligned change (stage.anchors.frames): `xform` moves the model into the frame
    the pair shares, and the anchors' middle (`centre`, in that frame) is pulled `k` (0..1) of the way to the
    picture's middle, sideways and up only (never nearer or further)."""
    v64 = np.asarray(view, np.float64)
    at = v64 @ np.r_[np.asarray(centre, np.float64), 1.0]
    shift = np.eye(4)
    shift[0, 3], shift[1, 3] = -at[0] * k, -at[1] * k
    return (shift @ v64 @ np.asarray(xform, np.float64)).astype(np.float32)

KEEP = 24
WARM_BUDGET = 300_000_000      # triangles loaded ahead for a morph (`warm`) stop at this much video memory
GPU_BUDGET = 1_200_000_000     # ...and at most this much video memory of their shapes and pictures, on a 4 GB card
FOV_Y = math.radians(35.0)
DIST = 1.0 / math.sin(FOV_Y / 2.0)          # a sphere of radius 1 at this distance just fills the frame height
TILT_MAX = math.pi / 2.0
TARGETS = 6                                  # model pictures kept, one per target size (output windows, preview)
WOBBLE_MAX = 0.45                            # radians either way at wobble 1
SKIN_UNIT = 6                                # texture units free in every compositor pass (it uses 0-4 and 5, depth)
BLOOM_UNIT = 7
TEX_UNIT = 8                                 # the model's own picture: units 0-5 are the compositor's, 6 the skin, 7 the bloom
DRAW_TRIANGLES = 1_000_000                   # most triangles one pass draws: copies and shells of a heavy model are cut
BLOOM_LEVELS = 4                             # halvings below the half-size light picture
BLOOM_GAIN = 0.55
FALLBACK_SAMPLE = ("vec4 stage_sample(sampler2DArray tex, vec2 uv, float frame, int format) {"
                   " return texture(tex, vec3(uv, floor(frame))); }")
_ATTRS = (("3f", "in_pos"), ("3f", "in_nrm"), ("3f", "in_col"), ("3f", "in_ctr"), ("2f", "in_uv"), ("3f", "in_glow"), ("1f", "in_tx"))
_SHAPE = ("explode", "shrink", "twist", "ripple", "spread", "xray", "echo")
assert abs(_sh.MODEL_DIST - DIST) < 1e-9
LOOK_DIST = round(_sh.MODEL_DIST, 9)         # the look shaders' usual distance, digit for digit as they have it

# What `draw` returns: the lit surface, the normal and distance, and (or None) the see-through shells and the bloom.
# `fly` is None in orbit mode, else (fog distance along the way, tan of half the field of view across, tan up, the way
# it flies in camera space as a 3-tuple): what the look pass needs for the fog and the depth edges. `pose` is None, or
# (the camera stood at the projector, see `pose_view`) how far away the model's middle is: the caller must then place
# the picture untransformed, and the look pass takes that distance in place of DIST.
Pics = namedtuple("Pics", "surf geo aura bloom fly pose", defaults=(None, None))
POSE_IN_FLY = "projector: the calibrated pose is not used in a fly-through (fly is on)"
POSE_IN_SCENE = "projector: the calibrated pose is not used in a 3D scene"
POSE_BEHIND = "projector: the saved pose cannot be drawn (part of the model would be behind the projector): calibrate it again"
Plan = namedtuple("Plan", "length n far copies k0 notes")
FLY_MAX_REPEATS = 64                         # most copies of the segment in a fly-through
FLY_FOV = (35.0, 110.0)                      # degrees, `fov` 0 to 1 (vertical)
FLY_LANE = 0.9                               # lane +-1 puts the camera this fraction of the corridor's half width off its middle
FLY_AHEAD = (1.5, 54.0)                      # segments seen at fog 1 and at fog 0 (added to 1.5, shaped by (1 - fog)^2)
FLY_YAW = math.radians(60.0)
FLY_SWAY = 0.4                               # half widths of lane sway at wobble 1
SCENE_MEMBERS = 4                            # a 3D scene: the cell's model and up to three more (stage.scene_physics)
SCENE_ASPECT = 16.0 / 9.0                    # x = +-SCENE_ASPECT in a scene's places is the frame's side (scene_physics.ASPECT)
SCENE_TRIANGLES = 700_000                    # most triangles a scene draws: members past it are left out, with a note
SCENE_TURN = math.pi * (3.0 - math.sqrt(5.0))   # each member's heading is turned on by the golden angle from the last


def scene_parse(scene):
    """A draw's `scene` {models: [model ids], at: [[x, y, z, radius], ...]} checked: (models, places) or None (no
    scene, or a malformed one: the plain model is drawn). At most SCENE_MEMBERS; the places are frame half heights
    (x reaches the sides at +-SCENE_ASPECT) and the radius is the member's `size`; a fifth number is how far the member
    is dissolved (`scene_phase`: 0 whole, 1 gone; 0 when missing). Places come back as (x, y, z, radius, fade)."""
    if not isinstance(scene, dict):
        return None
    models, at = scene.get("models"), scene.get("at")
    if not isinstance(models, list) or not isinstance(at, list) or not models or len(models) != len(at):
        return None
    if len(models) > SCENE_MEMBERS or any(not isinstance(m, str) for m in models):
        return None
    places = []
    for p in at:
        if not isinstance(p, (list, tuple)) or len(p) not in (4, 5):
            return None
        try:
            q = tuple(float(v) for v in p)
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(v) for v in q) or q[3] <= 0.0 or max(abs(v) for v in q) > 10.0:
            return None
        places.append(q[:4] + (min(max(q[4], 0.0), 1.0) if len(q) == 5 else 0.0,))
    return models, places


def perspective(aspect, near=0.05, far=50.0, fov=FOV_Y):
    f = 1.0 / math.tan(fov / 2.0)
    return np.array([[f / aspect, 0, 0, 0], [0, f, 0, 0],
                     [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)], [0, 0, -1, 0]], np.float32)


def model_view(turn, tilt, size, roll=0.0):
    """Turn about the model's upright axis (the heading), then lean it towards the viewer (tilt), then bank it about
    the view axis (roll, positive clockwise as seen), scale, and push it out to DIST. Tilt and roll act on the screen,
    so they mean the same whatever the heading."""
    cy, sy = math.cos(turn), math.sin(turn)
    cx, sx = math.cos(tilt), math.sin(tilt)
    cz, sz = math.cos(roll), math.sin(roll)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    rz = np.array([[cz, sz, 0], [-sz, cz, 0], [0, 0, 1]])
    m = np.eye(4)
    m[:3, :3] = rz @ rx @ ry * size
    m[2, 3] = -DIST
    return m.astype(np.float32)


POSE_NEAR = 1.0e-3          # the nearest a calibrated camera's near plane comes (model radii)
POSE_PAD = 2.0              # its near and far planes stand this factor clear of the model
_GL_AXES = np.diag([1.0, -1.0, -1.0])       # OpenCV's camera (y down, z forward) to GL's (y up, looking down -z)


def pose_parse(pose):
    """A draw's `pose` {p: [12 numbers, P by rows], size: [w, h], ...} checked: (P 3 x 4, (w, h)) or None (no pose, or
    a malformed one: the plain model is drawn). P takes a model point to pixels of `size` (origin top left, y down)."""
    if not isinstance(pose, dict):
        return None
    p, size = pose.get("p"), pose.get("size")
    if not isinstance(p, (list, tuple)) or len(p) != 12 or not isinstance(size, (list, tuple)) or len(size) != 2:
        return None
    try:
        p = np.array([float(v) for v in p], np.float64).reshape(3, 4)
        w, h = float(size[0]), float(size[1])
    except (TypeError, ValueError):
        return None
    if not np.isfinite(p).all() or not (math.isfinite(w) and math.isfinite(h) and w >= 1.0 and h >= 1.0):
        return None
    return p, (w, h)


def pose_view(p, size, points):
    """The model camera standing at the projector: (model_view 4 x 4, projection 4 x 4, near, far) as float64, or None
    when `p` cannot be a camera in front of the model (the plain model is drawn then).

    `p` is the calibrated 3 x 4 matrix (12 numbers by rows: model space to pixels of `size` = (w, h), origin top left,
    y down). It is split as K [R | t] (stage.mapping.pose.decompose): the model view is [R | t] in GL's axes, a pure
    rotation and a move, which is what the shaders' `mat3(mv) * normal` needs; everything the lens does (two focal
    lengths, skew, an off-centre principal point, so a keystone as well) goes into the projection. Only the shape of
    `size` matters, not its numbers: the result is in the picture's own -1..1, so it draws at any resolution.

    Near and far come from `points` (the model's probe points; none: a ball of radius 1) through the view, POSE_PAD
    clear of them, and near is never under POSE_NEAR."""
    try:
        p = np.asarray(p, np.float64)
        w, h = float(size[0]), float(size[1])
    except (TypeError, ValueError, IndexError):
        return None
    if p.size != 12 or len(size) != 2 or not np.isfinite(p).all() or not (w >= 1.0 and h >= 1.0):
        return None
    p = p.reshape(3, 4)
    if not np.linalg.norm(p[2, :3]) > 0.0:
        return None
    try:
        with np.errstate(all="ignore"):
            k, r, t = _pose.decompose(p)
    except np.linalg.LinAlgError:
        return None
    if not (np.isfinite(k).all() and np.isfinite(r).all() and np.isfinite(t).all() and k[0, 0] > 0.0 and k[1, 1] > 0.0):
        return None
    pts = None if points is None else np.asarray(points, np.float64).reshape(-1, 3)
    if pts is None or not len(pts):
        mid = float(t[2])                                        # the model's middle, and its radius either way
        lo, hi = mid - 1.0, mid + 1.0
    else:
        depth = pts @ r[2] + t[2]
        lo, hi = float(depth.min()), float(depth.max())
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo <= 0.0:
        return None                                              # part of the model is behind the projector
    near = max(lo / POSE_PAD, POSE_NEAR)
    far = max(hi * POSE_PAD, near * 2.0)
    mv = np.eye(4)
    mv[:3, :3] = _GL_AXES @ r
    mv[:3, 3] = _GL_AXES @ t
    fx, skew, cx, fy, cy = k[0, 0], k[0, 1], k[0, 2], k[1, 1], k[1, 2]
    proj = np.array([[2.0 * fx / w, -2.0 * skew / w, (w - 2.0 * cx) / w, 0.0],
                     [0.0, 2.0 * fy / h, (2.0 * cy - h) / h, 0.0],
                     [0.0, 0.0, (far + near) / (near - far), 2.0 * far * near / (near - far)],
                     [0.0, 0.0, -1.0, 0.0]])
    return mv, proj, near, far


CLOSE_CLEAR = 0.12          # all the way in: the camera's distance from the surface, in units of the model's radius x size
CLOSE_REACH = 0.18          # the surface under the aim: the points about this near to the view axis (model radii)
CLOSE_SOFT = 0.05           # how far below the highest of those points the others still count (model radii)
GRAZE_MAX_DEG = 78.0        # `graze` 1: the view is laid this far over from straight down onto the surface
PROBE_POINTS = 12000        # how many of a model's vertices are kept to find its surface with


def _surface(p, x, y, size):
    """The height (z) of the surface under the spot (x, y), from the points `p` (turned and scaled, centred on the
    origin). Every point has a say that falls away smoothly with its distance from the spot and with its depth below
    the highest ones, so the height glides as the spot moves or the model turns (the highest single point would jump
    from one vertex to the next). Past the model's edge the nearest part of it counts."""
    off = np.hypot(p[:, 0] - x, p[:, 1] - y)
    sigma = CLOSE_REACH * size / 3.0
    off = off - max(float(off.min()) - sigma, 0.0)
    w = p[:, 2] / (CLOSE_SOFT * size) - 0.5 * (off / sigma) ** 2
    w = np.exp(w - w.max())
    return float((w * p[:, 2]).sum() / w.sum())


GLIDE_SECONDS = 3.0         # `glide` 1: the camera takes this long to cover 90 % of a change of close / aim / graze
GLIDE_RESTART = 0.5         # seconds without a frame after which the camera starts where its controls are
BANK_MAX_DEG = 18.0         # the most the camera banks into a sideways move
BANK_PER_SPEED = 0.35       # radians of bank per model radius a second of sideways aim, all the way in
BANK_SECONDS = 0.4          # the bank's own inertia
SURFACE_UP, SURFACE_DOWN = 0.15, 0.4    # seconds the remembered ground takes to rise and to fall under the camera
CRUISE_BEATS = 32.0         # `cruise` 1 flies once round the model in this many beats
CRUISE_EASE = 1.5           # beats the cruise takes to pick up or lose speed
CRUISE_HOME = 0.3           # let go, the way left to upright shrinks by this share a beat


def glide_step(state, target, dt, glide):
    """One frame of the camera's glide. `target` is (aim_x, aim_y, close, graze) as the controls stand, optionally with
    the orbit (-1..1, wrapping) as a fifth; `state` a dict this function keeps between frames (empty at first), `dt`
    the seconds since the last frame, `glide` 0..1. Returns (aim_x, aim_y, close, graze, bank) and the orbit when it
    was given: the values eased towards the target with a critically damped spring (so a knob thrown over, a stepped
    command or a lane's corner never jumps the view, it eases in and out and does not overshoot; the same path at
    any frame rate; the orbit goes the short way round) and the bank in radians to add to the roll (into a sideways
    move of the aim, more the closer in, with its own inertia). `glide` 0 follows at once. A first frame, or one
    after GLIDE_RESTART seconds, starts on the target. Values that have arrived are exactly the target."""
    g = np.array([float(t) for t in target], np.float64)
    n = len(g)
    T = min(max(float(glide), 0.0), 1.0) * GLIDE_SECONDS
    if "x" not in state or len(state["x"]) != n or T <= 0.0 or not 0.0 <= dt <= GLIDE_RESTART:
        state["x"], state["v"], state["bank"] = g, np.zeros(n), 0.0
        return (*g[:4].tolist(), 0.0, *g[4:].tolist())
    w = 3.89 / T                                                  # a critically damped spring covers 90 % in 3.89 / w
    x, v = state["x"], state["v"]
    e = x - g
    if n > 4:
        e[4] = (e[4] + 1.0) % 2.0 - 1.0                           # the orbit wraps: the short way round
    k = (v + w * e) * dt
    decay = math.exp(-w * dt)
    x, v = g + (e + k) * decay, (v - w * k) * decay
    if np.abs(x - g).max() < 1.0e-5 and np.abs(v).max() < 1.0e-4:
        x, v = g, np.zeros(n)
    elif n > 4:
        x[4] = (x[4] + 1.0) % 2.0 - 1.0
    lim = math.radians(BANK_MAX_DEG)
    want = -lim * math.tanh(BANK_PER_SPEED * v[0] / lim) * min(max(x[2], 0.0), 1.0)
    bank = want + (state["bank"] - want) * math.exp(-dt / BANK_SECONDS)
    bank = 0.0 if abs(bank) < 1.0e-6 and want == 0.0 else bank
    state["x"], state["v"], state["bank"] = x, v, bank
    return (*x[:4].tolist(), bank, *x[4:].tolist())


def cruise_step(state, cruise, beats):
    """The cruise after `beats` more beats: `state` and the result are (place round the model in turns 0..1, speed in
    turns a beat). The speed eases to `cruise` / CRUISE_BEATS (backwards when negative) over about CRUISE_EASE
    beats, so starting, stopping and a change of the control are never a jolt. With the cruise at 0 the model glides
    on to the nearest whole turn and stops exactly there (0.0, 0.0): letting go brings it back upright."""
    phase, vel = state
    if cruise == 0.0 and phase == 0.0 and vel == 0.0:
        return (0.0, 0.0)
    beats = max(float(beats), 0.0)
    if cruise != 0.0:
        want = cruise / CRUISE_BEATS
    else:
        up = phase >= 0.5
        left = 1.0 - phase if up else phase
        want = (1.0 if up else -1.0) * min(CRUISE_HOME * left, 1.0 / 16.0)
    ease = 1.0 - math.exp(-beats / CRUISE_EASE)
    phase = (phase + (vel + 0.5 * (want - vel) * ease) * beats) % 1.0
    vel += (want - vel) * ease
    if cruise == 0.0 and min(phase, 1.0 - phase) < 2.0e-4 and abs(vel) < 2.0e-3:
        return (0.0, 0.0)
    return (phase, vel)


def _remembered(memory, key, value, dt):
    """`value` (a height of the ground) eased in time through `memory`: it rises in SURFACE_UP seconds and falls in
    SURFACE_DOWN, so ground that arrives or leaves at once (the model turned by a step, an edge) moves the camera over
    several frames. No memory, a first frame or a long pause: the value itself."""
    if memory is None:
        return value
    old = memory.get(key)
    if old is not None and dt is not None and 0.0 <= dt <= GLIDE_RESTART:
        value = old + (value - old) * (1.0 - math.exp(-dt / (SURFACE_UP if value > old else SURFACE_DOWN)))
    memory[key] = value
    return value


def close_view(points, turn, tilt, size, roll, aim_x, aim_y, close, graze=0.0, memory=None, dt=None, orbit=0.0):
    """Close flight: (model_view, near plane). `aim_x` / `aim_y` pick a spot of the picture (in model radii, right and
    up) to put in the middle; `close` 0..1 brings the camera from its usual place to CLOSE_CLEAR above the surface
    under that spot, found in `points` (model space) as they stand now, so the camera never goes into the model.
    `graze` 0..1 lays the view over (up to GRAZE_MAX_DEG) about that spot: the camera drops back down the picture and
    looks up it along the surface at the spot, which stays in the middle. All the way in it is then CLOSE_CLEAR
    higher than the spot (so further back from it), and it is lifted where the ground it is now over is higher
    (the view then lies over less). `orbit` (radians) carries the camera round that spot: the model is turned about
    the upright line through the spot on its surface, so the spot stays in the middle while everything else swings
    round it (and the camera stays outside whatever swings in front). The near plane comes in so that it never cuts
    the model. With all five at rest this is model_view and the usual near plane. `memory` (a dict kept by the caller
    for this camera) with `dt` (seconds since its last frame) eases the height of the ground in time as well
    (`_remembered`)."""
    mv = model_view(turn, tilt, size, roll)
    close = min(max(float(close), 0.0), 1.0)
    graze = min(max(float(graze), 0.0), 1.0)
    if close <= 0.0 and graze <= 0.0 and orbit == 0.0 and aim_x == 0.0 and aim_y == 0.0:
        return mv, 0.05
    mv = mv.copy()
    mv[0, 3], mv[1, 3] = -aim_x * size, -aim_y * size
    if close <= 0.0 and graze <= 0.0 and orbit == 0.0:
        return mv, 0.05
    x, y = float(aim_x) * size, float(aim_y) * size
    p = points @ mv[:3, :3].T if len(points) else None          # turned and scaled, still centred on the origin
    front = _surface(p, x, y, size) if p is not None else 0.0     # nothing to find: the model's middle
    off = np.zeros(3)                                             # where the model's middle has gone (orbit)
    if orbit != 0.0:
        co, so = math.cos(orbit), math.sin(orbit)
        about = np.array([[co, 0.0, so], [0.0, 1.0, 0.0], [-so, 0.0, co]])
        spot = np.array([x, y, _remembered(memory, "spot", front, dt)])
        off = spot - about @ spot
        mv[:3, :3] = about @ mv[:3, :3]
        if p is not None:
            p = p @ about.T + off
            front = _surface(p, x, y, size)                       # what is under the aim now (the spot, or what hides it)
    front = _remembered(memory, "front", front, dt)
    clear = CLOSE_CLEAR * size
    near = min(0.05, clear * 0.25)
    if graze <= 0.0:
        mv[0, 3], mv[1, 3], mv[2, 3] = off[0] - x, off[1] - y, off[2] - (DIST + (front + clear - DIST) * close)
        if orbit != 0.0 and p is not None:
            cam = (x, y, DIST + (front + clear - DIST) * close)
            near = min(near, 0.5 * math.sqrt(float(((p - cam) ** 2).sum(1).min())))
        return mv.astype(np.float32), max(near, 1.0e-3)
    a = math.radians(GRAZE_MAX_DEG) * graze
    far = DIST - front                                            # from the spot to the camera's usual place
    d = far + (clear / math.cos(a) - far) * close
    cy, cz = y - d * math.sin(a), front + d * math.cos(a)
    if p is not None:                                            # the ground the camera is over now: stay above it
        gap = _remembered(memory, "floor", _surface(p, x, cy, size), dt) + clear - cz
        k = 0.25 * clear
        cz += 0.5 * (gap + math.sqrt(gap * gap + k * k)) * min(graze * 4.0, 1.0)
        near = min(near, 0.5 * math.sqrt(float(((p - (x, cy, cz)) ** 2).sum(1).min())))
    a = math.atan2(y - cy, cz - front)                           # look at the spot from where the camera ended up
    ca, sa = math.cos(a), math.sin(a)
    lay = np.array([[1.0, 0.0, 0.0], [0.0, ca, sa], [0.0, -sa, ca]])   # the camera pitched up the picture by `a`
    mv[:3, :3] = lay @ mv[:3, :3]
    mv[:3, 3] = lay @ (off - np.array([x, cy, cz]))
    return mv.astype(np.float32), max(near, 1.0e-3)


FLY_REACH_MAX = 4.0         # `reach`: lane +-1 goes at most this many corridor half widths (x FLY_LANE) from its middle
FLY_BANK_PER_SPEED = 0.25   # radians of bank per corridor half width a second of sideways lane
FLY_LOOKAHEAD = 0.75        # seconds of flight ahead in which the way out of the corridor must be clear
FLY_ROOM_IN, FLY_ROOM_OUT = 0.5, 1.2       # seconds the camera takes to give way to a wall coming, and to go back out


def skin_gain(v, hi=4.0, neutral=1.0):
    """The `skin_gain` control as the shader takes it: 0..4, and 1 (no change) for anything that is not a number.
    `skin_floor` goes through it too, as 0..1 with 0 for no change."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return neutral
    return min(max(v, 0.0), hi) if math.isfinite(v) else neutral


def fly_room(space, section, axis, lanes, reach, at, ahead, period, state, dt):
    """How much of its way out of the corridor the fly camera may go: the share 0..1 to multiply both lanes by, so that
    it stops in open space, a cell short of the nearest wall (meshes.reachable on the model's `space`, from
    meshes.occupancy). `section` is (centre, half) from fly_section, `lanes` (lane_x, lane_y) as fly_view takes them,
    `at` where the camera is along the model from the start of its box, `ahead` how far it will fly in FLY_LOOKAHEAD
    seconds (signed), `period` the length of a repeat. Inside the corridor (the lanes at `reach` 1) it is never held
    back. The room is eased through `state` (a dict kept by the caller) so a wall coming up moves the camera aside
    over FLY_ROOM_IN seconds and it goes back out over FLY_ROOM_OUT, but it is never more than what is clear where the
    camera is now: that limit is exact, whatever the speed or the controls do."""
    reach = _reach(reach)
    lx = min(max(float(lanes[0]), -1.0), 1.0)
    ly = min(max(float(lanes[1]), -1.0), 1.0)
    if space is None or reach <= 1.0 or (lx == 0.0 and ly == 0.0):
        state.pop("room", None)
        state.pop("room_v", None)
        return 1.0
    centre, half = section
    b, fwd, right, up = _fly_frame(axis)
    he = np.abs(b) @ np.asarray(half, np.float64)
    off = b.T @ (right * lx * FLY_LANE * reach * float(np.abs(right) @ he) + up * ly * FLY_LANE * reach * float(np.abs(up) @ he))
    coord = (2, 0, 1)[axis]
    ci = [i for i in range(3) if i != coord]
    start = np.asarray(centre, np.float64)[ci]
    want = start + off[ci]
    dist = float(np.hypot(*(want - start)))
    if dist <= 0.0:
        return 1.0
    free = 1.0 / reach                                              # the corridor itself is clear: never held back in it
    now = max(_mesh.reachable(space, start, want, at, 0.0, period), free) * dist
    soon = max(_mesh.reachable(space, start, want, at, ahead, period), free) * dist
    old, vel = state.get("room"), state.get("room_v", 0.0)
    if old is not None and dt is not None and 0.0 <= dt <= GLIDE_RESTART:
        w = 3.89 / (FLY_ROOM_IN if soon < old else FLY_ROOM_OUT)       # the glide's spring: eases in and out, no overshoot
        e = old - soon
        k = (vel + w * e) * dt
        decay = math.exp(-w * dt)
        soon, vel = soon + (e + k) * decay, (vel - w * k) * decay
    else:
        vel = 0.0
    if soon >= now:                                                 # the exact limit: the wall is here
        soon, vel = now, min(vel, 0.0)
    state["room"], state["room_v"] = soon, vel
    return min(max(soon / dist, 0.0), 1.0)


def fly_glide_step(state, target, dt, glide):
    """One frame of the fly-through camera's glide. `target` is (lane_x, lane_y, look_x, look_y, roll, fov, along,
    reach) as the controls stand; `state` a dict this function keeps between frames (empty at first), `dt` the seconds
    since the last frame, `glide` 0..1 (`fly_glide`). Returns those eight eased towards the target with the close
    flight's critically damped spring (glide_step: 90 % of a change in glide x GLIDE_SECONDS, no jump, no overshoot,
    the same path at any frame rate; the roll (-1..1) and the place along (0..1) wrap and go the short way round) and,
    ninth, the bank in radians to add to the roll: into a sideways move of the lane, with its own inertia. `glide` 0
    follows at once and never banks, so the camera is then exactly the old one. A first frame, or one after
    GLIDE_RESTART seconds, starts on the target. Values that have arrived are exactly the target."""
    g = np.array([float(t) for t in target], np.float64)
    g = np.where(np.isfinite(g), g, np.array((0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 1.0))[:len(g)])     # a broken value is its rest
    glide = glide if math.isfinite(glide) else 0.0
    g[:5] = np.clip(g[:5], -1.0, 1.0)                             # and none is past its control's range
    g[5], g[6], g[7] = min(max(g[5], 0.0), 1.0), g[6] % 1.0, _reach(g[7])
    T = min(max(float(glide), 0.0), 1.0) * GLIDE_SECONDS
    if "x" not in state or len(state["x"]) != len(g) or T <= 0.0 or not 0.0 <= dt <= GLIDE_RESTART:
        state["x"], state["v"], state["bank"] = g, np.zeros(len(g)), 0.0
        return (*g.tolist(), 0.0)
    w = 3.89 / T
    x, v = state["x"], state["v"]
    e = x - g
    e[4] = (e[4] + 1.0) % 2.0 - 1.0                               # the roll: -1 and 1 are the same bank
    e[6] = (e[6] + 0.5) % 1.0 - 0.5                               # along: 0 and 1 are the same place
    k = (v + w * e) * dt
    decay = math.exp(-w * dt)
    e, v = (e + k) * decay, (v - w * k) * decay
    if np.abs(e).max() < 1.0e-5 and np.abs(v).max() < 1.0e-4:
        x, v = g, np.zeros(len(g))
    else:
        x = g + e
        x[4] = (x[4] + 1.0) % 2.0 - 1.0
        x[6] = x[6] % 1.0
    lim = math.radians(BANK_MAX_DEG)
    want = lim * math.tanh(FLY_BANK_PER_SPEED * v[0] * max(x[7], 1.0) / lim)
    bank = want + (state["bank"] - want) * math.exp(-dt / BANK_SECONDS)
    bank = 0.0 if abs(bank) < 1.0e-6 and want == 0.0 else bank
    state["x"], state["v"], state["bank"] = x, v, bank
    return (*x.tolist(), bank)


def fly_speed_step(speed, target, dt, glide):
    """The flight's speed after `dt` more seconds: eased towards `target` (the `fly_speed` control), 90 % of a change
    in glide x GLIDE_SECONDS, the same at any frame rate. `speed` None (a first frame) or `glide` 0: the target."""
    T = min(max(float(glide), 0.0), 1.0) * GLIDE_SECONDS if math.isfinite(glide) else 0.0
    target = float(target) if math.isfinite(target) else 0.0
    if speed is None or not math.isfinite(speed) or T <= 0.0 or not 0.0 <= dt <= GLIDE_RESTART:
        return target
    v = target + (float(speed) - target) * math.exp(-2.3026 * dt / T)
    return target if abs(v - target) < 1.0e-4 else v


def fly_frac(pos):
    """The position along the segment, in [0, 1): whole lengths are the same picture, so the flight loops."""
    f = float(pos) % 1.0
    return 0.0 if f >= 1.0 else f


def fly_fov(v):
    lo, hi = FLY_FOV
    return math.radians(lo + (hi - lo) * min(max(float(v), 0.0), 1.0))


def fly_plan(extent, gap, fog, tris, copies, theta=math.pi / 2.0, lateral=0.0, max_triangles=None):
    """How the segment is repeated: Plan(length of one repeat, repeats drawn, fog distance along the way, copies round the
    way, the first repeat's number k0 (0 or less), notes on what the triangle budget cut).

    The repeats are drawn at offsets (k - frac) x length for k from k0, so every whole length is the same picture. `far`
    is how far along the way (either direction) the fog has taken everything; the repeats cover it: ahead of the camera
    out to `far`, and behind it as far as rays can go backward (`theta` is the largest angle between the view and the
    way: past 90 degrees, rays go back; `lateral` is how far from the camera the model reaches across). copies x
    repeats x triangles stays within `max_triangles` (default DRAW_TRIANGLES): copies give way first, so at least three repeats are drawn where the
    model allows; with fewer than three none is spent behind the camera."""
    length = max(float(extent), 1.0e-3) * (1.0 + min(max(float(gap), 0.0), 1.0))
    half = max(float(extent), 1.0e-3) / 2.0
    tris = max(int(tris), 1)
    tri_cap = max(int(max_triangles if max_triangles is not None else DRAW_TRIANGLES), 1)
    budget = max(tri_cap // tris, 1)                              # repeats x copies that fit
    want = int(max(round(copies), 1))
    cop = min(want, max(budget // 3, 1))
    notes = []
    if cop < want:
        notes.append(f"fly: copies cut from {want} to {cop} (the model's triangles use up the {tri_cap:,} budget)")
    n_max = max(min(budget // cop, FLY_MAX_REPEATS), 1)
    over = n_max < 2                                              # too heavy even for two: draw two anyway (a blink otherwise)
    if over:
        n_max = 2
    reach = FLY_AHEAD[0] + (FLY_AHEAD[1] - FLY_AHEAD[0]) * (1.0 - min(max(float(fog), 0.0), 1.0)) ** 2
    far = reach * length
    theta = min(max(float(theta), 0.0), math.pi)

    def behind(f):
        if theta <= math.pi / 2.0:
            b = 0.0
        elif math.pi - theta < 1.0e-3:
            b = f
        else:
            b = min(f, max(float(lateral), 0.0) / math.tan(math.pi - theta))
        return max(1, int(math.ceil(b / length)))

    def ahead(f):
        return max(int(math.ceil((f - half) / length)), 0) + 2

    nb = behind(far) if n_max >= 3 else 0
    na = ahead(far)
    if nb + na > n_max:                                           # the budget (or 64) is short: see less far
        nb = min(nb, n_max // 3) if n_max >= 3 else 0             # at most a third behind the camera
        na = n_max - nb
        shorter = max((na - 2) * length + half, 0.5 * length)
        if shorter < far:
            why = (f"the {FLY_MAX_REPEATS}-repeat cap" if budget // cop >= FLY_MAX_REPEATS
                   else f"only {n_max} repeats fit the triangle budget")
            notes.append(f"fly: sight cut to {shorter / length:.1f} lengths ({why})")
        far = min(far, shorter)
    n = nb + na
    if over:
        notes.append(f"fly: over the triangle budget: the model is too heavy for {tri_cap:,}, two repeats are drawn anyway")
    elif n_max < 3:
        notes.append(f"fly: only {n_max} repeats of the model fit the triangle budget")
    return Plan(length, n, far, cop, -nb, tuple(notes))


def fly_near(clear, cos_delta, length, radius=0.0, section=None):
    """The near plane: a hundredth of a length, brought down so that the nearest wall (`clear` away from the camera)
    is never cut: a wall point seen at the edge of the view, at angle delta from its axis, has depth of at least
    clear x cos(delta). It is never smaller than a floor (a thousandth of the segment or of the section, but 1e-4 of the
    model's `radius` at least), or a flat model would z-fight: a wall closer than that is cut instead."""
    cap = 0.01 * float(length)
    small = min(1.0e-3 * float(length), 1.0e-3 * float(section)) if section else 1.0e-3 * float(length)
    floor = min(max(1.0e-4 * float(radius), small, 1.0e-6), cap)
    return max(min(0.25 * float(clear) * float(cos_delta), cap), floor)


def fly_basis(axis):
    """The turn (3 x 3, det +1) from the model's axes to the travel frame, where the way it flies is +Y."""
    if axis == 0:                            # Z: x' = x, y' = z, z' = -y
        return np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], np.float64)
    if axis == 1:                            # X: x' = y, y' = x, z' = -z
        return np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], np.float64)
    return np.eye(3)                         # Y: up a shaft


def _turn(kind, a):
    c, s = math.cos(a), math.sin(a)
    if kind == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if kind == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _fly_frame(axis):
    b = fly_basis(axis)
    up = b @ np.array([0.0, 1.0, 0.0] if axis != 2 else [0.0, 0.0, 1.0])
    fwd = np.array([0.0, 1.0, 0.0])
    right = np.cross(fwd, up)
    return b, fwd, right, up


def fly_section(lo, hi, corridor, coord):
    """(middle, half size) in the model's own axes of the section the camera moves across: the open corridor when there
    is one (`corridor` from meshes.find_corridor, corners on the two axes other than `coord`), else the model's box."""
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    centre, half = (lo + hi) / 2.0, (hi - lo) / 2.0
    if corridor is not None:
        ci = [i for i in range(3) if i != coord]
        (a0, b0), (a1, b1) = corridor
        centre[ci[0]], centre[ci[1]] = (a0 + a1) / 2.0, (b0 + b1) / 2.0
        half[ci[0]], half[ci[1]] = (a1 - a0) / 2.0, (b1 - b0) / 2.0
    return centre, half


def _reach(reach):
    reach = float(reach)
    return min(max(reach, 1.0), FLY_REACH_MAX) if math.isfinite(reach) else 1.0


def fly_clear(axis, centre, half, lane_x, lane_y, reach=1.0):
    """How far the camera is from the nearest edge of the section it moves across; 0 once `reach` has taken it out of
    that section (nothing is known to be clear there)."""
    b, fwd, right, up = _fly_frame(axis)
    he = np.abs(b) @ np.asarray(half, np.float64)
    hr, hu = float(np.abs(right) @ he), float(np.abs(up) @ he)
    lx = min(abs(float(lane_x)), 1.0) * FLY_LANE * _reach(reach)
    ly = min(abs(float(lane_y)), 1.0) * FLY_LANE * _reach(reach)
    return max(min(hr * (1.0 - lx), hu * (1.0 - ly)), 0.0)


def fly_view(axis, centre, half, lane_x, lane_y, look_x, look_y, roll, reach=1.0):
    """The view matrix (4 x 4) of the camera inside the model, in the travel frame (+Y is the way it flies).
    `centre` and `half` (model axes) are the middle and half size of the section the camera moves across (see
    fly_section); lane_x / lane_y (-1..1) put the camera across it, 0.9 of the half size at +-1; look_x / look_y steer
    (60 degrees at 1) and roll (-1..1) banks half a turn either way. `reach` (1..FLY_REACH_MAX) multiplies how far the
    lane goes: past 1 the camera leaves the section (into a side chamber, or through a wall where there is none)."""
    b, fwd, right, up = _fly_frame(axis)
    he = np.abs(b) @ np.asarray(half, np.float64)                  # half size of the section in the travel frame
    mid = b @ np.asarray(centre, np.float64)
    mid[1] = 0.0                                                   # the camera stays at the start of the way
    base = np.array([right, up, -fwd])
    lx = min(max(float(lane_x), -1.0), 1.0) * FLY_LANE * _reach(reach)
    ly = min(max(float(lane_y), -1.0), 1.0) * FLY_LANE * _reach(reach)
    pos = mid + right * lx * float(np.abs(right) @ he) + up * ly * float(np.abs(up) @ he)
    rot = (_turn("z", float(roll) * math.pi) @ _turn("x", -float(look_y) * FLY_YAW)
           @ _turn("y", float(look_x) * FLY_YAW) @ base)
    m = np.eye(4)
    m[:3, :3] = rot
    m[:3, 3] = -rot @ pos
    return m.astype(np.float32)


class Models:
    def __init__(self, ctx, created, models_dir=None, clock=time.monotonic, sample_glsl=None,
                 max_triangles=None, decimate_models=False, single_pass=False,
                 draw_triangles=None, corridor_enabled=True):
        self.ctx, self.created, self.models_dir, self._clock = ctx, created, models_dir, clock
        self.max_triangles = int(max_triangles) if max_triangles is not None else None
        self.decimate_models = bool(decimate_models)
        self.single_pass = bool(single_pass)
        self.draw_triangles = max(int(draw_triangles), 1) if draw_triangles is not None else None
        self.corridor_enabled = bool(corridor_enabled)
        self._sample = sample_glsl if isinstance(sample_glsl, str) and "stage_sample" in sample_glsl else FALLBACK_SAMPLE
        self._cams = {}                          # (clip id, cell) -> the close-flight camera's glide and ground memory
        self._aprog = None                       # the see-through shells
        self._sprog = None                       # a scene's crossing glow: each member's distance
        self._fx = None                          # name -> (program, vertex array) of the full-frame passes
        self._extra = {}                         # size -> dict(aura=(tex, fbo), bloom=[(tex, fbo, size)])
        self._gpu = OrderedDict()                # clip id -> dict(state, mtime, vbo, vao, n, error, t_check, t_fail, fut)
        self._tgts = OrderedDict()               # size -> (size, surf tex, geo tex, depth, fbo): output and preview
        self._prog = None
        self._pool = None
        self._anch = {}                          # model name -> dict(mtime, t_check, data, fut): its anchors file (stage.anchors)
        self._aligned = {}                       # (a, b) -> (the two anchor sets it was solved from, the alignment)
        self._cpool = None                       # the corridor searches (one at a time, apart from the loads)
        self._lock = threading.Lock()
        self.issues = OrderedDict()              # clip id -> reason it cannot be drawn
        self.notes = {}                          # (clip id, cell) -> what the fly-through had to cut (listed with the issues)
        self.morphs = _morphs.Morphs(ctx, created, self, self._sample)     # 3D morphs: nothing is made until one is drawn
        self.percepts = _percepts.Percepts(ctx, created)                   # perception morphs: likewise
        self._last_view = None

    # ---------------------------------------------------------------- loading
    def _compile(self, name, vertex, fragment):
        try:
            prog = self.ctx.program(vertex_shader=vertex, fragment_shader=fragment)
        except moderngl.Error as e:
            raise RuntimeError(f"stage.render: shader {name!r} failed to compile:\n{e}") from None
        self.created["program"] += 1
        return prog

    def _program(self):
        if self._prog is None:
            self._prog = self._compile("model", _sh.MODEL_VERTEX, _sh.model_fragment(self._sample))
            self._aprog = self._compile("model_aura", _sh.MODEL_VERTEX, _sh.MODEL_AURA_FRAGMENT)
            self._sprog = self._compile("model_seam_depth", _sh.MODEL_VERTEX, _sh.MODEL_SEAM_DEPTH_FRAGMENT)   # with the rest:
            # a scene's crossing glow switched on mid-show compiles nothing
            u = self._prog.get("skin_tex", None)
            if u is not None:
                u.value = SKIN_UNIT
            u = self._prog.get("tex_pic", None)
            if u is not None:
                u.value = TEX_UNIT
        return self._prog

    def _passes(self):
        if self._fx is None:
            self._fx = {}
            for name, src in _sh.model_passes().items():
                prog = self._compile("model_" + name, _sh.VERTEX, src)
                for uname, unit in (("src", 0), ("clip", 2), ("aux3", 3), ("aux4", 4), ("seam0", 0), ("seam1", 1),
                                    ("seam2", 2), ("seam3", 3)):
                    u = prog.get(uname, None)
                    if u is not None:
                        u.value = unit
                self._fx[name] = (prog, self.ctx.vertex_array(prog, []))
                self.created["program"] += 1
        return self._fx

    def _vao(self, prog, vbo, faces=None):
        """A vertex array over the one buffer for a program that may not read every attribute."""
        fmt, names = [], []
        for f, name in _ATTRS:
            if prog.get(name, None) is not None:
                fmt.append(f)
                names.append(name)
            else:
                fmt.append("%dx" % (int(f[0]) * 4))
        more = [(faces, "3f", "in_face")] if faces is not None and prog.get("in_face", None) is not None else []
        return self.ctx.vertex_array(prog, [(vbo, " ".join(fmt), *names)] + more)

    def _mtime(self, path):
        try:
            return path.stat().st_mtime_ns
        except OSError:
            return None

    def _submit(self, e, path):
        if self._pool is None:
            self._pool = ThreadPoolExecutor(1, thread_name_prefix="stage-models")
        if self.max_triangles is not None:
            e["fut"] = self._pool.submit(_mesh.load_glb, path, max_triangles=self.max_triangles, decimate=self.decimate_models)
        else:
            e["fut"] = self._pool.submit(_mesh.load_glb, path)

    def anchors(self, cid):
        """The anchors of a model (stage.anchors.load's dict) or None: none placed, not read yet, or not valid. The
        file is looked at every RECHECK_S and read on the loader thread, never here."""
        name = _mesh.model_name(cid)
        if name is None or self.models_dir is None:
            return None
        e = self._anch.get(name)
        if e is None:
            e = self._anch[name] = dict(mtime=None, t_check=-math.inf, data=None, fut=None)
        if e["fut"] is not None and e["fut"].done():
            try:
                e["data"] = e["fut"].result()
            except Exception:                    # a file that cannot be read lines nothing up
                e["data"] = None
            e["fut"] = None
        now = self._clock()
        if e["fut"] is None and now - e["t_check"] >= RECHECK_S:
            e["t_check"] = now
            mt = self._mtime(_an.path_of(self.models_dir, name))
            if mt != e["mtime"]:
                e["mtime"] = mt
                if mt is None:
                    e["data"] = None
                else:
                    if self._pool is None:
                        self._pool = ThreadPoolExecutor(1, thread_name_prefix="stage-models")
                    e["fut"] = self._pool.submit(_an.load, self.models_dir, name)
        return e["data"]

    def _align(self, morph, vals, t):
        """For a change from morph["a"] to morph["b"] at `t`: (the alignment, the outgoing model's matrix, the incoming
        model's, the anchors' middle, how far to centre it) when `morph_anchor` is on and both models have anchors
        of the same names; else None (each model is drawn in its own pose, as without anchors)."""
        if vals.get("morph_anchor", 1.0) < 0.5:
            return None
        a, b = morph.get("a"), morph.get("b")
        pa, pb = self.anchors(a), self.anchors(b)
        if pa is None or pb is None or a == b or pa["names"] != pb["names"]:
            return None
        got = self._aligned.get((a, b))
        if got is None or got[0] is not pa or got[1] is not pb:
            if len(self._aligned) > 64:
                self._aligned.clear()
            try:
                gl = _an.Glide(_an.align(pb["points"], pa["points"]), pb["points"])
            except _an.AnchorError:
                gl = None
            got = self._aligned[(a, b)] = (pa, pb, gl)
        gl = got[2]
        if gl is None:
            return None
        ta, tb, mid = gl.at(t)
        return gl.al, ta, tb, mid, ANCHOR_CENTRE * _morph_plan.bump(t)

    def _entry(self, cid):
        """The GPU entry for a model id once it is ready to draw, else None (loading, missing or broken)."""
        now = self._clock()
        path = _mesh.path_of(self.models_dir, cid)
        if path is None:
            self.issues[cid] = "no models folder" if self.models_dir is None else "not a model name"
            return None
        e = self._gpu.get(cid)
        if e is None:
            e = self._gpu[cid] = dict(state="new", mtime=None, vbo=None, vao=None, n=0, t_check=-math.inf,
                                      fut=None)
        self._gpu.move_to_end(cid)
        e["t_used"] = now
        self._evict(now)
        fut = e["fut"]
        if fut is not None:
            if not fut.done():
                return self._ready(e)
            e["fut"] = None
            try:
                mesh = fut.result()
            except Exception as ex:          # ModelError, or anything else a broken file provokes
                e["state"] = "failed"
                self.issues[cid] = str(ex)[:300]
                return self._ready(e)
            self._upload(e, mesh)
            self.issues.pop(cid, None)
            return self._ready(e)
        if now - e["t_check"] >= RECHECK_S:          # the first visit checks at once (t_check starts at -inf)
            e["t_check"] = now
            mt = self._mtime(path)
            if mt is None:
                self.issues[cid] = f"no file {path.name} in the models folder"
            elif mt != e["mtime"]:               # new, or written again (a broken file is only read again once changed)
                e["mtime"] = mt
                self._submit(e, path)
        return self._ready(e)

    @staticmethod
    def _ready(e):
        return e if e["vao"] is not None else None

    def _upload(self, e, mesh):
        pos = np.asarray(mesh.positions, np.float32)
        ctr = np.repeat(pos.reshape(-1, 3, 3).mean(1), 3, axis=0)       # each vertex carries its triangle's middle
        uvs = getattr(mesh, "uvs", None)
        e["has_uv"] = uvs is not None and len(uvs) == len(pos)
        uv = np.asarray(uvs, np.float32) if e["has_uv"] else np.zeros((len(pos), 2), np.float32)
        glows = getattr(mesh, "glows", None)
        glow = np.asarray(glows, np.float32) if glows is not None and len(glows) == len(pos) else np.zeros((len(pos), 3), np.float32)
        pic = getattr(mesh, "texture", None)
        pic = pic if pic is not None and pic.ndim == 3 and pic.shape[2] == 3 and e["has_uv"] else None
        tx = np.ones((len(pos), 1), np.float32) if pic is not None else np.zeros((len(pos), 1), np.float32)
        on = getattr(mesh, "tex_on", None)
        if pic is not None and on is not None and len(on) == len(pos):
            tx = np.asarray(on, np.float32).reshape(-1, 1)
        data = np.hstack([pos, mesh.normals, mesh.colors, ctr, uv, glow, tx]).astype(np.float32)
        self._stop_search(e)                                              # a reload: the old searches are about the old file
        e["pos"], e["corr"], e["cancel"] = pos, {}, threading.Event()    # the corridors are found when first flown
        e["probe"] = pos[:: max(len(pos) // PROBE_POINTS, 1)].copy()      # for close flight
        self._drop_gpu(e)
        prog = self._program()
        notes = tuple(getattr(mesh, "notes", ()) or ())
        if pic is not None:
            try:
                e["tex"], e["tex_bytes"] = self._picture(pic)
            except Exception as ex:                                       # out of graphics memory: the model draws flat
                notes += (f"texture ignored: the graphics card could not take it ({type(ex).__name__})",)
        e["notes"] = notes
        e["vbo"] = self.ctx.buffer(data.tobytes())
        e["buf_bytes"] = data.nbytes
        e["vao"] = self._vao(prog, e["vbo"])
        e["vao_aura"] = self._vao(self._aprog, e["vbo"])
        e["n"] = len(data)
        e["lo"], e["hi"] = pos.min(0).astype(np.float64), pos.max(0).astype(np.float64)    # its box, for the fly-through
        e["state"] = "ready"
        self.created["model_buffers"] += 3

    def _picture(self, pic):
        """The model's picture as a GL texture (mipmapped, repeating) and the bytes it takes with its mip levels."""
        h, w = pic.shape[:2]
        tex = self.ctx.texture((w, h), 3, np.ascontiguousarray(pic).tobytes(), alignment=1)
        try:
            tex.build_mipmaps()
        except Exception:
            tex.release()
            raise
        tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        tex.repeat_x = tex.repeat_y = True
        try:
            tex.anisotropy = 8.0
        except Exception:                                                # not every driver has it
            pass
        nbytes, a, b = 0, w, h
        while True:
            nbytes += a * b * 3
            if a == 1 and b == 1:
                break
            a, b = max(a // 2, 1), max(b // 2, 1)
        self.created["model_textures"] += 1
        return tex, nbytes

    @staticmethod
    def _stop_search(e):
        if e.get("cancel") is not None:
            e["cancel"].set()
        for fut in (e.get("corr") or {}).values():           # the corridors and the open space
            fut.cancel()

    def _corridor(self, e, coord):
        """(corridor, state) for flying along model axis `coord`: the open corridor from meshes.find_corridor (found in the
        background the first time it is flown, never while an orbit model is drawn), state "ready", "pending" (the box is
        used meanwhile), "none" (nothing is clear) or "failed" (too slow, or it broke)."""
        if not self.corridor_enabled:
            return None, "none"
        fut = e["corr"].get(coord)
        if fut is None:
            if self._cpool is None:
                self._cpool = ThreadPoolExecutor(1, thread_name_prefix="stage-corridor")
            cancel = e["cancel"]
            fut = e["corr"][coord] = self._cpool.submit(_mesh.find_corridor, e["pos"], coord, cancel=cancel)
        if not fut.done():
            return None, "pending"
        if fut.cancelled():
            return None, "pending"
        try:
            c = fut.result()
        except Exception:                                  # CorridorGaveUp, or anything else: the box does
            return None, "failed"
        return c, ("ready" if c is not None else "none")

    def _space(self, e, coord):
        """The model's open space for flying along `coord` (meshes.occupancy), or None while it is being found (in the
        background, the first time `reach` takes a camera out of the corridor) or when it could not be."""
        key = ("space", coord)
        fut = e["corr"].get(key)
        if fut is None:
            if self._cpool is None:
                self._cpool = ThreadPoolExecutor(1, thread_name_prefix="stage-corridor")
            fut = e["corr"][key] = self._cpool.submit(_mesh.occupancy, e["pos"], coord, cancel=e["cancel"])
        if not fut.done() or fut.cancelled():
            return None
        try:
            return fut.result()
        except Exception:                                  # CorridorGaveUp, or anything else: no limit is known
            return None

    def _drop_gpu(self, e):
        e["faces"] = None
        for k in ("vao", "vao_aura", "vao_seam", "vbo", "vbo_face", "tex"):
            if e.get(k) is not None:
                e[k].release()
                e[k] = None
        e["tex_bytes"] = 0

    def _evict(self, now):
        """Let go of the models used longest ago beyond KEEP or GPU_BUDGET, but never one drawn in the last second: a
        show that needs more than that at once keeps them all rather than reloading one every frame."""
        while ((len(self._gpu) > KEEP or self._gpu_bytes() > GPU_BUDGET)
               and now - next(iter(self._gpu.values())).get("t_used", -math.inf) > 1.0):
            cid, e = self._gpu.popitem(last=False)
            self._drop_gpu(e)
            self._stop_search(e)
            for k in [k for k in self.notes if k[0] == cid]:
                del self.notes[k]
            if e.get("fut") is not None:
                e["fut"].cancel()

    # ---------------------------------------------------------------- drawing
    def _target(self, size):
        t = self._tgts.get(size)
        if t is not None:
            self._tgts.move_to_end(size)
            return t
        while len(self._tgts) >= TARGETS:
            old = self._tgts.popitem(last=False)
            self._release_target(old[1])
            self._release_extra(old[0])
        surf = self.ctx.texture(size, 4, dtype="f1")
        geo = self.ctx.texture(size, 4, dtype="f2")
        surf.filter = (moderngl.LINEAR, moderngl.LINEAR)
        geo.filter = (moderngl.NEAREST, moderngl.NEAREST)
        for t in (surf, geo):
            t.repeat_x = t.repeat_y = False
        depth = self.ctx.depth_renderbuffer(size)
        fbo = self.ctx.framebuffer([surf, geo], depth)
        t = self._tgts[size] = (size, surf, geo, depth, fbo)
        self.created["model_target"] += 4
        return t

    def _aura_target(self, size):
        x = self._extra.setdefault(size, {})
        if "aura" not in x:
            tex = self.ctx.texture(size, 4, dtype="f2")           # the shells add up past 1 (MODEL_LOOK levels it off)
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            tex.repeat_x = tex.repeat_y = False
            x["aura"] = (tex, self.ctx.framebuffer([tex]))
            self.created["model_target"] += 2
        return x["aura"]

    def _bloom_targets(self, size):
        """[(texture, framebuffer, size)]: the light at half size, then BLOOM_LEVELS halvings of it."""
        x = self._extra.setdefault(size, {})
        if "bloom" not in x:
            chain, (w, h) = [], size
            for _ in range(BLOOM_LEVELS + 1):
                w, h = max(w // 2, 1), max(h // 2, 1)
                tex = self.ctx.texture((w, h), 4, dtype="f2")
                tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
                tex.repeat_x = tex.repeat_y = False
                chain.append((tex, self.ctx.framebuffer([tex]), (w, h)))
            x["bloom"] = chain
            self.created["model_target"] += 2 * len(chain)
        return x["bloom"]

    @staticmethod
    def _uniforms(prog, vals, names, prefix="u_"):
        for k in names:
            u = prog.get(prefix + k, None)
            if u is not None:
                u.value = float(vals.get(k, 0.0))

    @staticmethod
    def _uni(prog, name, value):
        u = prog.get(name, None)
        if u is not None:
            u.value = value

    def _shape(self, prog, vals, mv, proj, beat, copies, shell0):
        prog["mv"].write(mv)
        prog["proj"].write(proj)
        self._uniforms(prog, vals, _SHAPE)
        self._uniforms(prog, vals, ("hue", "saturation", "rainbow", "own_colors"))
        self._uni(prog, "mbeat", float(beat))
        self._uni(prog, "copies", int(copies))
        self._uni(prog, "shell0", int(shell0))

    def _camera(self, cid, cell, vals, now=None):
        """The close-flight camera of one cell this frame: (aim_x, aim_y, close, graze, bank, orbit, memory, dt), eased in time
        by `glide` (glide_step). Each cell has its own; a cell whose flight controls have always been at rest costs
        nothing and gets exact zeros."""
        target = (vals.get("aim_x", 0.0), vals.get("aim_y", 0.0), vals.get("close", 0.0), vals.get("graze", 0.0),
                  vals.get("orbit", 0.0))
        key = (cid, cell)
        st = self._cams.get(key)
        if st is None:
            if not any(target):
                return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, None, None
            if len(self._cams) >= 256:                                   # cells come and go: never grow without end
                del self._cams[min(self._cams, key=lambda k: self._cams[k]["t"] or 0.0)]      # the one not drawn longest
            st = self._cams[key] = dict(glide={}, mem={}, t=None)
        now = self._clock() if now is None else now
        dt = GLIDE_RESTART + 1.0 if st["t"] is None else now - st["t"]
        st["t"] = now
        ax, ay, close, graze, bank, orbit = glide_step(st["glide"], target, dt, vals.get("glide", 0.0))
        if not (ax or ay or close or graze or bank or orbit):
            st["mem"].clear()
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, None, None
        return ax, ay, close, graze, bank, orbit, st["mem"], dt

    def _note(self, cid, cell, text):
        key = (cid, cell)
        if text not in self.notes.get(key, ()):
            self.notes[key] = self.notes.get(key, ()) + (text,)

    def draw(self, cid, vals, turn, wobble_angle, size, beat=0.0, skin=None, fly_pos=0.0, cell=None, scene=None, cruise=0.0,
             morph=None, warm=None, pose=None, xform=None, wrap=None):
        """Draw a model into the model pictures (size w x h). Returns Pics (surface, geometry, and the see-through
        shells and the bloom or None for each), or None while the model is not ready (nothing to draw yet, or it cannot
        be read: see `issues`). `beat` is the clip's own beat count (for the ripple and the shells). `skin` is None or
        dict(handle, frame, fmt, alpha, shift): a clip to wrap onto the surface (alpha 0 opaque, 1 straight,
        2 premultiplied; shift is the scroll so far, in pictures). With `fly` on (vals) the camera is inside the model
        and flies along it: `fly_pos` is how far (in lengths, only its fraction counts), `turn` the barrel roll and
        `wobble_angle` sways the lane; see `fly_plan` and `fly_view`. `scene` (see scene_parse) draws several models
        into the one picture with a shared depth buffer instead (`_draw_scene`). `morph` (dict(a, b, t, bump, mode, ...),
        see morphs.uniforms) draws model `a` re-forming into model `b` from their distance fields instead (`_draw_morph`;
        it wins over a scene and a fly-through); until both fields are ready the nearer of the two models is drawn as
        triangles. `warm` lists models whose fields and triangles should be made ready in the background.

        `pose` (see pose_parse: a calibrated {p, size}) stands the camera at the projector (`pose_view`): the model is
        drawn where the real object is, whatever the target's resolution. The camera's own controls (the spin, `tilt`,
        `wobble`, `size`, `turn`, `roll`, close flight, the cruise) and `spread` then do nothing, and Pics.pose is set.
        A fly-through and a scene do not use it, and a pose the model cannot be drawn with falls back to the plain
        draw: each says so in `notes` (listed with the issues). A morph does not use it either (it is drawn from
        the clip's own camera: DESIGN.md "After review").

        `wrap` (see stage.faces: face number -> what it shows) is used with `mapping` 4. A model's faces are read on the worker the
        first time they are needed; until then it is drawn without them (the box mapping).

        `xform` (a 4 x 4 matrix, the anchors' middle, how far to centre it: see `anchored_view`) draws the model moved
        into the frame an anchor-aligned change shares (`_draw_percept`; the plain camera only).

        `warm` models' triangles are loaded one at a time and only until they take WARM_BUDGET."""
        if warm:
            self.morphs.warm(warm)
            held = 0                             # and their triangles: a transition ends on them, and loading a big
            for m in warm:                       # scan in the middle of a morph froze the picture (DESIGN.md). In the
                if isinstance(m, str) and m != cid:      # list's order, until those kept ready take WARM_BUDGET.
                    if held >= WARM_BUDGET and m not in self._gpu:
                        continue
                    self._entry(m)
                    e = self._gpu.get(m) or {}
                    held += e.get("buf_bytes", 0) + e.get("tex_bytes", 0)
                    if e.get("state") not in ("ready", "failed"):
                        break                    # its size is not known yet: one at a time, so the budget holds
        if morph is not None:
            pics = self._draw_morph(cid, morph, vals, turn, wobble_angle, size, beat, skin, cell, cruise)
            if pics is not None:
                return pics
            near, far_ = (morph["a"], morph["b"]) if morph.get("t", 0.0) < 0.5 else (morph["b"], morph["a"])
            cid, scene = (near if self._entry(near) is not None or self._entry(far_) is None else far_), None   # never blank while one loads
        pp = pose_parse(pose) if pose is not None else None
        sc = scene_parse(scene) if scene is not None else None
        if sc is not None:
            pics = self._draw_scene(cid, sc, vals, turn, wobble_angle, size, beat, skin, cell)
            if pp is not None:
                self._note(cid, cell, POSE_IN_SCENE)
            return pics
        e = self._entry(cid)
        if e is None:
            return None
        pv = pose_view(pp[0], pp[1], e["probe"]) if pp is not None and vals.get("fly", 0.0) < 0.5 else None
        if pv is None:                                       # there is no real object to stay inside of
            vals = dict(vals, inset=0.0)
        self._last_view = None                               # set below when the plain camera is used (see _draw_percept)
        dist = None
        _, surf, geo, _, fbo = self._target(size)
        prog = self._program()
        tris = max(e["n"] // 3, 1)
        flying = vals.get("fly", 0.0) >= 0.5
        info = None
        if flying:
            plan, info, mv, proj, instances = self._fly(cid, cell, e, vals, wobble_angle, size, fly_pos, tris)
            copies = plan.copies
        elif pv is not None:
            vals = dict(vals, size=1.0, spread=0.0)                    # the model is the object: its own size, in its place
            mv = pv[0].astype(np.float32).T.tobytes()
            proj = pv[1].astype(np.float32).T.tobytes()
            dist = float(-pv[0][2, 3])
            tri_cap = self.draw_triangles if self.draw_triangles is not None else DRAW_TRIANGLES
            copies = int(min(max(round(vals.get("copies", 1)), 1), max(tri_cap // tris, 1)))
            instances = copies
        else:
            tilt = vals.get("tilt", 0.0) * TILT_MAX + wobble_angle
            heading = turn + vals.get("turn", 0.0) * math.pi          # the spin (integrated by the caller) plus the set heading
            tilt += 2.0 * math.pi * cruise                             # the cruise pitches the model on under the camera
            ax, ay, close, graze, bank, orbit, mem, dt = self._camera(cid, cell, vals)
            view, near = close_view(e["probe"], heading, tilt, vals.get("size", 1.0), vals.get("roll", 0.0) * math.pi + bank,
                                    ax, ay, close, graze, mem, dt, orbit * math.pi)
            if xform is not None:
                view = anchored_view(view, *xform)
            mv = view.T.tobytes()
            proj = perspective(size[0] / float(size[1]), near=near).T.tobytes()
            tri_cap = self.draw_triangles if self.draw_triangles is not None else DRAW_TRIANGLES
            copies = int(min(max(round(vals.get("copies", 1)), 1), max(tri_cap // tris, 1)))
            instances = copies
            self._last_view = view
        if not flying:
            self.notes.pop((cid, cell), None)
        if pp is not None and pv is None:
            self._note(cid, cell, POSE_IN_FLY if flying else POSE_BEHIND)
        self._uni(prog, "fly", 1 if flying else 0)
        self._shape(prog, vals, mv, proj, beat, copies, -1)
        self._uni(prog, "phase", 0.0)
        amt = float(vals.get("skin", 0.0)) if skin is not None else 0.0
        self._uni(prog, "skin_amt", amt)
        if amt > 0.0:
            mp = int(round(vals.get("mapping", 0)))
            self._uni(prog, "skin_map", 0 if mp > 3 or (mp == 3 and not e.get("has_uv")) else mp)
            self._uni(prog, "skin_frame", float(skin["frame"]))
            self._uni(prog, "skin_fmt", int(skin["fmt"]))
            self._uni(prog, "skin_alpha", int(skin["alpha"]))
            self._uni(prog, "skin_shift", float(skin["shift"]))
            self._uni(prog, "u_skin_scale", float(vals.get("skin_scale", 1.0)))
            self._uni(prog, "u_skin_gain", skin_gain(vals.get("skin_gain", 1.0)))
            self._uni(prog, "u_skin_floor", skin_gain(vals.get("skin_floor", 0.0), 1.0, 0.0))
            skin["handle"].bind(SKIN_UNIT)
        self._on_faces(cid, cell, e, vals, beat, skin if amt > 0.0 else None, wrap, DIST if dist is None else dist)
        tex = e.get("tex")
        self._uni(prog, "has_tex", 1 if tex is not None else 0)
        if tex is not None:
            tex.use(TEX_UNIT)
        fbo.use()
        fbo.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
        ctx = self.ctx
        ctx.enable(moderngl.DEPTH_TEST)
        try:
            e["vao"].render(moderngl.TRIANGLES, vertices=e["n"], instances=instances)
        finally:
            ctx.disable(moderngl.DEPTH_TEST)
        self._faces_rest()
        aura = None if (flying or self.single_pass) else self._aura(e, vals, mv, proj, beat, copies, size)    # no shells in a fly-through or single-pass Lean
        bloom = None if self.single_pass else (self._bloom(vals, beat, size, surf, geo, aura, info, dist, None if pv is None else (size[0] / pp[1][0], size[1] / pp[1][1])) if vals.get("glow", 0.0) > 0.0 else None)
        return Pics(surf, geo, aura, bloom, info, dist)

    def _faces_of(self, cid, e):
        """The model's faces (stage.faces.read) once they are on the card, or None while they are being read."""
        got = e.get("faces")
        if got is None:
            path = _mesh.path_of(self.models_dir, cid)
            job = lambda: _faces.read(_mesh.load_glb(path), _mesh.glb_extras(path))      # noqa: E731
            got = e["faces"] = self._pool.submit(job)
        if isinstance(got, dict):
            return got
        if not got.done():
            return None
        try:
            f = got.result()
            if len(f["uv"]) != e["n"]:
                raise ValueError("the drawn model has other triangles")
            data = np.hstack([f["uv"], np.repeat(f["ids"], 3)[:, None]]).astype(np.float32)
            e["vbo_face"] = self.ctx.buffer(data.tobytes())
            old, e["vao"] = e["vao"], self._vao(self._program(), e["vbo"], e["vbo_face"])
            old.release()
            e["faces"] = dict(faces=f["faces"])
        except Exception as ex:                             # it is drawn as a whole
            e["faces"] = dict(faces=None, why=f"faces: they could not be told apart ({ex})"[:160])
        return e["faces"]

    def _on_faces(self, cid, cell, e, vals, beat, skin, wrap, dist):
        """The uniforms of what knows the model's faces and its real place: all at rest unless their controls are up."""
        prog = self._prog
        self._uniforms(prog, vals, ("unlit", "even_light", "sweep", "face_beat"))
        self._uni(prog, "far_mid", float(dist))
        self._uni(prog, "sweep_at", _faces.sweep_place(beat))
        mapped = int(round(vals.get("mapping", 0))) == 4
        got = self._faces_of(cid, e) if mapped or vals.get("face_beat", 0.0) > 0.0 else None
        faces = (got or {}).get("faces")
        if got is not None and faces is None:
            self._note(cid, cell, got["why"])
        self._uni(prog, "beat_now", _faces.beat_face(beat, len(faces)) if faces else (0.0, 1.0))
        self._uni(prog, "faces_on", 1 if mapped and faces else 0)
        if mapped and faces:
            h = (skin or {}).get("handle")
            aspect = h.width / float(h.height) if h is not None and getattr(h, "height", 0) else 16.0 / 9.0
            for name, a in zip(("face_a", "face_b", "face_c"), _faces.uniforms(faces, wrap, aspect)):
                u = prog.get(name, None)
                if u is not None:
                    u.write(a.tobytes())

    def _faces_rest(self):
        """The other draws that share the program (a scene) know nothing of faces."""
        for k in ("u_unlit", "u_even_light", "u_sweep", "u_face_beat"):
            self._uni(self._prog, k, 0.0)
        self._uni(self._prog, "faces_on", 0)

    def _draw_morph(self, cid, morph, vals, turn, wobble_angle, size, beat, skin, cell, cruise):
        """Model `a` re-forming into model `b` (stage/render/morphs.py), seen as the object is (heading, tilt, roll, size,
        close flight), with the view moved in by `morph_dive`. None while either field is still being made. The models
        named in `mesh` are kept loaded as triangles too (the clip a transition ends on)."""
        mode = morph.get("mode")
        mode = int(round(vals.get("morph_mode", 0))) if mode is None else int(mode)
        if _morph_plan.is_percept(mode):
            return self._draw_percept(cid, dict(morph, mode=mode), vals, turn, wobble_angle, size, beat, skin, cell, cruise)
        fa, fb = self.morphs.field(morph["a"]), self.morphs.field(morph["b"])
        for m in morph.get("mesh") or ():
            self._entry(m)
        if fa is None or fb is None:
            return None
        tilt = vals.get("tilt", 0.0) * TILT_MAX + wobble_angle + 2.0 * math.pi * cruise
        heading = turn + vals.get("turn", 0.0) * math.pi
        ax, ay, close, graze, bank, orbit, mem, dt = self._camera(cid, cell, vals)
        e = self._gpu.get(cid)
        probe = e.get("probe") if e is not None and e.get("probe") is not None else np.zeros((0, 3), np.float32)
        size_val = vals.get("size", 1.0)
        view, _ = close_view(probe, heading, tilt, size_val, vals.get("roll", 0.0) * math.pi + bank, ax, ay, close, graze,
                             mem, dt, orbit * math.pi)
        view = _morphs.dive(view, vals, morph.get("bump", 0.0), size_val)
        al = self._align(morph, vals, morph.get("t", 0.0))
        if al is not None:                                  # the fields are marched in the outgoing model's space
            view = anchored_view(view, al[1], al[3], al[4])
            morph = dict(morph, al=al[0])
        self.notes.pop((cid, cell), None)
        surf, geo, aura = self.morphs.render(fa, fb, morph, vals, view, size, skin if vals.get("skin", 0.0) > 0.0 else None)
        bloom = None if self.single_pass else (self._bloom(vals, beat, size, surf, geo, aura, None) if vals.get("glow", 0.0) > 0.0 else None)
        return Pics(surf, geo, aura, bloom, None)

    def _draw_percept(self, cid, morph, vals, turn, wobble_angle, size, beat, skin, cell, cruise):
        """A perception morph (stage/render/percepts.py; modes 4 and up): both models are drawn as triangles from this
        clip's camera, with its look and skin, and the picture is made from those two. None at the two ends (the plain
        model is drawn then, so the hand-over is exact) and while either model is still loading."""
        t = _morph_plan.percept_ease(morph.get("u", morph.get("t", 0.0)), vals.get("morph_snap", 0.6))   # its own, even time
        if not 0.0 < t < 1.0:
            return None
        morph = dict(morph, t=t, bump=_morph_plan.bump(t))
        a, b = morph["a"], morph["b"]
        ea, eb = self._entry(a), self._entry(b)
        if ea is None or eb is None:
            return None
        plain = dict(vals, copies=1, spread=0.0, fly=0.0, glow=0.0, xray=0.0, echo=0.0)
        size_val = float(vals.get("size", 1.0))
        views = []
        al = self._align(morph, vals, t)
        for which, m in enumerate((a, b)):
            pics = self.draw(m, plain, turn, wobble_angle, size, beat=beat, skin=skin, cell=cell, cruise=cruise,
                             xform=None if al is None else (al[1 + which], al[3], al[4]))
            if pics is None:
                return None
            view = self._last_view                         # the view that draw has just used
            if view is None:
                return None
            views.append(view)
            self.percepts.grab(which, pics.surf, pics.geo, size, view, size_val)
        self.notes.pop((cid, cell), None)
        u = _morphs.uniforms(vals, morph, size_val)
        surf, geo, aura = self.percepts.render(morph, vals, views[0], size, size_val, u)
        bloom = None if self.single_pass else (self._bloom(vals, beat, size, surf, geo, aura, None) if vals.get("glow", 0.0) > 0.0 else None)
        return Pics(surf, geo, aura, bloom, None)

    def _draw_scene(self, cid, sc, vals, turn, wobble_angle, size, beat, skin, cell):
        """A 3D scene: every member that is ready (loading or broken ones are skipped; `issues` lists the broken) into the
        one surface and geometry picture with one depth buffer, so members hide and cut through each other where they
        meet. Each is placed by the plan (x, y, z, radius), faces the scene's heading turned on by SCENE_TURN per member,
        and shares the bank's look. No fly-through and no copies; the shells (`xray`, `echo`) are drawn for every member.
        Members past SCENE_TRIANGLES are left out, with a note."""
        models, places = sc
        vals = dict(vals, fly=0.0, copies=1, spread=0.0)
        members, total, notes = [], 0, []
        for i, (m, p) in enumerate(zip(models, places)):
            e = self._entry(m)
            if e is None:
                continue
            t = max(e["n"] // 3, 1)
            if members and total + t > SCENE_TRIANGLES:
                notes.append(f"scene: {m} left out (the scene would draw more than {SCENE_TRIANGLES:,} triangles)")
                continue
            total += t
            members.append((i, e, p))
        if notes:
            self.notes[(cid, cell)] = tuple(notes)
        else:
            self.notes.pop((cid, cell), None)
        if not members:
            return None
        _, surf, geo, _, fbo = self._target(size)
        prog = self._program()
        aspect = size[0] / float(size[1])
        proj = perspective(aspect).T.tobytes()
        tilt = vals.get("tilt", 0.0) * TILT_MAX + wobble_angle
        heading = turn + vals.get("turn", 0.0) * math.pi
        roll = vals.get("roll", 0.0) * math.pi
        mvs = []
        for i, e, (x, y, z, r, _) in members:
            m = model_view(heading + i * SCENE_TURN, tilt, r, roll)
            m[0, 3], m[1, 3], m[2, 3] = x * aspect / SCENE_ASPECT, y, -DIST + z
            mvs.append(m.T.tobytes())
        self._uni(prog, "fly", 0)
        self._shape(prog, vals, mvs[0], proj, beat, 1, -1)
        self._uni(prog, "phase", 0.0)
        amt = self._bind_skin(prog, vals, skin)
        fbo.use()
        fbo.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
        ctx = self.ctx
        ctx.enable(moderngl.DEPTH_TEST)
        try:
            for (i, e, p), mv in zip(members, mvs):
                prog["mv"].write(mv)
                self._uni(prog, "m_fade", p[4])
                if amt > 0.0:
                    mp = int(round(vals.get("mapping", 0)))
                    self._uni(prog, "skin_map", 0 if mp == 3 and not e.get("has_uv") else mp)
                tex = e.get("tex")
                self._uni(prog, "has_tex", 1 if tex is not None else 0)
                if tex is not None:
                    tex.use(TEX_UNIT)
                e["vao"].render(moderngl.TRIANGLES, vertices=e["n"])
        finally:
            ctx.disable(moderngl.DEPTH_TEST)
            self._uni(prog, "m_fade", 0.0)                          # a plain model after this is whole
        aura = None if self.single_pass else self._scene_aura(members, mvs, vals, proj, beat, total, size)
        if not self.single_pass and vals.get("scene_glow", 0.0) > 0.0 and len(members) >= 2:
            aura = self._scene_seam(members, mvs, vals, proj, beat, size, aura)
        bloom = None if self.single_pass else (self._bloom(vals, beat, size, surf, geo, aura, None) if vals.get("glow", 0.0) > 0.0 else None)
        return Pics(surf, geo, aura, bloom, None)

    def _bind_skin(self, prog, vals, skin):
        """The skin's uniforms (all but the mapping, which depends on the model): returns its amount (0: none)."""
        amt = float(vals.get("skin", 0.0)) if skin is not None else 0.0
        self._uni(prog, "skin_amt", amt)
        if amt > 0.0:
            self._uni(prog, "skin_frame", float(skin["frame"]))
            self._uni(prog, "skin_fmt", int(skin["fmt"]))
            self._uni(prog, "skin_alpha", int(skin["alpha"]))
            self._uni(prog, "skin_shift", float(skin["shift"]))
            self._uni(prog, "u_skin_scale", float(vals.get("skin_scale", 1.0)))
            self._uni(prog, "u_skin_gain", skin_gain(vals.get("skin_gain", 1.0)))
            self._uni(prog, "u_skin_floor", skin_gain(vals.get("skin_floor", 0.0), 1.0, 0.0))
            skin["handle"].bind(SKIN_UNIT)
        return amt

    def _scene_aura(self, members, mvs, vals, proj, beat, total, size):
        """The see-through shells of every member of a scene (as `_aura` for one model)."""
        xray, echo = vals.get("xray", 0.0) > 0.0, vals.get("echo", 0.0) > 0.0
        if not (xray or echo):
            return None
        tex, fbo = self._aura_target(size)
        tri_cap = self.draw_triangles if self.draw_triangles is not None else DRAW_TRIANGLES
        shells = min((1 if xray else 0) + (_sh.MODEL_SHELLS if echo else 0), max(tri_cap // max(total, 1), 1))
        self._shape(self._aprog, vals, mvs[0], proj, beat, 1, 0 if xray else 1)
        fbo.use()
        fbo.clear(0.0, 0.0, 0.0, 0.0)
        ctx = self.ctx
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        try:
            for (_, e, p), mv in zip(members, mvs):
                self._aprog["mv"].write(mv)
                self._uni(self._aprog, "m_fade", p[4])
                e["vao_aura"].render(moderngl.TRIANGLES, vertices=e["n"], instances=shells)
        finally:
            self._uni(self._aprog, "m_fade", 0.0)
            ctx.disable(moderngl.BLEND)
            ctx.blend_func = moderngl.DEFAULT_BLENDING
        return tex

    def _seam_targets(self, size):
        """[(texture, framebuffer)] x SCENE_MEMBERS at half size: each member's nearest distance (one depth buffer)."""
        x = self._extra.setdefault(size, {})
        if "seam" not in x:
            half = (max(size[0] // 2, 1), max(size[1] // 2, 1))
            depth = self.ctx.depth_renderbuffer(half)
            out = []
            for _ in range(SCENE_MEMBERS):
                t = self.ctx.texture(half, 1, dtype="f4")
                t.filter = (moderngl.NEAREST, moderngl.NEAREST)
                t.repeat_x = t.repeat_y = False
                out.append((t, self.ctx.framebuffer([t], depth)))
            x["seam"] = out
            x["seam_depth"] = depth
            self.created["model_target"] += 2 * SCENE_MEMBERS + 1
        return x["seam"]

    def _scene_seam(self, members, mvs, vals, proj, beat, size, aura):
        """The crossing glow (`scene_glow`): each member's distance at half size, then the line where two members'
        surfaces meet, added into the shells picture (made here when there are no shells)."""
        if aura is None:
            tex, afbo = self._aura_target(size)
            afbo.use()
            afbo.clear(0.0, 0.0, 0.0, 0.0)
            aura = tex
        else:
            tex, afbo = self._aura_target(size)
        sprog = self._sprog
        self._shape(sprog, vals, mvs[0], proj, beat, 1, -1)
        self._uni(sprog, "fly", 0)
        targets = self._seam_targets(size)
        ctx = self.ctx
        ctx.enable(moderngl.DEPTH_TEST)
        try:
            for k, ((_, e, p), mv) in enumerate(zip(members, mvs)):
                self._uni(sprog, "m_fade", p[4])
                if e.get("vao_seam") is None:
                    e["vao_seam"] = self._vao(sprog, e["vbo"])
                    self.created["model_buffers"] += 1
                sprog["mv"].write(mv)
                t, f = targets[k]
                f.use()
                f.clear(1.0e9, 0.0, 0.0, 0.0, depth=1.0)
                e["vao_seam"].render(moderngl.TRIANGLES, vertices=e["n"])
        finally:
            ctx.disable(moderngl.DEPTH_TEST)
        prog, vao = self._passes()["seam"]
        for k, (t, _) in enumerate(targets):
            t.use(k)
        self._uni(prog, "n_seam", len(members))
        self._uniforms(prog, vals, ("scene_glow", "hue", "saturation"))
        self._uni(prog, "mres", (float(size[0]), float(size[1])))
        afbo.use()
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        try:
            vao.render(moderngl.TRIANGLES, vertices=3)
        finally:
            ctx.disable(moderngl.BLEND)
            ctx.blend_func = moderngl.DEFAULT_BLENDING
        return aura

    def _fly(self, cid, cell, e, vals, wobble_angle, size, fly_pos, tris):
        """The fly-through's camera and repeats: (Plan, (fog distance, tan across, tan up, the way in camera space), view
        bytes, projection bytes, instances), with the program's fly uniforms written. `speed` does nothing here: the
        barrel roll is `roll`."""
        prog = self._prog
        axis = int(min(max(round(vals.get("axis", 0)), 0), 2))
        coord = (2, 0, 1)[axis]                                      # the model's own axis it flies along
        lo, hi = e["lo"], e["hi"]
        corridor, state = self._corridor(e, coord)
        notes = []
        if state == "pending":
            notes.append("fly: finding the open corridor (the camera starts at the middle of the model's box meanwhile)")
        elif state == "failed":
            notes.append("fly: the open corridor search was stopped or took too long: the camera starts at the middle of the box")
        elif state == "none":
            notes.append("fly: no open corridor along that axis (the model is solid across): the camera starts at the middle of its box")
        centre, half = fly_section(lo, hi, corridor, coord)
        sway = wobble_angle / WOBBLE_MAX * FLY_SWAY
        key = (cid, cell, "fly")                                     # this cell's camera inside the model: its glide
        st = self._cams.get(key)
        if st is None:
            if len(self._cams) >= 256:
                del self._cams[min(self._cams, key=lambda k: self._cams[k]["t"] or 0.0)]
            st = self._cams[key] = dict(glide={}, mem={}, t=None)
        now = self._clock()
        dt = GLIDE_RESTART + 1.0 if st["t"] is None else now - st["t"]
        st["t"] = now
        lane_x, lane_y, look_x, look_y, roll, fov_v, along, reach, bank = fly_glide_step(
            st["glide"], (vals.get("lane_x", 0.0), vals.get("lane_y", 0.0), vals.get("look_x", 0.0), vals.get("look_y", 0.0),
                          vals.get("roll", 0.0), vals.get("fov", 0.5), vals.get("along", 0.0) % 1.0, vals.get("reach", 1.0)),
            dt, vals.get("fly_glide", 0.0))
        lane_x, roll = lane_x + sway, roll + bank / math.pi
        was = st.get("at")
        st["at"] = fly_frac(fly_pos + along)                         # where in the segment it is (stats()["flying"])
        fov = fly_fov(fov_v)
        aspect = size[0] / float(size[1])
        t = math.tan(fov / 2.0)
        delta = math.atan(math.hypot(t * aspect, t))                  # the corner of the view, off its axis
        steer = math.hypot(min(max(look_x, -1.0), 1.0), min(max(look_y, -1.0), 1.0)) * FLY_YAW
        ext = hi - lo
        cross = [ext[i] for i in range(3) if i != coord]
        lateral = float(math.hypot(cross[0], cross[1]))
        plan = fly_plan(ext[coord], vals.get("gap", 0.0), vals.get("fog", 0.5), tris, max(round(vals.get("copies", 1)), 1),
                        min(steer + delta, math.pi), lateral, max_triangles=self.draw_triangles)
        notes += plan.notes
        if notes:
            self.notes[(cid, cell)] = tuple(notes)
        else:
            self.notes.pop((cid, cell), None)
        if reach > 1.0 and (lane_x or lane_y):                       # out of the corridor: only as far as there is open space
            step = 0.0 if was is None or not 0.0 < dt <= GLIDE_RESTART else ((st["at"] - was + 0.5) % 1.0 - 0.5) / dt
            ahead = min(max(step * FLY_LOOKAHEAD, -1.0), 1.0) * plan.length
            space = self._space(e, coord)
            if space is None:                                        # not known (yet): stay in the corridor
                st["mem"].pop("room", None)
                room = 1.0 / _reach(reach)
            else:
                room = fly_room(space, (centre, half), axis, (lane_x, lane_y), reach,
                                (st["at"] * plan.length + ext[coord] / 2.0) % plan.length, ahead, plan.length, st["mem"],
                                dt if 0.0 <= dt <= GLIDE_RESTART else None)
            lane_x, lane_y = lane_x * room, lane_y * room
        else:
            st["mem"].pop("room", None)
        mv = fly_view(axis, centre, half, lane_x, lane_y, look_x, look_y, roll, reach)
        radius = float(np.linalg.norm(ext)) / 2.0
        near = fly_near(fly_clear(axis, centre, half, lane_x, lane_y, reach), math.cos(delta), plan.length, radius,
                        float(min(cross)) if min(cross) > 0 else None)
        proj = perspective(aspect, near, plan.far + lateral + 2.0 * near, fov)
        ydir = mv[:3, :3] @ np.array([0.0, 1.0, 0.0])
        prog["fly_b"].write(fly_basis(axis).T.astype(np.float32).tobytes())
        self._uni(prog, "fly_len", float(plan.length))
        self._uni(prog, "fly_off", float(st["at"]))
        self._uni(prog, "fly_k0", int(plan.k0))
        self._uni(prog, "fly_y0", float(lo[coord]))
        self._uni(prog, "fly_ylen", float(max(ext[coord], 1.0e-6)))
        info = (float(plan.far), t * aspect, t, tuple(float(x) for x in ydir))
        return plan, info, mv.T.tobytes(), proj.T.tobytes(), plan.copies * plan.n

    def _aura(self, e, vals, mv, proj, beat, copies, size):
        """The see-through shells: the model itself (`xray`) and the shells on their way out (`echo`)."""
        xray, echo = vals.get("xray", 0.0) > 0.0, vals.get("echo", 0.0) > 0.0
        if not (xray or echo):
            return None
        tex, fbo = self._aura_target(size)
        room = max(DRAW_TRIANGLES // (max(e["n"] // 3, 1) * copies), 1)        # shells a heavy model can afford
        shells = min((1 if xray else 0) + (_sh.MODEL_SHELLS if echo else 0), room)
        self._shape(self._aprog, vals, mv, proj, beat, copies, 0 if xray else 1)
        fbo.use()
        fbo.clear(0.0, 0.0, 0.0, 0.0)
        ctx = self.ctx
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        try:
            e["vao_aura"].render(moderngl.TRIANGLES, vertices=e["n"], instances=copies * shells)
        finally:
            ctx.disable(moderngl.BLEND)
            ctx.blend_func = moderngl.DEFAULT_BLENDING
        return tex

    def _bloom(self, vals, beat, size, surf, geo, aura, fly=None, dist=None, inset=None):
        """The model's light (MODEL_NEON) at half size, halved BLOOM_LEVELS times, then each level added back into
        the one above it: a tight core with a wide, soft halo. Returns the half-size picture MODEL_MAIN adds."""
        fx, chain = self._passes(), self._bloom_targets(size)
        prog, vao = fx["neon"]
        self._uniforms(prog, vals, ("fill", "edges", "width", "rim", "hue", "saturation", "size", "iridescence", "scan", "edge_glow", "inset"))
        self._uni(prog, "inset_px", inset or (1.0, 1.0))
        self._uni(prog, "mbeat", float(beat))
        self._uni(prog, "has_aura", 1.0 if aura is not None else 0.0)
        self._uni(prog, "mres", (float(size[0]), float(size[1])))
        self._uni(prog, "m_dist", float(dist) if dist else LOOK_DIST)
        self._uni(prog, "fly_far", fly[0] if fly else 0.0)
        self._uni(prog, "fly_tan", (fly[1], fly[2]) if fly else (0.0, 0.0))
        self._uni(prog, "fly_ydir", fly[3] if fly else (0.0, 0.0, 0.0))
        surf.use(2)
        geo.use(3)
        if aura is not None:
            aura.use(4)
        chain[0][1].use()
        vao.render(moderngl.TRIANGLES, vertices=3)
        prog, vao = fx["down"]
        for (src, _, ssz), (_, dfbo, _) in zip(chain, chain[1:]):
            prog["px"].value = (1.0 / ssz[0], 1.0 / ssz[1])
            src.use(0)
            dfbo.use()
            vao.render(moderngl.TRIANGLES, vertices=3)
        prog, vao = fx["up"]
        ctx = self.ctx
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        try:
            for i in range(len(chain) - 1, 0, -1):               # the smallest first, each added into the next up
                src, _, ssz = chain[i]
                prog["px"].value = (1.0 / ssz[0], 1.0 / ssz[1])
                prog["gain"].value = BLOOM_GAIN if i == 1 else 1.0
                if i == 1:                                       # the top level replaces the unblurred light
                    ctx.disable(moderngl.BLEND)
                src.use(0)
                chain[i - 1][1].use()
                vao.render(moderngl.TRIANGLES, vertices=3)
        finally:
            ctx.disable(moderngl.BLEND)
            ctx.blend_func = moderngl.DEFAULT_BLENDING
        return chain[0][0]

    def stats(self):
        return dict(loaded=sum(1 for e in self._gpu.values() if e["vao"] is not None),
                    triangles=sum(e["n"] // 3 for e in self._gpu.values()),
                    textures=sum(1 for e in self._gpu.values() if e.get("tex") is not None),
                    texture_bytes=self.texture_bytes(),
                    flying=[dict(clip_id=k[0], at=round(c["at"], 4)) for k, c in self._cams.items()   # drawn in the last second
                            if len(k) == 3 and c.get("at") is not None and c["t"] is not None and 0.0 <= self._clock() - c["t"] < 1.0],
                    issues=[dict(clip_id=k, reason=v) for k, v in self.issues.items()]
                    + [dict(clip_id=k, reason=r) for k, e in self._gpu.items() if e.get("vao") is not None for r in e.get("notes") or ()]
                    + [dict(clip_id=k, reason=r) for k, r in dict.fromkeys((k[0], r) for k, rs in self.notes.items() for r in rs)]
                    + [dict(clip_id=k, reason=v) for k, v in self.morphs.issues.items()] + self.morphs.notes(),
                    morph=self.morphs.stats())

    def _gpu_bytes(self):
        """Video memory of every loaded model: its shape and its picture."""
        return sum(e.get("buf_bytes", 0) + e.get("tex_bytes", 0) for e in self._gpu.values())

    def tidy(self, now=None):
        """Once a frame: let go of the morphs' render targets when no morph has used them for a few seconds."""
        self.percepts.tidy(now)
        self.morphs.tidy(now)

    def texture_bytes(self):
        """Video memory the models' own pictures take (counted in the compositor's `vram_bytes`)."""
        return sum(e.get("tex_bytes", 0) for e in self._gpu.values() if e.get("tex") is not None) + self.morphs.bytes() + self.morphs.target_bytes() + self.percepts.bytes()

    @staticmethod
    def _release_target(t):
        for o in t[1:][::-1]:
            o.release()

    def _release_extra(self, size):
        x = self._extra.pop(size, None) or {}
        for tex, fbo, *_ in ([x["aura"]] if "aura" in x else []) + x.get("bloom", []) + x.get("seam", []):
            fbo.release()
            tex.release()
        if x.get("seam_depth") is not None:
            x["seam_depth"].release()

    def release(self):
        for e in self._gpu.values():
            self._drop_gpu(e)
            self._stop_search(e)
            if e.get("fut") is not None:
                e["fut"].cancel()
        self._gpu.clear()
        for t in self._tgts.values():
            self._release_target(t)
        self._tgts.clear()
        for size in list(self._extra):
            self._release_extra(size)
        for prog, vao in (self._fx or {}).values():
            vao.release()
            prog.release()
        self._fx = None
        for k in ("_prog", "_aprog", "_sprog"):
            if getattr(self, k) is not None:
                getattr(self, k).release()
                setattr(self, k, None)
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None
        if self._cpool is not None:
            self._cpool.shutdown(wait=False, cancel_futures=True)
            self._cpool = None
        self.notes.clear()
        self.morphs.release()
        self.percepts.release()
