"""3D morphs: the pure part (no GL, no numpy). One 3D model re-forms into another (DESIGN.md "3D morphs").

Three things use it: the transport (a morph transition between two model clips becomes one draw; a clip with a chain of
models carries the chain), the compositor (where along the chain the picture is, and how the timing rushes and locks)
and the engine (checking a chain). The drawing itself is stage/render/morphs.py."""
import math

MODES = ("reform", "melt", "unfold", "evert", "hollow", "flat", "pivot", "nest", "smoke", "mercury", "fog")
PERCEPT = 4                     # modes from here on are the perception family: drawn from the two models' own pictures
# Transition kinds (stage.model.TRANSITIONS) and the mode each forces (None: the incoming clip's `morph_mode`).
KINDS = {"morph3d": None, "melt3d": 1, "unfold3d": 2, "evert3d": 3, "hollow3d": 4, "flat3d": 5, "pivot3d": 6, "nest3d": 7,
         "smoke3d": 8, "mercury3d": 9, "fog3d": 10}
PERCEPT_END = 9                 # modes PERCEPT..PERCEPT_END - 1 are made from the pictures (smoke too); mercury and fog are field modes
FOG_MODE = 10                   # volumetric smoke and fog: 3D distance-field wisps carried on curl air currents
FOG_PROFILES = ("auto", "lean", "full")
LEAN_SIZE = (854, 480)          # Lean profile target (venue11: 854x480 at 30 fps, one pass, no heavy post-FX)
LEAN_MAX_PIXELS = LEAN_SIZE[0] * LEAN_SIZE[1]
LEAN_FOG_STEPS, FULL_FOG_STEPS = 14, 32
LEAN_FOG_OCTAVES, FULL_FOG_OCTAVES = 1, 3
MAX = 4                         # more models in a chain besides the cell's own
WARM = 6                        # most models a draw asks to have their fields made ready
OVERSHOOT = 0.1                 # the most the timing runs past the new form before it settles (a share of the change)
HOLD = 0.3                      # at snap 1 the form is held this share of each change at either end
CONTROLS = ("morph", "morph_speed", "morph_mode", "morph_snap", "morph_flow", "morph_lines", "morph_color",
            "morph_dive", "morph_wave", "morph_shiver", "morph_fluid", "morph_chrome", "morph_anchor")


def _f(v, default=0.0):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def ease(u, snap=0.6):
    """Where the change is (0 the old form, 1 the new) when `u` (0..1) of its time has passed. `snap` 0 is even. At 1
    the form is held for HOLD of the time, then the change rushes, runs a little past the new form (at most OVERSHOOT)
    and settles on it, held again: it locks when the new form reads clearly. The ends are exact."""
    u = min(max(_f(u), 0.0), 1.0)
    snap = min(max(_f(snap, 0.6), 0.0), 1.0)
    if snap <= 0.0 or u <= 0.0 or u >= 1.0:
        return u
    hold = HOLD * snap
    v = min(max((u - hold) / (1.0 - 2.0 * hold), 0.0), 1.0)
    q = v * v * (3.0 - 2.0 * v)
    elastic = 1.0 - (1.0 - q) ** 3 * math.cos(1.5 * math.pi * q)
    return v + (elastic - v) * snap


def bump(t):
    """How far into a change the picture is: 0 on a form, 1 halfway between two."""
    t = min(max(_f(t), 0.0), 1.0)
    return 4.0 * t * (1.0 - t)


def chain(x, n, loop=True):
    """Place `x` (in forms: 0 the first model, 1 the second...) on a chain of `n` models: (from, to, share 0..1). A
    loop closes from the last model back to the first, so x and x + n are the same; else x stops at the ends."""
    n = int(n)
    if n < 2:
        return 0, 0, 0.0
    x = _f(x)
    if loop:
        x = x % n
        i = min(int(math.floor(x)), n - 1)
        return i, (i + 1) % n, min(max(x - i, 0.0), 1.0)
    x = min(max(x, 0.0), n - 1.0)
    i = min(int(math.floor(x)), n - 2)
    return i, i + 1, x - i


def place(n, pos=None, control=0.0, travel=0.0, snap=0.6):
    """Where a morph of `n` models is: (from, to, eased share, how far into the change 0..1). `pos` (0..n - 1, a
    transition's progress) does not loop; without it the `morph` control (0..1 is once round the chain and back to the
    first model) and `travel` (forms travelled by `morph_speed`) do."""
    if pos is not None:
        i, j, u = chain(pos, n, loop=False)
    else:
        i, j, u = chain(_f(control) * n + _f(travel), n, loop=True)
    t = ease(u, snap)
    return i, j, t, bump(t)


def parse(m):
    """A draw's `morph` checked: dict(models, pos, mode, back) or None (no morph, or a malformed one: the plain model
    is drawn). models: 2 to MAX + 1 model ids; pos: None or 0..n - 1; mode: None or 0..3 (a transition kind's);
    back: None or dict(uid, clip_id) of the clip a transition leaves (its spin is carried over)."""
    if not isinstance(m, dict):
        return None
    models = m.get("models")
    if not isinstance(models, (list, tuple)) or not 2 <= len(models) <= MAX + 1 or any(not isinstance(x, str) for x in models):
        return None
    pos = m.get("pos")
    if pos is not None:
        if isinstance(pos, bool) or not isinstance(pos, (int, float)) or not math.isfinite(pos):
            return None
        pos = min(max(float(pos), 0.0), len(models) - 1.0)
    mode = m.get("mode")
    if mode is not None and (isinstance(mode, bool) or not isinstance(mode, int) or not 0 <= mode < len(MODES)):
        mode = None
    back = m.get("back")
    if not (isinstance(back, dict) and isinstance(back.get("clip_id"), str)):
        back = None
    return dict(models=list(models), pos=pos, mode=mode, back=back)


def blend_values(a, b, p, params, keep=()):
    """The controls of a clip part way (p, 0..1) from clip a's values to clip b's, eased in and out. Numbers glide
    (those that wrap, like a hue, the short way round); switches and whole-number controls change halfway; the
    controls named in `keep` (and any a does not have) are b's throughout. `params` are the bank's (stage.params.Param)."""
    p = min(max(_f(p), 0.0), 1.0)
    s = p * p * (3.0 - 2.0 * p)
    out = dict(b)
    if p >= 1.0:
        return out
    for q in params:
        k = q.name
        if k not in a or k not in b or k in keep:
            continue
        x, y = _f(a[k]), _f(b[k])
        if getattr(q, "kind", "float") in ("bool", "int"):
            out[k] = a[k] if p < 0.5 else b[k]
        elif getattr(q, "wrap", False):
            span = q.hi - q.lo
            d = ((y - x + span / 2.0) % span) - span / 2.0
            out[k] = q.lo + ((x + d * s - q.lo) % span)
        else:
            out[k] = x + (y - x) * s
    return out


def members(slot, model_prefix="model:"):
    """The model ids of a clip's morph chain (the cell's own model first), or None: no chain, or not a model."""
    ch = getattr(slot, "morph", None)
    cid = getattr(slot, "clip_id", "")
    if not ch or not isinstance(cid, str) or not cid.startswith(model_prefix):
        return None
    return [cid] + list(ch)[:MAX]



# ---------------------------------------------------------------- the perception family (DESIGN.md "Perception morphs")
def is_percept(mode):
    try:
        return PERCEPT <= int(mode) < PERCEPT_END
    except (TypeError, ValueError):
        return False


def _sm(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


def percept_plan(mode, t):
    """What a perception morph shows at `t` (0 the first model, 1 the second; outside that it is held). Pure numbers
    for stage/render/percepts.py:

    wA, wB    the depth of the relief: each model's own relief times this (1 as it is, 0 flat, -1 inside out)
    mix       whose lines and colours: 0 the first model's, 1 the second's
    flat      1 when the picture is a sheet of contour lines (no shading); swap: figure and ground changed over
    turn      pivot: how far round the quarter turn the view is; cutA, cutB: how much each outline shapes the solid
    emerge    nest: the small copies of the second model have come out on the first; zoom: how far in (0..1 of the
              whole way, exponential); clear: everything but the one copy has gone

    hollow (4): the relief goes inside out while it is still the first model, is held hollow, then the hollow becomes
    the second model's front. flat (5): the relief sinks into the sheet, the lines bend from one model's to the
    other's (only while flat, so no line ever breaks), figure and ground swap on the way, then it rises. pivot (6): a
    solid with the first model's outline from the front and the second's from the side, seen turning a quarter.
    nest (7): the first model turns out to be made of small copies of the second; the view goes into one."""
    t = _f(t)
    t = min(max(t, 0.0), 1.0)
    p = dict(wA=1.0, wB=0.0, mix=0.0, flat=0.0, swap=0.0, turn=0.0, cutA=1.0, cutB=0.0, emerge=0.0, zoom=0.0, clear=0.0)
    mode = int(mode)
    if mode == 4:
        k = 1.0 - 2.0 * _sm(t / 0.45)
        e = _sm((t - 0.55) / 0.45)
        p.update(wA=k * (1.0 - e), wB=e, mix=e)
    elif mode == 5:
        e = _sm((t - 0.3) / 0.4)
        k = (1.0 - _sm(t / 0.3)) + _sm((t - 0.7) / 0.3)
        p.update(wA=k * (1.0 - e), wB=k * e, mix=e, flat=1.0 - k, swap=math.sin(math.pi * e) ** 2 * (1.0 - k))
    elif mode == 6:
        turn = _sm((t - 0.1) / 0.8)
        p.update(turn=turn, mix=turn, wA=1.0 - turn, wB=turn, cutB=_sm(t / 0.25), cutA=1.0 - _sm((t - 0.75) / 0.25))
    elif mode == 8:                              # smoke: solid, all of it in the air, solid again (nothing fades: it condenses)
        p.update(wA=1.0 - _sm(t / 0.16), wB=_sm((t - 0.84) / 0.16), mix=t)
    else:
        clear = _sm((t - 0.7) / 0.3)
        p.update(emerge=_sm(t / 0.22), zoom=_sm((t - 0.12) / 0.88), clear=clear, mix=clear, wA=1.0 - clear, wB=clear)
    for k, v in p.items():
        p[k] = 0.0 if abs(v) < 1e-12 else float(v)
    return p


PERCEPT_HOLD = 0.06     # the share of a perception change's time held on each form at morph_snap 1


def percept_ease(u, snap=0.6):
    """Where a perception change is when `u` of its time has passed: even, but for a short hold on each form (longer
    with `snap`). ease() rushes, which suits a shape re-forming; these have to be read, and percept_plan has the
    locks of its own. The ends are exact; never faster than 1 / (1 - 2 PERCEPT_HOLD) times even."""
    u = min(max(_f(u), 0.0), 1.0)
    hold = PERCEPT_HOLD * min(max(_f(snap, 0.6), 0.0), 1.0)
    return min(max((u - hold) / (1.0 - 2.0 * hold), 0.0), 1.0)


def share(n, pos=None, control=0.0, travel=0.0):
    """The plain share (0..1, not eased) of the change place() is in."""
    if pos is not None:
        return chain(pos, n, loop=False)[2]
    return chain(_f(control) * n + _f(travel), n, loop=True)[2]


# ---------------------------------------------------------------- volumetric smoke and fog (mode 10)
def is_fog(mode):
    """True when `mode` is the volumetric smoke-and-fog style (FOG_MODE)."""
    if isinstance(mode, bool):
        return False
    try:
        return int(mode) == FOG_MODE
    except (TypeError, ValueError):
        return False


def clean_fog_profile(profile="auto"):
    """Validate the fog rendering profile: 'auto', 'lean' (venue11: 854x480 @ 30 fps, one pass, no bloom) or 'full'."""
    if not isinstance(profile, str) or profile not in FOG_PROFILES:
        raise ValueError("fog profile must be one of " + ", ".join(FOG_PROFILES))
    return profile


def fog_is_lean(size, profile="auto"):
    """Whether a fog draw of `size` (w, h) should run the cheap Lean path (1 pass, 1 octave, no bloom).
    With profile='auto', sizes at or under LEAN_SIZE (854x480) use Lean and larger sizes use Full."""
    p = clean_fog_profile(profile)
    if p == "lean":
        return True
    if p == "full":
        return False
    try:
        w, h = int(size[0]), int(size[1])
    except (TypeError, ValueError, IndexError):
        raise ValueError("fog size must be (width, height)")
    if w <= 0 or h <= 0:
        raise ValueError("fog size must be positive")
    return w * h <= LEAN_MAX_PIXELS


def fog_ease(u, snap=0.6):
    """Smooth, monotone timing for volumetric smoke and fog: exact ends, brief hold by `snap`, no elastic snap."""
    return percept_ease(u, snap)


def _clamp01(v, default=0.0):
    return min(max(_f(v, default), 0.0), 1.0)


def fog_plan(t, fluid=0.6, flow=0.5, lines=0.6, color=0.4, lean=False):
    """Pure, validated parameters for volumetric smoke-and-fog mode at `t` (0 first form, 1 second form).

    At t=0 and t=1 the form is solid with zero fog, drift or edge glow. Between them the first form breaks into
    drifting volumetric wisps with soft glowing edges, density thins gently at peak drift while curl air currents carry
    the matter, and the cloud re-condenses into the second form."""
    t = _clamp01(t, 0.0)
    fluid = _clamp01(fluid, 0.6)
    flow = _clamp01(flow, 0.5)
    lines = _clamp01(lines, 0.6)
    color = _clamp01(color, 0.4)
    lean = bool(lean)
    solid_a = 1.0 - _sm(t / 0.42)
    solid_b = _sm((t - 0.58) / 0.42)
    mix = _sm((t - 0.12) / 0.76)
    air = 0.0 if (t <= 0.0 or t >= 1.0) else math.sin(math.pi * t)
    wisp = (air ** 0.85) * (0.45 + 0.55 * fluid) if air > 0.0 else 0.0
    thin = 1.0 - (0.30 + 0.25 * fluid) * (air * air)
    density = (0.35 + 0.65 * (0.5 + 0.5 * fluid)) * (air ** 0.75) * thin if air > 0.0 else 0.0
    drift = (0.14 + 0.46 * fluid) * (0.45 + 0.55 * flow) * air
    edge_glow = (0.28 + 0.72 * lines) * (air ** 0.85) if air > 0.0 else 0.0
    color_drift = color * air
    out = dict(
        solid_a=solid_a, solid_b=solid_b, mix=mix, air=air,
        wisp=wisp, thin=thin, density=density, drift=drift,
        edge_glow=edge_glow, color_drift=color_drift,
    )
    for k, v in out.items():
        out[k] = 0.0 if abs(v) < 1e-12 else float(v)
    out.update(
        lean=lean,
        steps=LEAN_FOG_STEPS if lean else FULL_FOG_STEPS,
        octaves=LEAN_FOG_OCTAVES if lean else FULL_FOG_OCTAVES,
        passes=1,
        allow_bloom=not lean,
    )
    return out
