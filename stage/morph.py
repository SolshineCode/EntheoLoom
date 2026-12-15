"""3D morphs: the pure part (no GL, no numpy). One 3D model re-forms into another (DESIGN.md "3D morphs").

Three things use it: the transport (a morph transition between two model clips becomes one draw; a clip with a chain of
models carries the chain), the compositor (where along the chain the picture is, and how the timing rushes and locks)
and the engine (checking a chain). The drawing itself is stage/render/morphs.py."""
import math

MODES = ("reform", "melt", "unfold", "evert")
# Transition kinds (stage.model.TRANSITIONS) and the mode each forces (None: the incoming clip's `morph_mode`).
KINDS = {"morph3d": None, "melt3d": 1, "unfold3d": 2, "evert3d": 3}
MAX = 4                         # more models in a chain besides the cell's own
WARM = 6                        # most models a draw asks to have their fields made ready
OVERSHOOT = 0.1                 # the most the timing runs past the new form before it settles (a share of the change)
HOLD = 0.3                      # at snap 1 the form is held this share of each change at either end
CONTROLS = ("morph", "morph_speed", "morph_mode", "morph_snap", "morph_flow", "morph_lines", "morph_color",
            "morph_dive", "morph_wave", "morph_shiver")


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
