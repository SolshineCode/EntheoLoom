"""Ready-made wall looks: one word sets the whole Room look (stage.mapping.room), for a button, a pad, an agent and the small local model.

    LOOKS      name -> (label, one plain sentence, words for a small model, what differs from the controls' defaults)
    values     every control of the Room look with its number, so that nothing is left of whatever was there before. Not where people sit
    which      the look that is on, by its numbers
    is_cloth   which surface gets the light for the cloth
    extra      how much extra light the look gives a surface; None: the surface's own

The extra light belongs to the look and not to the surfaces: two controls, CLOTH and REST, that count as long as the look is seen (0: every surface as it was set). So a person's own setting is never written
over, by nobody, and there is nothing to put back. No graphics here."""
from typing import NamedTuple

CLOTH, REST = "room_cloth_light", "room_rest_light"


class Look(NamedTuple):
    label: str
    says: str
    hint: str                  # for a small model: what somebody may call it
    sets: dict


# Seen on a real wall by day, a dark cloth before a white wall with sun behind it: eye, mandala, mandala_hands, sanctuary (their numbers are from there, but for the mandala's: at strength 2 with room_lift its lines were white; these were chosen from drawings, not yet on the wall).
_MANDALA = dict(room_kind=6, room_pattern=5, room_size=120, room_strength=1.0, room_edge=1, room_range=1, room_lift=0, room_dash=0.2, room_width=0.9, room_walls=0.6, room_act=0, **{CLOTH: 2.5, REST: 1})
LOOKS = dict(
    eye=Look("Eye", "One great eye on the cloth watches the room, with small ones on the walls and on every leaf.",
             "eyes that watch, trippy, strange", dict(room_kind=1, room_size=120, room_strength=0.8, room_edge=0.5, room_range=0.8, room_hue=0.5, room_width=0.42, room_things=1, room_walls=0.6, room_act=0, **{CLOTH: 4, REST: 1})),
    mandala=Look("Mandala", "Neon patterns only, no hands: a large round ornament on the cloth and bright lines round everything.", "neon, patterns, sacred geometry, lines; WITHOUT hands", dict(_MANDALA)),
    mandala_hands=Look("Mandala with hands", "Two large hands reach out of the wall and move, with neon patterns behind them.", "hands that reach out, neon WITH hands", dict(_MANDALA, room_hands=2, room_big=0.5)),
    sanctuary=Look("Sanctuary", "The cloth opens on a long hall of light. It needs a room measured with rig space.", "a hall of arches, a temple, quiet, calm", dict(room_kind=9, room_strength=1, room_act=0, **{CLOTH: 2, REST: 1})),
    off=Look("Off", "The film alone: the look goes, and every surface has its own light again.", "no look, switch it off, the film alone", dict(room_on=0)))
NAMES = tuple(LOOKS)


def check(name):
    if not isinstance(name, str) or name not in LOOKS:
        raise ValueError(f"no wall look {str(name)[:32]!r}: there are {', '.join(NAMES)}")
    return name


def values(name):
    from . import room as R
    v = {k: x for k, x in R.DEFAULTS.items() if k not in R.PLACE}
    v["room_on"] = 1.0
    v.update({k: float(x) for k, x in LOOKS[check(name)].sets.items()})
    return v


def whole(look):
    """A Room look as every number it sets: a ready one written out, with what the look itself says on top."""
    if "ready" not in look:
        return dict(look)
    return {**values(look["ready"]), **{k: v for k, v in look.items() if k != "ready"}}


_SURE = {}                     # name -> its numbers, those that tell the looks apart first


def which(get):
    """The name of the look that is on, "off" when none is shown, "" for one that a person made. get(control) gives its number; asked for as few as decide it, for this runs while a fader is dragged."""
    if not get("room_on") > 0.002:
        return "off"
    if not _SURE:
        _SURE.update({n: sorted(values(n).items(), key=lambda q: q[0] not in ("room_kind", "room_hands", "room_strength")) for n in NAMES[:-1]})
    return next((n for n, sure in _SURE.items() if all(abs(get(k) - x) < 1e-6 for k, x in sure)), "")


def is_cloth(surface):
    """Said by a person or a scan (its role); while nobody has said anything, by its name: "Cloth", "the old curtain". The words are those the figures go by (stage.mapping.things)."""
    role = surface.get("role", "auto")
    if role != "auto":
        return role == "cloth"
    from .things import _WORDS
    words = "".join(c if c.isalpha() else " " for c in str(surface.get("name") or "").lower()).split()
    return bool(set(words) & set(_WORDS["cloth"]))


def extra(surface, v):
    x = v.get(CLOTH if is_cloth(surface) else REST, 0.0)
    return x if x >= 1.0 else None


def lights(surfaces, looks, v):
    """{surface: its extra light} for those that show the room look now. looks: {surface: the shader's number, 0 the film}."""
    out = {s["id"]: extra(s, v) for s in surfaces if looks.get(s["id"])} if v.get(CLOTH, 0.0) >= 1.0 or v.get(REST, 0.0) >= 1.0 else {}
    return {k: x for k, x in out.items() if x is not None}
