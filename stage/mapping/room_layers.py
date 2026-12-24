"""The grid's layers that are drawn over the mapped picture: room looks (lines, eyes, blocks, neon, hands) and scenes of figures, in ONE list from the bottom up.

A film goes into the program picture and is then bent onto the surfaces. A look belongs to the projector's own pixels, or its lines would miss the real edges, so it is drawn after the surfaces. Nothing here
draws or needs a graphics card.

    items     what of the plan is drawn there now, in which order, how strongly
    below     the layers that lie above a look in the grid and yet are drawn below it: the panel says so on them
    answers   which look answers when a figure touches a real thing"""
import math
from typing import NamedTuple

LOOKS = {"gen:room_lines": "lines", "gen:room_eyes": "eyes", "gen:room_blocks": "blocks", "gen:room_neon": "neon", "gen:room_hands": "hands"}
FIGURES = "gen:room_scene"
BLENDS = ("alpha", "add", "screen", "multiply")      # what can be done over the finished picture; any other covers, as alpha does
ANSWER = ("blocks", "neon")                          # looks that answer a touch with a light of their own (stage.mapping.touches)
UNDERNEATH = "underneath"                            # the Room look of the whole show, which lies below them all
MOST = 4                                             # room looks a frame; figures do not count
LEAST = 0.002                                        # what is weaker is not drawn


class Item(NamedTuple):
    kind: str                  # one of LOOKS' names, or "figures"
    source: dict               # the look's draw (its controls are in "gen"), or the figures: {show, mapped}
    much: float                # 0..1: layer, clip and transition together. Master is not in it: the output pass brings it in, once
    blend: str
    uid: object                # the playing clip's: its state goes by it
    layer: int


class Over(NamedTuple):
    items: tuple
    left_out: tuple            # the uids of looks there was no room for


def _much(*parts):
    out = 1.0
    for x in parts:
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
            return 0.0
        out *= min(max(float(x), 0.0), 1.0)
    return out


def _part(d, key, name, default=1.0):
    """d[key][name], when d[key] is a dictionary that has it."""
    v = d.get(key)
    return v.get(name, default) if isinstance(v, dict) else default


def _seen(layers):
    """(layer, its number, draw, how much of it is seen) of everything that plays, from the bottom up."""
    for n, layer in enumerate(layers if isinstance(layers, (list, tuple)) else ()):
        if not isinstance(layer, dict):
            continue
        i = layer["layer"] if isinstance(layer.get("layer"), int) else n
        for d in layer["draws"] if isinstance(layer.get("draws"), (list, tuple)) else ():
            if isinstance(d, dict):
                much = _much(layer.get("opacity"), d.get("opacity"), _part(d, "reveal", "progress"))
                if much > LEAST:
                    yield layer, i, d, much


def _kind(d):
    if d.get("clip_id") == FIGURES:
        return "figures" if _part(d, "figures", "mapped", False) else None      # without a mapping they are in the film's picture
    return LOOKS.get(d.get("clip_id"))


def items(layers, lean=False):
    """layers: the plan's. Lean Mode draws no room look, but figures."""
    out = []
    for layer, i, d, much in _seen(layers):
        kind = _kind(d)
        if kind is None or lean and kind != "figures":
            continue
        source = d["figures"] if kind == "figures" else d
        much = much if kind != "figures" else _much(much, _part(d, "gen", "light"))
        if much > LEAST:
            out.append(Item(kind, source, much, layer.get("blend") if layer.get("blend") in BLENDS else "alpha", d.get("uid"), i))
    looks = [k for k, x in enumerate(out) if x.kind != "figures"]
    drop = set(looks[:-MOST])                                              # the upper ones stay: they are what is seen
    return Over(tuple(x for k, x in enumerate(out) if k not in drop), tuple(out[k].uid for k in sorted(drop)))


def below(layers):
    """{layer: the lowest look under it that it cannot get over}. A film goes onto the surfaces before any look is drawn, and an effect layer works on the film alone. Only light upon light (both `add`) has
    no order; a look that covers, darkens or screens makes a difference, whatever the film does."""
    out, looks = {}, []
    done = set()
    for n, layer in enumerate(layers if isinstance(layers, (list, tuple)) else ()):
        if isinstance(layer, dict) and layer.get("fx_layer") and _much(layer.get("opacity")) > LEAST and looks:
            out[layer["layer"] if isinstance(layer.get("layer"), int) else n] = looks[0][0]
        for _, i, d, _ in _seen([dict(layer, layer=layer["layer"] if isinstance(layer.get("layer"), int) else n)] if isinstance(layer, dict) and not layer.get("fx_layer") else []):
            if _kind(d) is not None:
                if i not in done:
                    done.add(i)
                    looks.append((i, layer.get("blend")))
            else:
                over = [k for k, blend in looks if k < i and not (blend == "add" and layer.get("blend") == "add")]
                if over:
                    out[i] = over[0]
    return out


def answers(items, under):
    """The uid of the one look that answers a touch: the uppermost of those that can, else UNDERNEATH when the show's own Room look (`under`: its name or None) can, else None: the figures keep their marks."""
    for x in reversed(items):
        if x.kind in ANSWER:
            return x.uid
    return UNDERNEATH if under in ANSWER else None
