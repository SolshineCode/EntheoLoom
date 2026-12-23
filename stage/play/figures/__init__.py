"""The figures. One small file each: it makes a `Figure` and calls `add`; its name goes into the last line here. wisp.py is the example.

    ALL     {kind: Figure}"""
from typing import NamedTuple

ALL = {}


class Figure(NamedTuple):
    kind: str
    label: str                 # "Fairy"
    says: str                  # one line for the gallery and the AI
    looks: tuple               # the first is the usual one
    hue: float
    big: float                 # its radius at size 1, in half widths of the picture
    mesh: object               # () -> float32 (n, 8), triangles: place, direction, material (0 its colour, 1 dark, 2 white), how much it glows of itself; None: something else draws it
    model: bool = False        # it is one of the library's 3D models: a scene names which
    cannot: tuple = ()         # acts it does not do
    cost: float = 1.0          # drawing it, against a wisp
    troupe: object = None      # a body that follows by itself: troupe(seed) has step(drawn, room, dt, signals, space, beat), called once a frame for all of its kind (figures/fairy.py). With
    #                            `own_touches` it says itself what was touched: step gives them (figures/hands.py)
    painter: object = None     # ... and its drawing: painter(ctx, veil) has draw(troupe, drawn, space, output, size), over what is there; and release()
    many: bool = False         # "two hands knock", not "knocks"
    can: tuple = ()            # the only acts it can do; () all that are not somebody else's


def add(f):
    if f.kind in ALL:
        raise ValueError(f"two figures are called {f.kind}")
    ALL[f.kind] = f
    return f


from . import fairy, hands, wisp, model      # noqa: E402,F401
