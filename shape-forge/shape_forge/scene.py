"""The `# entheoloom:` header line of a scene: what kind of model it is, in Sculta's own coordinates (Z up).

    # entheoloom: object [budget=N]
    # entheoloom: fly travel=y period=8 corridor=x:-1.5..1.5,z:0.2..2.5 [budget=N]

A **fly** model is one segment of a fly-through (a street, a tunnel, a shaft). EntheoLoom repeats it end to end
along `travel`, so it must be exactly `period` long on that axis, its two ends must match, and the `corridor` (the
box across the two other axes, over the whole length, where the camera flies) must be empty. No header means an
object (a thing seen from outside).
"""
import re
from dataclasses import dataclass, field
from pathlib import Path

AXES = ("x", "y", "z")
DEFAULT_BUDGET = {"object": 300_000, "fly": 200_000}
MAX_BUDGET = 2_000_000                # EntheoLoom's own limit (stage/meshes.py MAX_TRIANGLES)
_LINE = re.compile(r"^\s*#\s*entheoloom:\s*(.*)$", re.M)
_NUM = r"-?\d+(?:\.\d+)?"
_RANGE = re.compile(rf"^([xyz]):({_NUM})\.\.({_NUM})$")


class HeaderError(ValueError):
    pass


@dataclass
class Header:
    kind: str = "object"
    budget: int = DEFAULT_BUDGET["object"]
    travel: str = None
    period: float = None
    corridor: dict = field(default_factory=dict)


def parse_header(src):
    m = _LINE.search(src)
    if not m:
        return Header()
    words = m.group(1).split()
    if not words or words[0] not in DEFAULT_BUDGET:
        raise HeaderError(f"the header must start with `object` or `fly`, not {words[0] if words else 'nothing'!r}")
    h = Header(kind=words[0], budget=DEFAULT_BUDGET[words[0]])
    for w in words[1:]:
        k, eq, v = w.partition("=")
        if not eq:
            raise HeaderError(f"{w!r} is not key=value")
        if k == "budget":
            if not v.isdigit() or not 0 < int(v) <= MAX_BUDGET:
                raise HeaderError(f"budget is a whole number of triangles, 1..{MAX_BUDGET:,}")
            h.budget = int(v)
        elif k == "travel":
            if v not in AXES:
                raise HeaderError("travel is x, y or z (Sculta axes, Z up)")
            h.travel = v
        elif k == "period":
            try:
                h.period = float(v)
            except ValueError:
                raise HeaderError("period is a number (the segment's length)") from None
            if not h.period > 0:
                raise HeaderError("period must be more than 0")
        elif k == "corridor":
            for part in v.split(","):
                r = _RANGE.match(part)
                if not r:
                    raise HeaderError(f"corridor part {part!r} is not axis:low..high")
                lo, hi = float(r.group(2)), float(r.group(3))
                if not lo < hi:
                    raise HeaderError(f"corridor {r.group(1)} range is empty ({lo}..{hi})")
                h.corridor[r.group(1)] = (lo, hi)
        else:
            raise HeaderError(f"unknown header key {k!r}")
    if h.kind == "fly":
        if h.travel is None or h.period is None:
            raise HeaderError("a fly model needs travel= and period=")
        cross = {a for a in AXES if a != h.travel}
        if set(h.corridor) != cross:
            raise HeaderError(f"a fly model's corridor names the two axes across travel: {', '.join(sorted(cross))}")
    return h


def read_header(path):
    return parse_header(Path(path).read_text(encoding="utf-8"))
