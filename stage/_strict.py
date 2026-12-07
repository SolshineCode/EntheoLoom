"""Strict number reading shared by stage.params and stage.drivers. Pure Python."""
import math


def finite(v):
    """v as a float when it is a real, finite number, else None.

    None for bools, non-numbers, NaN, inf, and ints too large for a float (json.loads happily produces those, and
    math.isfinite(10**400) raises OverflowError)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        f = float(v)
    except OverflowError:
        return None
    return f if math.isfinite(f) else None
