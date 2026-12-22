"""The lighting patch and output settings: what is a valid fixture, which channels it takes, and the checks.

A fixture is a small dict (clean_fixture makes one from untrusted input, ValueError with a reason otherwise):

    id, name, type, universe, address (1..512)
    channels          custom type only: words, in order. dimmer red green blue white strobe, each optionally with "16"
                      (coarse byte, then fine), and "fixed:<0..255>" ("fixed:<n>:keep" stays put in a blackout, for a
                      mode channel that must not change; any other fixed channel goes to 0, because it may be a light)
    pixels, order     strip: number of pixels, rgb | grb | rgbw. matrix: width, height, order, serpentine
    follow            "picture" or "colour" (the fixed colour `colour`)
    pick              picture: "average" or "dominant"
    area              [x0, y0, x1, y1] in the picture, 0..1 from the top left; for a strip, the line it lies on
    level, gain       its fader 0..1, and a boost for what it takes from the picture 0.1..8
    vivid             0..1, how much stronger its colours are than the picture's (a lamp's average is often muddy)
    by                a driver spec (stage.drivers) moving the level, or null
    smooth_ms         how long a colour change takes (90 %)
    strobe, strobe_by the strobe channel: 0 unless it is given here

A strip that does not fit runs on at channel 1 of the next universe and never splits a pixel, as pixel controllers do.
"""
import ipaddress
import math
import re

from .. import drivers as _dr
from . import inlet
from .protocol import ARTNET_MAX, SACN_MAX, SLOTS

TYPES = {
    "dimmer": ("Dimmer", ["dimmer"]),
    "rgb": ("RGB par", ["red", "green", "blue"]),
    "rgbw": ("RGBW par", ["red", "green", "blue", "white"]),
    "par": ("RGB par with dimmer and strobe", ["dimmer", "red", "green", "blue", "strobe"]),
    "strip": ("LED strip", None),
    "matrix": ("LED matrix", None),
    "custom": ("My own channels", None),
}
WORDS = ("dimmer", "red", "green", "blue", "white", "strobe")
ORDERS = ("rgb", "grb", "rgbw")
MAX_FIXTURES, MAX_CHANNELS, MAX_PIXELS, MAX_UNIVERSES = 64, 64, 2048, 16
SMOOTH_MS, PIXEL_SMOOTH_MS = 600, 250
VIVID = 0.3                      # for lamps; pixels show the picture as it is
_COLOUR = re.compile(r"#[0-9a-fA-F]{6}\Z")
_CID = re.compile(r"([0-9a-f]{32})?\Z")


def _num(v, lo, hi, what):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
        raise ValueError(f"{what} is a number from {lo:g} to {hi:g}")
    return float(v)


def _int(v, lo, hi, what):
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise ValueError(f"{what} is a whole number from {lo} to {hi}")
    return v


def _pick(v, allowed, what):
    if not isinstance(v, str) or v not in allowed:
        raise ValueError(f"{what} is one of " + ", ".join(allowed))
    return v


def _bool(v, what):
    if not isinstance(v, bool):
        raise ValueError(f"{what} is true or false")
    return v


def parse_channel(c):
    """(word, bytes, value, keep) of one channel word."""
    if isinstance(c, str):
        w = c.strip().lower()
        if w.startswith("fixed:"):
            p = w.split(":")
            if p[1].isascii() and p[1].isdigit() and len(p[1]) <= 3 and int(p[1]) <= 255 and (len(p) == 2 or p[2:] == ["keep"]):
                return "fixed", 1, int(p[1]), len(p) == 3
        elif w in WORDS:
            return w, 1, 0, False
        elif w.endswith("16") and w[:-2] in WORDS:
            return w[:-2], 2, 0, False
    raise ValueError("a channel is dimmer, red, green, blue, white or strobe (with 16 for a coarse and fine pair), "
                     "or fixed:0 to fixed:255")


def _driver(v, what):
    if v is None:
        return None
    s = _dr.validate(v)
    if s["kind"] in ("clip", "transition"):
        raise ValueError(f"{what}: a light cannot follow a {s['kind']} driver")
    return s


def _area(v):
    if not isinstance(v, (list, tuple)) or len(v) != 4:
        raise ValueError("area is [x0, y0, x1, y1], each from 0 to 1")
    return [round(_num(x, 0.0, 1.0, "area"), 4) for x in v]


def clean_fixture(d):
    if not isinstance(d, dict):
        raise ValueError("a fixture is an object")
    t = _pick(d.get("type"), tuple(TYPES), "type")
    name = d.get("name") or TYPES[t][0]
    if not isinstance(name, str) or len(name) > 40 or not name.isprintable():
        raise ValueError("a name has at most 40 characters")
    out = dict(id=_int(d.get("id"), 1, 10 ** 6, "id"), name=name, type=t,
               universe=_int(d.get("universe", 1), 0, SACN_MAX, "universe"),
               address=_int(d.get("address", 1), 1, SLOTS, "address"))
    pixels = t in ("strip", "matrix")
    if t == "strip":
        out.update(pixels=_int(d.get("pixels", 60), 1, MAX_PIXELS, "pixels"))
    elif t == "matrix":
        out.update(width=_int(d.get("width", 16), 1, 256, "width"), height=_int(d.get("height", 16), 1, 256, "height"),
                   serpentine=_bool(d.get("serpentine", False), "serpentine"))
        if out["width"] * out["height"] > MAX_PIXELS:
            raise ValueError(f"a matrix has at most {MAX_PIXELS} pixels")
    elif t == "custom":
        ch = d.get("channels")
        if not isinstance(ch, list) or not 1 <= len(ch) <= MAX_CHANNELS:
            raise ValueError(f"channels is a list of 1 to {MAX_CHANNELS} channel words")
        for c in ch:
            parse_channel(c)
        out["channels"] = [c.strip().lower() for c in ch]
    if pixels:
        out["order"] = _pick(d.get("order", "rgb"), ORDERS, "order")
    colour = d.get("colour", "#ffffff")
    if not isinstance(colour, str) or not _COLOUR.match(colour):
        raise ValueError("colour looks like #ff8800")
    out.update(follow=_pick(d.get("follow", "picture"), ("picture", "colour"), "follow"),
               pick=_pick(d.get("pick", "average"), ("average", "dominant"), "pick"),
               area=_area(d.get("area", [0, 0.5, 1, 0.5] if t == "strip" else [0, 0, 1, 1])), colour=colour.lower(),
               level=_num(d.get("level", 1.0), 0.0, 1.0, "level"), gain=_num(d.get("gain", 1.0), 0.1, 8.0, "gain"),
               vivid=_num(d.get("vivid", 0.0 if pixels else VIVID), 0.0, 1.0, "vivid"), by=_driver(d.get("by"), "by"),
               smooth_ms=_int(d.get("smooth_ms", PIXEL_SMOOTH_MS if pixels else SMOOTH_MS), 0, 10000, "smooth_ms"),
               strobe=_num(d.get("strobe", 0.0), 0.0, 1.0, "strobe"), strobe_by=_driver(d.get("strobe_by"), "strobe_by"))
    return out


def layout(f):
    """The fixture's channels, parsed (not for strips and matrices)."""
    return [parse_channel(c) for c in (f["channels"] if f["type"] == "custom" else TYPES[f["type"]][1])]


def pixel_count(f):
    return f["pixels"] if f["type"] == "strip" else f["width"] * f["height"] if f["type"] == "matrix" else 0


def channel_count(f):
    return pixel_count(f) * len(f["order"]) if pixel_count(f) else sum(c[1] for c in layout(f))


def pixel_places(f):
    """[(universe, first channel from 1)] of every pixel."""
    size, u, a, out = len(f["order"]), f["universe"], f["address"], []
    for _ in range(pixel_count(f)):
        if a + size - 1 > SLOTS:
            u, a = u + 1, 1
        out.append((u, a))
        a += size
    return out


def spans(f):
    """[(universe, first channel, how many)] the fixture takes."""
    if not pixel_count(f):
        return [(f["universe"], f["address"], channel_count(f))]
    size, out = len(f["order"]), []
    for u, a in pixel_places(f):
        if out and out[-1][0] == u:
            out[-1][2] += size
        else:
            out.append([u, a, size])
    return [tuple(s) for s in out]


def check(fixtures, protocol):
    """ValueError when a fixture does not fit its universe, or two take the same channel."""
    lo, hi, name = (0, ARTNET_MAX, "Art-Net") if protocol == "artnet" else (1, SACN_MAX, "sACN")
    taken, unis = [], set()
    if len(fixtures) > MAX_FIXTURES:
        raise ValueError(f"at most {MAX_FIXTURES} fixtures")
    for f in fixtures:
        for u, a, n in spans(f):
            if not lo <= u <= hi:
                raise ValueError(f"{f['name']}: universe {u} does not exist in {name} ({lo} to {hi})")
            if a + n - 1 > SLOTS:
                raise ValueError(f"{f['name']} takes {n} channels from {a}, past channel 512 of universe {u}")
            for u2, a2, n2, other in taken:
                if u2 == u and a < a2 + n2 and a2 < a + n:
                    raise ValueError(f"{f['name']} would share channel {max(a, a2)} of universe {u} with {other}")
            taken.append((u, a, n, f["name"]))
            unis.add(u)
    if len(unis) > MAX_UNIVERSES:
        raise ValueError(f"at most {MAX_UNIVERSES} universes")


def next_free(fixtures, need, universe=1):
    """(universe, address) of the first gap of `need` channels, from `universe` on."""
    used = sorted(s for f in fixtures for s in spans(f))
    need = min(need, SLOTS)
    for u in range(universe, universe + MAX_UNIVERSES + 1):
        a = 1
        for _, a2, n2 in (s for s in used if s[0] == u):
            if a + need <= a2:
                break
            a = max(a, a2 + n2)
        if a + need - 1 <= SLOTS:
            return u, a
    raise ValueError("no free channels")


# ---------------------------------------------------------------- the output settings
def _ip(v, what):
    try:
        return ipaddress.IPv4Address(v if isinstance(v, str) else "")
    except ValueError:
        raise ValueError(what) from None


def _host(v):
    ip = _ip("127.0.0.1" if v == "localhost" else v, "the address looks like 192.168.1.50")
    if ip.is_multicast or ip.is_unspecified or str(ip) == "255.255.255.255":
        raise ValueError("that is not one device's address; choose broadcast or multicast to send to all")
    return str(ip)


def _cid(v):
    if not isinstance(v, str) or not _CID.match(v):
        raise ValueError("cid is 32 hex digits")
    return v


DEFAULTS = dict(enabled=False, protocol="artnet", mode="unicast", host="127.0.0.1", broadcast="255.255.255.255", port=0,
                bind="", rate=30, response="linear", priority=100, master=1.0, cid="")
_FIELDS = dict(
    enabled=lambda v: _bool(v, "enabled"), protocol=lambda v: _pick(v, ("artnet", "sacn"), "protocol"),
    mode=lambda v: _pick(v, ("unicast", "broadcast", "multicast"), "mode"), host=_host,
    broadcast=lambda v: str(_ip(v, "the broadcast address looks like 2.255.255.255")),
    port=lambda v: _int(v, 0, 65535, "port (0 = the protocol's own)"),
    bind=lambda v: "" if v == "" else str(_ip(v, "bind is one of this computer's addresses, or empty")),
    rate=lambda v: _int(v, 1, 40, "rate"), response=lambda v: _pick(v, ("linear", "curved"), "response"),
    priority=lambda v: _int(v, 0, 200, "priority"), master=lambda v: _num(v, 0.0, 1.0, "master"), cid=_cid)


def _mode_ok(c):
    if c["mode"] == "multicast" and c["protocol"] != "sacn":
        raise ValueError("multicast is for sACN; Art-Net sends to one address, or broadcasts")
    if c["mode"] == "broadcast" and c["protocol"] != "artnet":
        raise ValueError("broadcast is for Art-Net; sACN sends to one address, or multicasts")


def merge_config(cur, changes):
    """cur with the changes applied; ValueError (and nothing changes) for a bad one."""
    out = dict(cur)
    for k, v in changes.items():
        if k not in _FIELDS:
            raise ValueError(f"unknown field {str(k)[:32]!r}")
        out[k] = _FIELDS[k](v)
    if "mode" not in changes and out["protocol"] != cur["protocol"]:
        out["mode"] = "unicast"                      # sending to everyone is chosen each time, never carried over
    _mode_ok(out)
    return out


def clean_config(v):
    """The settings from untrusted JSON: a bad value is its default."""
    out = dict(DEFAULTS)
    for k, fn in _FIELDS.items():
        if isinstance(v, dict) and k in v:
            try:
                out[k] = fn(v[k])
            except ValueError:
                pass
    try:
        _mode_ok(out)
    except ValueError:
        out["mode"] = "unicast"
    if out["protocol"] == "sacn" and not out["cid"]:
        import uuid
        out["cid"] = uuid.uuid4().hex                # this Stage's sender id
    return out


def clean_setting(v):
    """The whole `lights` setting: the output settings, `fixtures` (those that are valid and fit) and `input`."""
    out = clean_config(v)
    kept, ids = [], set()
    raw = v.get("fixtures") if isinstance(v, dict) else None
    for f in raw if isinstance(raw, list) else []:
        try:
            f = clean_fixture(f)
            check(kept + [f], out["protocol"])
        except ValueError:
            continue
        if f["id"] not in ids:
            ids.add(f["id"])
            kept.append(f)
    out["fixtures"] = kept
    out["input"] = inlet.clean_input(v.get("input") if isinstance(v, dict) else None)
    return out
