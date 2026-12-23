"""`rig show MAP.json`: put a whole mapping on the wall, photograph it, and measure whether each surface lies where the scan says.

    colours.jpg     every surface in its colour       grid.jpg     a grid and a circle through every surface
    N-name.jpg      one surface alone, white; compared with where the session's last scan sees those projector pixels:
                    hit    share of the surface's place in the photo that is lit
                    spill  share of the rest of the readable picture that is lit though it should not be"""
import json

import numpy as np

from ..mapping import cutout as K
from . import light as L
from .night import grid_card

LIT, NOT = 0.4, 0.25           # of the surface's own usual light
MARGIN = 10.0                  # projector px round an outline that count for neither


def load(path):
    """(surfaces, size) of a map file: {"size": [w, h], "surfaces": [...]} as Stage's mapping has them. ValueError when it is not one."""
    from ..mapping import surfaces as S
    try:
        d = json.loads(open(path, encoding="utf-8").read())
        size = (int(d["size"][0]), int(d["size"][1]))
        c = S.validate_cmd(dict(cmd="surf", op="replace", surfaces=d["surfaces"]))
    except (OSError, KeyError, TypeError, IndexError, ValueError) as ex:
        raise ValueError(f"{path} is not a map file: {ex}") from None
    return c["surfaces"], size


def store(surfaces, size):
    from ..mapping.outputs import MappingStore
    st = MappingStore(None, program_size=(1280, 720))
    st.attach_output(None, size)
    st.command(dict(cmd="surf", op="replace", surfaces=surfaces))
    return st


def colours(surfaces, size):
    """Every surface filled in its colour with a white outline, as the projector's picture."""
    import cv2
    img = np.zeros((size[1], size[0], 3), np.uint8)
    for s in surfaces:
        img[_area(s, size)] = [int(200 * c) for c in s["color"]]
        cv2.polylines(img, [np.rint(np.array(q) * 16 - 8).astype(np.int32) for q in _lines(s)], True, (255, 255, 255), 2, cv2.LINE_AA, 4)
    return img


def _lines(s):
    return s["cut"]["rings"] if K.active(s) else [s["mask"] or s["corners"]]


def _area(s, size):
    """What a surface covers, as a mask of projector pixels."""
    return K.raster(dict(rings=_lines(s)), size, size)[::-1] > 127


def _edged(got, off, wide=61):
    """Light that falls where it should not, without what a lit wall throws back into the room: that lies smoothly over everything, while
    light that misses its surface has an edge."""
    import cv2
    m = off.astype(np.float32)
    n = cv2.blur(m, (wide, wide))
    smooth = cv2.blur(np.minimum(got, 2.0).astype(np.float32) * m, (wide, wide)) / np.maximum(n, 1e-3)
    # once more without what stands out, so that a real spill does not hide itself in its own surroundings
    calm = m * (got < 1.5 * smooth + 0.05)
    n = cv2.blur(calm, (wide, wide))
    return got - np.where(n > 0.02, cv2.blur(got.astype(np.float32) * calm, (wide, wide)) / np.maximum(n, 1e-3), smooth)


def score(photo, dark, scan, surface, over=()):
    """dict(hit, spill, cells) of one surface shown alone in white. `over`: the surfaces lying on it, which count for neither."""
    import cv2
    w, h = scan["size"]
    inside = _area(surface, (w, h)).astype(np.uint8)
    k = np.ones((int(2 * MARGIN) + 1,) * 2, np.uint8)
    core, wide = cv2.erode(inside, k, borderValue=1), cv2.dilate(inside, k)
    if core.sum() < 0.1 * inside.sum():                                 # a thin leaf has no core at this margin
        core = cv2.erode(inside, np.ones((5, 5), np.uint8), borderValue=1)
    for other in over:
        core[_area(other, (w, h))] = 0
    ok = scan["ok"]
    x, y = np.clip(scan["px"], 0, w - 1).astype(int), np.clip(scan["py"], 0, h - 1).astype(int)
    here, off = ok & (core[y, x] > 0), ok & (wide[y, x] == 0)
    full = np.maximum(scan["white"] - scan["black"], 8.0)
    got = np.clip(photo - dark, 0, None) / full
    if here.sum() < 30:
        return dict(hit=None, spill=None, photo_px=int(here.sum()))
    # how bright the surface is where it is lit: from the brightest pixels, half as many as it should have, wherever they are
    usual = max(float(np.median(np.partition(got[ok], -max(int(here.sum()) // 2, 1))[-max(int(here.sum()) // 2, 1):])), 0.05)
    return dict(hit=round(float((got[here] > LIT * usual).mean()), 4), spill=round(float((_edged(got, off)[off] > NOT * usual).mean()), 4) if off.any() else 0.0,
                photo_px=int(here.sum()), strength=round(usual, 3))


def show(cam, draw, surfaces, folder, scan=None, hold=15.0, say=print):
    """Show and photograph everything with a Shooter. Returns the report, also written as report.json."""
    import cv2
    size, whole = tuple(cam.light.size), store(surfaces, tuple(cam.light.size))

    def keep(name, p):
        out = np.clip(np.rint(p), 0, 255).astype(np.uint8)
        cv2.imwrite(str(folder / name), out if out.ndim == 2 else out[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
    keep("colours.jpg", cam.photo(colours(surfaces, size), colour=True))
    say(f"The map is on the wall in its colours; it stays for {hold:.0f} seconds.")
    cam.light.display.hold(hold)
    keep("grid.jpg", cam.photo(draw(whole, grid_card((1280, 720)), size), colour=True))
    cam.light.display.hold(min(hold, 5.0))
    dark = cam.photo(L.flat(size, 0))
    out = []
    for n, s in enumerate(surfaces, 1):
        p = cam.photo(draw(store([s], size), np.full((720, 1280), 255, np.uint8), size))
        keep(f"{n:02d}.jpg", p)
        r = dict(name=s["name"])
        if scan is not None:
            r.update(score(p, dark, scan, s, surfaces[n:]))
        out.append(r)
        say(f"{s['name']}: " + ("photographed" if r.get("hit") is None else f"{r['hit']:.0%} of its place is lit, {r['spill']:.1%} of the rest"))
    cam.light.black()
    (folder / "report.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out
