"""`rig check`: about a minute that says whether the set-up is ready, in plain words, with one photo.

Each finding is ok, warn or fail, with what was seen and what to do about it. A fail means a scan would not work; a warn that
it works worse. Everything is measured from the projector's picture as the camera sees it, not asked from a driver."""
import json

import numpy as np

from . import light as L
from .capture import moved, blocks
from .room import Stop, grey

CELL = 64                     # projector px: enough to see which parts of the picture the camera misses
THROW, LENS_DROP = 0.9, 1.05  # a common short throw: distance / width, and the lens at the lower edge of the picture


class Report:
    def __init__(self, say=lambda line: None):
        self.items, self.say = [], say

    def add(self, name, state, seen, fix="", **numbers):
        self.items.append(dict(name=name, state=state, seen=seen, fix=fix if state != "ok" else "", numbers=numbers))
        self.say(f"[{state.upper():4}] {name}: {seen}" + (f"\n       -> {fix}" if fix and state != "ok" else ""))

    def state(self, name):
        return next((i["state"] for i in self.items if i["name"] == name), None)

    def worst(self):
        return max((i["state"] for i in self.items), key=("ok", "warn", "fail").index, default="fail")


def coarse(cam, white, black):
    """(px, py, ok) of a quick scan in CELL steps: the middle of the cell each camera pixel sees."""
    size = cam.light.size
    lit = white - black >= 14.0
    code, prev = {"x": 0, "y": 0}, {"x": 0, "y": 0}
    for axis, b, img, inv in L.gray_code(size, CELL):
        d = cam.photo(img, 2) - cam.photo(inv, 2)
        prev[axis] = prev[axis] ^ (d > 0).astype(np.int32)
        code[axis] = code[axis] | (prev[axis] << b)
        lit = lit & (np.abs(d) > 5.0)
    return (code["x"] + 0.5) * CELL, (code["y"] + 0.5) * CELL, lit


def missing(px, py, ok, size):
    """Words for the parts of the projector's picture that no camera pixel sees, and the share seen."""
    cols, rows = int(np.ceil(size[0] / CELL)), int(np.ceil(size[1] / CELL))
    n = np.zeros((rows, cols))
    i, j = (px[ok] // CELL).astype(int), (py[ok] // CELL).astype(int)
    good = (i < cols) & (j < rows)
    np.add.at(n, (j[good], i[good]), 1)
    seen = n >= 6
    out = []
    for name, part in (("left", seen[:, 0]), ("right", seen[:, -1]), ("top", seen[0]), ("bottom", seen[-1])):
        if part.mean() < 0.7:
            out.append(name)
    return out, float(seen.mean())


def offset(px, py, ok, size, camera, view=0.72):
    """How far the camera stands from the projector's lens, as a share of the distance to the wall. From how the wall's
    picture is skewed between the two, taking usual lenses for both: good to about a quarter."""
    import cv2
    ys, xs = np.nonzero(ok)
    k = np.random.default_rng(0).choice(len(xs), min(4000, len(xs)), replace=False)
    H, _ = cv2.findHomography(np.stack([xs[k] + 0.5, ys[k] + 0.5], 1).astype(np.float64), np.stack([px[ys[k], xs[k]], py[ys[k], xs[k]]], 1).astype(np.float64),
                              cv2.RANSAC, CELL * 0.75)
    if H is None:
        return None
    Kc = np.array([[view * camera[0], 0, camera[0] / 2], [0, view * camera[0], camera[1] / 2], [0, 0, 1]])
    Kp = np.array([[THROW * size[0], 0, size[0] / 2], [0, THROW * size[0], LENS_DROP * size[1]], [0, 0, 1]])
    s = np.linalg.svd(np.linalg.inv(Kp) @ H @ Kc, compute_uv=False)
    return float((s[0] - s[2]) / s[1])


def run(cam, report, native=None):
    """All checks with a Shooter. Returns dict(photo=RGB, ...) for saving; the report holds the findings."""
    d, c, clock = cam.light.display, cam.camera, cam.clock
    size = tuple(d.size)
    native = native or d.native()
    if native is None:
        report.add("projector", "ok", f"{size[0]} x {size[1]}; make sure this is what the projector itself has", size=size)
    elif size == tuple(native):
        report.add("projector", "ok", f"{d.name}, {size[0]} x {size[1]}, its own resolution", size=size)
    else:
        report.add("projector", "warn", f"{d.name} runs at {size[0]} x {size[1]}, its own resolution is {native[0]} x {native[1]}",
                   f"In Windows' display settings choose {native[0]} x {native[1]} for the projector, and 100 % scale.", size=size, native=native)

    m = d.measure(3.0)
    share = m["fps"] / d.refresh
    seen = f"{m['fps']:.0f} pictures a second of {d.refresh:.0f}, the slowest took {m['worst_ms']:.0f} ms"
    if share >= 0.92 and m["late"] < 0.05:
        report.add("smoothness", "ok", seen, **m)
    else:
        report.add("smoothness", "warn", seen, "The show would stutter on the projector. Close other programs (browsers with video, renders, other Stage windows), "
                   "plug the laptop's power in, and set Windows+P to Extend, not Duplicate. The scan itself still works.", **m)

    locks = c.lock()
    first = c.read()
    cam.look(0.7)
    fps = 1.0 / max(cam.frame_s, 1e-3)
    state = "ok" if fps >= 12 and min(c.size) >= 360 else "warn"
    report.add("camera", state, f"{c.name}, {c.size[0]} x {c.size[1]}, {fps:.0f} pictures a second",
               "Low light or a busy USB port slows a camera down. Plug it straight into the computer, and close programs that use it.", fps=fps, size=c.size)
    del first

    cam.light.show(L.flat(size, 110))                         # by the projector's own light: in the dark nobody is seen moving
    cam.look(0.5)
    still = cam.watch(2.0)
    if still < 0.004:
        report.add("stillness", "ok", "nothing moves", moving=still)
    else:
        report.add("stillness", "fail" if still > 0.05 else "warn", f"something moves in {still:.0%} of the view",
                   "Leave the picture, stop fans, and fix curtains and plants. Put the camera on something solid.", moving=still)

    cam.measure_delay()
    white, trouble = cam.expose()
    black = cam.photo(L.flat(size, 0), 2)
    span, lit = white - black, white - black >= 14.0
    if lit.mean() < 0.01:
        report.add("picture", "fail", "the camera does not see the projector's picture", "Point the camera at the wall the projector lights, and darken the room.")
        return dict(photo=first_photo(white), white=white, black=black)
    report.add("delay", "ok" if cam.delay < 0.6 else "warn", f"the camera shows a change {cam.delay * 1000:.0f} ms after the projector",
               "The scan waits that long for each picture, so it takes longer. Another USB port may help.", delay=cam.delay)

    burnt, middle = float((white[lit] >= 250).mean()), float(np.median(white[lit]))
    if burnt > 0.02:
        report.add("exposure", "fail" if burnt > 0.15 else "warn", f"{burnt:.0%} of the lit picture is burnt out" + (f" ({trouble})" if trouble else ""),
                   "Set the projector to its eco or low lamp mode, or move the camera back.", burnt=burnt, middle=middle)
    elif middle < 70:
        report.add("exposure", "warn", f"the lit picture is dark in the photo ({middle:.0f} of 255)" + (f" ({trouble})" if trouble else ""),
                   "Use a brighter projector mode, or a lighter surface.", burnt=burnt, middle=middle)
    else:
        report.add("exposure", "ok", f"bright and not burnt out ({middle:.0f} of 255)", burnt=burnt, middle=middle)

    # A camera that still adjusts itself changes the unlit surroundings when the projector goes from black to white
    dark = ~lit
    drift = float(np.median(black[dark]) - np.median(white[dark])) if dark.mean() > 0.03 else 0.0
    loose = [k.replace("_", " ") for k, v in locks.items() if v != "locked"]
    if drift > 6.0:
        report.add("camera settings", "fail", "the camera keeps changing its own exposure", "In the camera's own app switch automatic exposure off, or use another camera.",
                   drift=drift, locks=locks)
    elif "exposure" in loose:
        report.add("camera settings", "warn", "the camera would not confirm a fixed exposure, though none was seen changing", "Keep an eye on the photos.", drift=drift, locks=locks)
    else:
        report.add("camera settings", "ok", "exposure stays fixed" + (f" ({', '.join(loose)} cannot be fixed on this camera)" if loose else ""), drift=drift, locks=locks)

    amb, con = float(np.median(black[lit])), float(np.median(span[lit]))
    if con < 25 or amb > 130:
        report.add("darkness", "fail", f"the room is too bright: black shows as {amb:.0f}, white as {middle:.0f} of 255", "Switch the lights off and close the curtains.", black=amb, contrast=con)
    elif amb > 70 or con < 60:
        report.add("darkness", "warn", f"some room light: black shows as {amb:.0f}, white as {middle:.0f} of 255", "Darker is better: lights off, curtains closed, laptop screen dimmed.",
                   black=amb, contrast=con)
    else:
        report.add("darkness", "ok", f"dark enough: black shows as {amb:.0f}, white as {middle:.0f} of 255", black=amb, contrast=con)

    cam.light.show(L.flat(size, 200))
    cam.look(cam.delay + 0.1)
    rows = []
    for _ in range(6):
        g = grey(c.read().img)
        rows.append(np.where(lit, g, 0).sum(1) / np.maximum(lit.sum(1), 1))
    rows = np.array(rows)[:, lit.sum(1) > 40]
    band = float(np.median(rows.std(0) / np.maximum(rows.mean(0), 1))) if rows.size else 0.0
    if band > 0.02:
        report.add("bands", "warn", f"bands run through the photo ({band:.1%})", "The projector's colour wheel shows at this short exposure. Dim the projector (eco mode) so that the "
                   "exposure can be longer. The scan averages more pictures meanwhile.", band=band)
        cam.average = max(cam.average, 8)
    else:
        report.add("bands", "ok", "no flicker between photos", band=band)

    px, py, ok = coarse(cam, white, black)
    gone, share = missing(px, py, ok, size)
    h, w = lit.shape
    out = [n for n, v in (("left", lit[:, :3]), ("right", lit[:, -3:]), ("top", lit[:3]), ("bottom", lit[-3:])) if v.mean() > 0.02]
    side = dict(left="to the left", right="to the right", top="up", bottom="down")
    if gone or share < 0.85:
        where = " and ".join(gone) if gone else "middle (shadows?)"
        report.add("view", "fail" if share < 0.6 else "warn", f"the camera sees {share:.0%} of the projector's picture; missing: {where}",
                   (f"Turn the camera {side[out[0]]}, or move it back. " if out else "") + "Parts the camera cannot see cannot be mapped automatically.", share=share, missing=gone)
    elif out:
        report.add("view", "warn", f"the projector's picture runs out of the photo at the {' and '.join(out)}", f"Turn the camera {side[out[0]]}, or move it back, until there is a dark "
                   "margin all round.", share=share, missing=out)
    elif lit.mean() < 0.12:
        report.add("view", "warn", f"the picture fills only {lit.mean():.0%} of the photo", "Move the camera closer, so that the projector's picture nearly fills its view.", share=share, fills=float(lit.mean()))
    else:
        report.add("view", "ok", f"the camera sees the whole picture, which fills {lit.mean():.0%} of the photo", share=share, fills=float(lit.mean()))

    sharp = {}
    for width in (4, 32):
        a = cam.photo(L.stripes(size, width), 4)
        b = cam.photo(255 - L.stripes(size, width), 4)
        sharp[width] = float(np.percentile(np.abs(a - b)[ok] / np.maximum(span[ok], 1), 75)) if ok.any() else 0.0
    focus = sharp[4] / max(sharp[32], 0.05)
    words = f"stripes of 4 pixels keep {focus:.0%} of their contrast"
    if focus >= 0.45:
        report.add("focus", "ok", words, focus=focus)
    else:
        report.add("focus", "fail" if focus < 0.12 else "warn", words, "Look at the wall: if the projector's stripes are soft, turn its focus ring. If they are sharp, the camera is "
                   "out of focus or too far away.", focus=focus)

    b = offset(px, py, ok, size, (w, h)) if ok.sum() > 500 else None
    if b is None:
        report.add("angle", "warn", "the camera's place could not be worked out", "Check the other points first.")
    else:
        words = f"camera about {b * 100:.0f} cm from the lens for each metre to the wall"
        if b < 0.12:
            report.add("angle", "warn", words, "Move the camera further to the side, at least 25 cm for every metre: seen from the projector's own place, bumps cannot be told from "
                       "flat wall. (The picture can still be made straight for the camera.)", offset=b)
        elif b > 1.1:
            report.add("angle", "warn", words, "Move the camera closer to the projector: at a steep angle bumps hide parts of the wall.", offset=b)
        else:
            report.add("angle", "ok", words, offset=b)

    cam.light.black()
    again = blocks(cam.photo(L.flat(size, 255), 2))
    if moved(again, blocks(white)) > 0.02:
        report.add("steadiness", "fail", "the picture moved, or its light changed, during the check", "Nothing may touch the projector or the camera. Screw or tape them down, then check again.")
    else:
        report.add("steadiness", "ok", "nothing moved during the check")
    cam.light.black()
    return dict(photo=first_photo(white), white=white, black=black, lit=lit, ok=ok)


def first_photo(white):
    g = np.clip(white, 0, 255).astype(np.uint8)
    return np.repeat(g[..., None], 3, axis=2)


def save(folder, report, seen, seconds, version):
    """check.json, and check.jpg: the photo with the area the camera can use outlined, and the findings under it."""
    import cv2
    img = seen["photo"].copy()
    if "ok" in seen:
        found, _ = cv2.findContours(cv2.morphologyEx(seen["ok"].astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, [f for f in found if cv2.contourArea(f) > 400], -1, (60, 255, 90), 2)
    h, w = img.shape[:2]
    pad = np.full((24 + 24 * len(report.items), w, 3), 24, np.uint8)
    colour = dict(ok=(120, 230, 130), warn=(255, 205, 80), fail=(255, 110, 100))
    for k, i in enumerate(report.items):
        cv2.putText(pad, f"{i['state'].upper():5} {i['name']}: {i['seen']}"[:int(w / 8.2)], (10, 28 + 24 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.48, colour[i["state"]], 1, cv2.LINE_AA)
    cv2.imwrite(str(folder / "check.jpg"), np.vstack([img, pad])[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
    text = json.dumps(dict(result=report.worst(), seconds=round(seconds, 1), code=version, findings=report.items), indent=1, default=_plain)
    (folder / "check.json").write_text(text, encoding="utf-8")


def _plain(v):
    return v.item() if hasattr(v, "item") else list(v)


def check(cam, folder, version="", say=print):
    """Run, say and save it. Returns the Report. A device that fails ends the check with that as its finding."""
    report, t0, seen = Report(say), cam.clock.now(), None
    try:
        seen = run(cam, report)
    except Stop as ex:
        report.add(ex.kind, "fail", str(ex), "Fix this first, then check again.")
        if ex.kind not in ("display", "camera"):
            cam.light.black()
    if seen is None:
        seen = dict(photo=np.zeros((360, 640, 3), np.uint8))
    save(folder, report, seen, cam.clock.now() - t0, version)
    return report
