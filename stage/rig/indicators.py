"""The seven lights of the Picture check, worked out from three still photos (stage.rig.picture.check's: dark, even grey, coded squares) and, where there is one, the last scan.

    read(dark, even, coded, size, scan, stirred)      dict(lights=[...], arrows=[...], fit=...)
    a light: dict(name, title, state: good | look | stop | none, words: one plain sentence, what to do included, numbers)

Every sentence is made here and nowhere else: the panel, the assistant, agents and the command line all say the same. No network, no model, no account."""
import numpy as np

from . import picture as P

TITLES = dict(light="Projector on", whole="Whole picture seen", way="Nothing in the way", dark="Room dark enough", sharp="Sharp", fits="Map fits", webcam="Webcam where it was")
NAMES = tuple(TITLES)
WORST = ("none", "good", "look", "stop")
SCAN_S = 70                    # a scan from one place, measured on a real wall
LIT = 12.0                     # grey levels the even grey must bring
UNREAD = 0.05                  # share of the picture: so many squares on plain wall must be gone before that alone counts as something in the way
ELSEWHERE = 0.15               # of the photo's width: a webcam moved further than this sees other sides of things
SOFT, BLURRED = 0.45, 0.30     # of the contrast that the finest part of the squares keeps. A sharp picture on a real wall, by a laptop's webcam: 0.59
CHANGED = 0.13                 # on the logarithmic scale of a projector's view: about twice or half the light
TILT = dict(top=("up", "tilt the laptop's screen back a little"), bottom=("down", "tilt the laptop's screen forward a little"),
            left=("left", "turn the laptop a little to the left"), right=("right", "turn the laptop a little to the right"))


def light(name, state, words, **numbers):
    return dict(name=name, title=TITLES[name], state=state, words=words, numbers=numbers)


def worst(lights):
    """The state of the whole: the worst of all; none while nothing was checked. A webcam that was moved is said, but it harms nothing on the wall."""
    w = max(("good" if x["name"] == "webcam" and x["state"] == "look" else x["state"] for x in lights), key=WORST.index, default="none")
    return "none" if w == "good" and any(x["name"] == "fits" and x["state"] == "none" for x in lights) else w      # not known is not good


def _grid(got):
    """Which coded squares were read: bool (rows, cols), and where each square would be in the photo (rows, cols, 2), carried on from those that were."""
    import cv2
    lay = got.layout
    seen = np.zeros(lay.count, bool)
    seen[got.ids] = True
    at, c = lay.corners(np.arange(lay.count)).mean(1), got.photo.mean(1)
    H, _ = cv2.findHomography(at[got.ids], c, cv2.RANSAC, 0.02 * got.shape[0])
    where = P._go(H, at) if H is not None else np.full((lay.count, 2), np.nan)
    where[got.ids] = c
    return seen.reshape(lay.rows, lay.cols), where.reshape(lay.rows, lay.cols, 2)


def _whole(got):
    seen, at = _grid(got)
    w, h = got.shape
    inside = (at[..., 0] > 0) & (at[..., 0] < w) & (at[..., 1] > 0) & (at[..., 1] < h)
    few = 0.012 * seen.size
    over = dict(left=at[..., 0] <= 0, right=at[..., 0] >= w, top=at[..., 1] <= 0, bottom=at[..., 1] >= h)
    out = [n for n, m in over.items() if m.sum() > few]
    share = float((inside | seen).mean())
    if share < 0.5:
        return light("whole", "stop", "Less than half of the picture is in the webcam's view. Move the laptop back, or turn it towards the picture.", share=round(share, 2)), [TILT[n][0] for n in out] or ["back"]
    if not out:
        return light("whole", "good", "The webcam sees the whole picture.", share=round(share, 2)), []
    names = " and ".join(out)
    if ("left" in out and "right" in out) or ("top" in out and "bottom" in out):
        return light("whole", "look", f"The picture is cut off at the {names}. Move the laptop back a little.", share=round(share, 2)), ["back"]
    return (light("whole", "look", f"The picture is cut off at the {names}. " + " and ".join(TILT[n][1] for n in out)[0].upper() + " and ".join(TILT[n][1] for n in out)[1:] + ".", share=round(share, 2)),
            [TILT[n][0] for n in out])


def _crisp(got, photo, dark):
    """How much of its contrast the finest part of the squares keeps, 0..1: the black rim, one module wide, beside the white round it. Blur of projector and webcam together."""
    import cv2
    g, q, out = (photo.astype(np.float32) - dark), got.photo, []
    o = q.mean(1)
    across = 8.0                                                               # modules from rim to rim: the rim is the outermost, the white begins beyond it
    for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
        for f in (0.3, 0.5, 0.7):
            m = q[:, a] * (1 - f) + q[:, b] * f
            n = (q[:, a] + q[:, b]) / 2 - o                                      # half a square, outwards
            rim, white = ((m + n * k / (across / 2)).astype(np.float32) - 0.5 for k in (-0.5, 0.5))
            x, y = (cv2.remap(g, p[:, :1], p[:, 1:], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0] for p in (rim, white))
            good = y > LIT / 2
            out.append(((y - x) / np.maximum(y, 1))[good])
    out = np.concatenate(out)
    return float(np.median(out)) if len(out) >= 60 else None


def _new_things(scan, fit, size):
    """(share of the picture, where) of the largest place that gives back quite another light than at the scan; the old picture is first laid where it is now."""
    import cv2
    a, ka = P.projector_view(scan, 240)
    b, kb = P.projector_view(fit["view"], 240)
    k = size[0] / 240.0
    if fit["turn"] is not None:
        S = np.diag([k, k, 1.0])
        M = np.linalg.inv(S) @ np.array(fit["turn"]) @ S
        a = cv2.warpPerspective(a, M, a.shape[::-1], flags=cv2.INTER_LINEAR)
        ka = cv2.warpPerspective(ka.astype(np.uint8), M, a.shape[::-1], flags=cv2.INTER_NEAREST) > 0
    both = ka & kb
    if both.mean() < 0.1:
        return 0.0, ""
    d = np.where(both, b - a - np.median((b - a)[both]), 0)
    changed = cv2.morphologyEx((np.abs(d) > CHANGED).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    # squares that cannot be read say something only where they should be easy: on what was plain and bright. On leaves, wood and dark things they are often lost
    s = cv2.GaussianBlur(a, (0, 0), 1.5)
    plain = cv2.erode(((np.hypot(cv2.Sobel(s, cv2.CV_32F, 1, 0, scale=1 / 8), cv2.Sobel(s, cv2.CV_32F, 0, 1, scale=1 / 8)) < 0.012) & (s > 0.55) & ka).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    gone = cv2.morphologyEx((plain & ~cv2.dilate(kb.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    m, lab, st, _ = cv2.connectedComponentsWithStats(gone)               # a few unread squares are nothing: a person or a chair takes more
    gone = np.isin(lab, [i for i in range(1, m) if st[i, cv2.CC_STAT_AREA] > UNREAD * gone.size]).astype(np.uint8)
    n, _, stats, mid = cv2.connectedComponentsWithStats(cv2.morphologyEx(changed | gone, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)))
    if n < 2:
        return 0.0, ""
    j = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y = mid[j][0] / a.shape[1], mid[j][1] / a.shape[0]
    where = " ".join(p for p in ("upper" if y < 1 / 3 else "lower" if y > 2 / 3 else "", "left" if x < 1 / 3 else "right" if x > 2 / 3 else "") if p)
    return float(stats[j, cv2.CC_STAT_AREA]) / a.size, where or "middle"


def read(dark, even, coded, size, scan=None, stirred=False):
    """All lights. stirred: something moved while the pictures were taken."""
    span = np.asarray(even, np.float32) - dark
    lit = span > LIT
    lights, arrows = [], []
    if lit.mean() < 0.01:
        lights.append(light("light", "stop", "No light arrives. Is the projector on, and does the webcam point at its picture?"))
        lights += [light(n, "none", "Not checked: first the light must arrive.") for n in NAMES[1:]]
        return dict(lights=lights, arrows=[], fit=None)
    lights.append(light("light", "good", "The projector's light arrives.", share=round(float(lit.mean()), 2)))
    fit = P.answer(scan, dark, even, coded, size)
    amb, con = float(np.median(np.asarray(dark)[lit])), float(np.median(span[lit]))
    if amb > 110 or con < 1.2 * LIT:
        darkness = light("dark", "stop", "The room is too bright to measure or to see a picture: lights off, curtains closed.", black=round(amb), light=round(con))
    elif amb > 45 or amb > 0.6 * con:
        darkness = light("dark", "look", "There is some light in the room: the picture will look pale. Darker is better.", black=round(amb), light=round(con))
    else:
        darkness = light("dark", "good", "The room is dark enough.", black=round(amb), light=round(con))
    got = fit["read"]
    if got is None:
        lights.append(light("whole", "stop", "The test picture could not be read. Point the webcam at the whole picture, turn the focus ring until it is sharp, and move nothing for ten seconds."))
        lights += [light("way", "look" if stirred else "none", "Something moves in the picture: wait until it is still, then check again." if stirred else "Not checked."), darkness]
        lights += [light(n, "none", "Not checked: the test picture could not be read.") for n in ("sharp", "fits", "webcam")]
        return dict(lights=lights, arrows=[], fit=fit)
    whole, arrows = _whole(got)
    lights.append(whole)

    much, where = _new_things(scan, fit, size) if scan is not None and (fit["moved"] is False or fit["turn"] is not None) else (0.0, "")
    if stirred:
        lights.append(light("way", "look", "Something moves in the picture. Step aside, or wait until it is still, then check again."))
    elif scan is not None and (fit["webcam"] or 0) > ELSEWHERE * np.asarray(even).shape[1]:
        lights.append(light("way", "none", "Not checked: the webcam looks from quite another place than at the scan, and everything looks different from there."))
    elif scan is None or fit["moved"] is None or (fit["moved"] and fit["turn"] is None):
        lights.append(light("way", "none", "Nothing moves. Whether something new stands in the light cannot be told without a scan to compare with." if scan is None else "Not checked: first it must be known where the picture lies."))
    elif much > 0.02:
        lights.append(light("way", "look", f"Something in the {where} of the picture is not as it was at the scan. Take it away, or step aside; if it stays there, scan again.", share=round(much, 3)))
    else:
        lights.append(light("way", "good", "Nothing stands in the light that was not there at the scan.", share=round(much, 3)))
    lights.append(darkness)

    keeps = _crisp(got, coded, dark)
    if keeps is None:
        lights.append(light("sharp", "none", "Not checked: too few edges were seen."))
    elif keeps < BLURRED:
        lights.append(light("sharp", "stop", "The picture is blurred. Turn the projector's focus ring until the squares are crisp on the wall. If they are crisp, the webcam is the blurred one.", keeps=round(keeps, 2)))
    elif keeps < SOFT:
        lights.append(light("sharp", "look", "The picture is a little soft. Look at the wall: if it is soft there too, turn the projector's focus ring.", keeps=round(keeps, 2)))
    else:
        lights.append(light("sharp", "good", "The picture is sharp.", keeps=round(keeps, 2)))

    again = f"scan again: about {SCAN_S} seconds, with slowly changing stripes"
    d = fit["typical"]
    if scan is None:
        lights.append(light("fits", "none", f"Not checked: there is no scan of this room yet. To have one, scan: about {SCAN_S} seconds, with slowly changing stripes."))
    elif fit["moved"] is None:
        lights.append(light("fits", "none", f"Cannot be told: too little of the room was found again. Look at the wall, or {again}. The lights for the projector, the view, the darkness and the sharpness "
                                            "do not depend on it and count.", agree=fit["agree"], of=fit["of"]))
    elif not fit["moved"]:
        lights.append(light("fits", "good", fit["words"], typical=d, agree=fit["agree"], of=fit["of"]))
    elif fit["turn"] is None:
        lights.append(light("fits", "stop" if d > 8 else "look", f"The picture lies about {d:.0f} projector pixels too far {fit['way'] or 'aside'}. How exactly to put it back only a scan can tell: press \"Scan and put back\", about {SCAN_S} seconds, "
                            "with slowly changing stripes.", typical=d, worst=fit["worst"], way=fit["way"], agree=fit["agree"], of=fit["of"], unsure=fit["unsure"]))
    else:
        lights.append(light("fits", "stop" if d > 8 else "look", f"The picture lies {d:.0f} projector pixels too far {fit['way'] or 'aside'}. \"Fix it\" puts it back.", typical=d, worst=fit["worst"], way=fit["way"], agree=fit["agree"], of=fit["of"]))
    if fit["moved"] is None:
        lights.append(light("webcam", "none", "Not checked: there is nothing to compare with."))
    elif fit["who"] in ("camera", "both"):
        lights.append(light("webcam", "look", "The webcam has moved since the scan. That alone changes nothing on the wall; only a new scan needs it to stand still.", moved=fit["webcam"]))
    else:
        lights.append(light("webcam", "good", "The webcam stands where it stood at the scan.", moved=fit["webcam"]))
    return dict(lights=lights, arrows=arrows, fit=fit)
