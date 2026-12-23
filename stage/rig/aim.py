"""Which way to turn the camera, from what it sees now.

The projector's light also reaches the ceiling and the floor by way of the wall, so "bright at the edge of the photo" does not mean
that the picture is cut off there. Only what the projector lights itself counts: fine stripes swing strongly on it, and hardly at
all on what is lit by the room."""
import numpy as np

DIRECT = 0.2                   # of the full swing from black to white
EDGE = 0.02                    # share of a photo's edge the picture must touch to be called cut off there
OPPOSITE = dict(left="right", right="left", top="bottom", bottom="top")
TURN = dict(left="to the left", right="to the right", top="up", bottom="down")


def direct(swing, span, least=14.0):
    """Mask of what the projector lights itself: `swing` is the difference between a stripe picture and its inverse."""
    return (span >= least) & (np.abs(swing) > DIRECT * np.maximum(span, 1.0))


def grown(mask, by=5):
    """Stripes are black where they cross zero: close those lines."""
    import cv2
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((by, by), np.uint8)).astype(bool)


def advise(px, py, ok, lit, size, cell=64):
    """dict(share, missing: sides of the projector's picture, out: sides of the photo it runs over, hidden: missing sides that lie inside the
    photo, turn: words for the camera or "", words). `lit` is the directly lit part of the photo."""
    import cv2
    h, w = ok.shape
    cols, rows = int(np.ceil(size[0] / cell)), int(np.ceil(size[1] / cell))
    i, j = np.clip(px[ok] / cell, 0, cols - 1).astype(int), np.clip(py[ok] / cell, 0, rows - 1).astype(int)
    seen = np.bincount(j * cols + i, minlength=rows * cols).reshape(rows, cols) >= 6
    share = float(seen.mean())
    missing = [n for n, part in (("left", seen[:, 0]), ("right", seen[:, -1]), ("top", seen[0]), ("bottom", seen[-1])) if part.mean() < 0.7]
    e = max(3, w // 400)
    out = [n for n, part in (("left", lit[:, :e]), ("right", lit[:, -e:]), ("top", lit[:e]), ("bottom", lit[-e:])) if part.mean() > EDGE]
    # where in the photo the missing cells would be: carried on from what is seen (roughly, a room is no plane, but the side is clear)
    beyond, hidden = dict.fromkeys(TURN, 0), []
    ys, xs = np.nonzero(ok)
    if len(xs) > 200 and not seen.all():
        k = np.random.default_rng(0).choice(len(xs), min(3000, len(xs)), replace=False)
        H, _ = cv2.findHomography(np.stack([px[ys[k], xs[k]], py[ys[k], xs[k]]], 1).astype(np.float64), np.stack([xs[k] + 0.5, ys[k] + 0.5], 1).astype(np.float64),
                                  cv2.RANSAC, 0.03 * w)
        if H is not None:
            r, c = np.nonzero(~seen)
            q = np.concatenate([(c[:, None] + 0.5) * cell, (r[:, None] + 0.5) * cell, np.ones((len(r), 1))], 1) @ H.T
            q = q[:, :2] / q[:, 2:]
            fell = np.zeros(len(q), bool)
            for n, m in (("left", q[:, 0] < 0), ("right", q[:, 0] > w), ("top", q[:, 1] < 0), ("bottom", q[:, 1] > h)):
                beyond[n], fell = int(m.sum()), fell | m
            on_side = dict(left=c == 0, right=c == cols - 1, top=r == 0, bottom=r == rows - 1)
            hidden = [n for n in missing if on_side[n].any() and fell[on_side[n]].mean() < 0.5]
    few = 0.02 * rows * cols
    over = [n for n in TURN if (beyond[n] > few and n in out) or beyond[n] > 3 * few]
    turn = ""
    if over:
        both = [n for n in over if OPPOSITE[n] in over]
        one = [n for n in over if n not in both]
        turn = "Move the camera back, away from the wall" if both else ""
        if one:
            turn += (", and turn it " if turn else "Turn the camera ") + " and ".join(TURN[n] for n in one)
        turn += "."
    words = f"the camera sees {share:.0%} of the projector's picture"
    if over:
        words += f"; it runs out of the photo at the {' and '.join(over)}"
    if hidden:
        words += f"; its {' and '.join(hidden)} is inside the photo but cannot be read: something hides it, or it falls on something very dark or shiny"
    return dict(share=share, missing=missing, out=over, touches=out, hidden=hidden, turn=turn, words=words)
