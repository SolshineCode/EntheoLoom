"""Made-up camera pictures of hands, for the tests of Live hands: Stage's own sculpted hand, posed, coloured like skin and drawn by the processor. The true pose is known, and no
picture of a person is needed.

    picture([(pose, side, turn, at, size), ...])   a BGR picture as a webcam would give it (not mirrored)"""
import cv2
import numpy as np

from stage.mapping import hands as H


def posed(pose):
    """(points, normals) of the skin for the 17 numbers of a pose, in cm: x to the little finger (a right hand), y to the fingers, z out of the back."""
    v, tri = H.skin()
    v = v.copy()
    b = H.bones(np.r_[pose[:16], 0.0, 0.0, pose[16]])[0]
    m = np.einsum("nk,nkij->nij", v[:, 12:16], b[v[:, 8:12].astype(int)])
    p = np.einsum("nij,nj->ni", m, np.c_[v[:, :3], np.ones(len(v))])[:, :3]
    n = np.einsum("nij,nj->ni", m[:, :3, :3], v[:, 3:6])
    return p, n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9), tri


def picture(hands, size=(640, 360), light=1.0, noise=2.0, seed=1, skin=(120, 160, 215)):
    """hands: (pose, side "right" or "left", turn 3 x 3, (x, y) of the wrist 0..1, y down, length of the hand in pictures' heights). turn: from the hand's axes to the camera's
    (x right in the picture, y up, z towards the camera); for a left hand the hand is mirrored first."""
    w, h = size
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    img = (np.stack([60 + 25 * xx / w, 62 + 20 * yy / h, 66 + 18 * (xx + yy) / (w + h)], -1)).astype(np.float32)
    for pose, side, turn, at, big in hands:
        p, n, tri = posed(pose)
        keep = p[:, 1] > -24
        flip = np.array([-1.0 if side == "left" else 1.0, 1, 1])
        p, n = (p * flip) @ np.asarray(turn, float).T, (n * flip) @ np.asarray(turn, float).T
        k = big * h / H.LONG
        dist = 60.0
        f = dist / (dist - p[:, 2])
        xy = np.stack([at[0] * w + k * p[:, 0] * f, at[1] * h - k * p[:, 1] * f], 1)
        lamp = np.array([0.35, 0.55, 0.76])
        shade = np.clip(0.38 + 0.62 * np.clip(n @ lamp, 0, 1), 0, 1)
        t = tri[keep[tri].all(1)]
        t = t[np.argsort(p[t, 2].mean(1))]
        a, b, c = (xy[t[:, i]] for i in range(3))
        cross = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
        t = t[np.abs(cross) > 1e-6]
        front = n[t].mean(1)[:, 2] > -0.15
        for q, s in zip(t[front], shade[t[front]].mean(1)):
            cv2.fillConvexPoly(img, np.round(xy[q] * 16).astype(np.int32), [float(x * s) for x in skin], cv2.LINE_AA, 4)
    img = cv2.GaussianBlur(img, (3, 3), 0) * light + rng.normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def turn(x=0.0, y=0.0, z=0.0):
    """3 x 3 from degrees: first about x, then y, then z (the camera's axes)."""
    a, b, c = np.radians([x, y, z])
    X = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    Y = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    Z = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return Z @ Y @ X


PALM = np.diag([-1.0, 1.0, -1.0])                    # fingers up, the palm to the camera


def pose(thumb, index, middle, ring, little, spread=0.5, against=0.0):
    """17 numbers, as stage.livehands.retarget.Fit.pose."""
    return np.r_[np.repeat([thumb, index, middle, ring, little], 3), spread, against].astype(float)


POSES = dict(open=pose(0, .05, .05, .05, .05, .9), fist=pose(.7, 1.15, 1.15, 1.15, 1.15, .5, .5), point=pose(.7, .05, 1.15, 1.15, 1.15, .5, .5), rest=pose(.3, .16, .2, .27, .36))


def touching(finger, others=0.05):
    """17 numbers: the drawn hand with the thumb's tip on one fingertip (1 the index finger .. 4 the little one). Searched for at random, so it does not lean on the code it tests."""
    from stage.livehands.retarget import joints
    rng = np.random.default_rng(finger)
    best, off = None, 9e9
    centre, wide = np.r_[0.4, 0.4, 0.3, 0.5, 0.5, 0.4, 0.3, 0.25 * finger], 0.5
    for _ in range(14):
        v = np.clip(centre + rng.normal(0, wide, (500, 8)), 0, 1)
        q = np.full((500, 17), others)
        q[:, :3], q[:, 3 * finger:3 * finger + 3], q[:, 15:] = v[:, :3], v[:, 3:6], v[:, 6:]
        j = joints(q)[:, :, 3]
        cost = np.abs(np.linalg.norm(j[:, finger] - j[:, 0], axis=1) - 0.9)
        i = int(cost.argmin())
        if cost[i] < off:
            best, off, centre = q[i], cost[i], v[i]
        wide *= 0.6
    assert off < 0.1, off
    return best


def touch_poses():
    return {f"thumb on {n}": touching(i + 1) for i, n in enumerate(("index", "middle", "ring", "little"))}
