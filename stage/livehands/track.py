"""Two hands in a picture: 21 points each.

    Hand       what is known of one hand in one picture. The rest of Live hands takes these and nothing else, so a test, a recording or another tracker can stand in.
    Tracker    finds them with OpenCV, on the processor. `see(bgr)` -> [Hand, ...], at most two.

The model file (stage.livehands.model) holds two networks. The first looks at the whole picture for palms; the second looks at a square round one hand, turned upright, and gives its
points, whether there is a hand at all, and which. While a hand is followed its square comes from its points in the picture before, so the first network rests; with fewer than two
hands it looks again now and then. The numbers in here (anchors, how a square is laid) are the ones the networks were trained with, from MediaPipe's published graphs (Apache-2.0)."""
import math
import time
import zipfile
from dataclasses import dataclass
from io import BytesIO

import numpy as np

HANDS = 2
SURE = 0.5                     # a palm, or a hand in its square, less likely than this does not count
SLOW, QUICK = 0.040, 0.024      # seconds for a picture with two hands: slower than this and they are taken in turns; quicker (for one) and both again
LOOK_EVERY = 0.35              # seconds: how often the whole picture is searched while one hand is followed
DARK, DIM = 28.0, 60.0         # 0..255, the brightest tenth of the picture: too dark to follow a hand; and poor
WRIST, INDEX, MIDDLE, RING, LITTLE = 0, 5, 9, 13, 17


@dataclass
class Hand:
    side: str                  # "left" or "right": whose hand it is, the person's own
    points: np.ndarray         # (21, 3) cm: x to the right in the picture, y up, z towards the camera; the middle of the hand is 0
    picture: np.ndarray        # (21, 2) the same points in the picture, 0..1, y down
    size: float                # how large it is in the picture: picture heights a cm
    score: float               # how sure it is, 0..1
    flat: np.ndarray = None    # (21, 2) cm: the points as the picture shows them, x right, y up; no depth is guessed in them


def anchors():
    """(2016, 2) the middle of every place the first network looks at, 0..1."""
    out = []
    for side, each in ((24, 2), (12, 6)):
        y, x = np.mgrid[0:side, 0:side]
        out.append(np.repeat(np.stack([(x + 0.5) / side, (y + 0.5) / side], -1).reshape(-1, 2), each, 0))
    return np.concatenate(out).astype(np.float32)


def _turned(a, b):
    """How far a square must turn so that the way from a (the wrist) to b points up. Pixels, y down."""
    r = math.pi / 2 - math.atan2(-(b[1] - a[1]), b[0] - a[0])
    return (r + math.pi) % (2 * math.pi) - math.pi


def square(lo, hi, turn, scale, up):
    """(cx, cy, side, turn): the square round a box, moved `up` box heights towards the fingers and made larger. Pixels."""
    w, h = hi - lo
    c, s = math.cos(turn), math.sin(turn)
    mx, my = (lo + hi) / 2
    return mx + h * up * s, my - h * up * c, max(w, h) * scale, turn


def from_points(p):
    """The square for the next picture from the points (pixels) in this one: the wrist and the lower finger joints decide, so a finger that bends does not shake it."""
    q = p[[0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18], :2]
    turn = _turned(p[WRIST], ((p[INDEX] + p[RING]) / 2 + p[MIDDLE]) / 2)
    c, s = math.cos(turn), math.sin(turn)
    back = np.array([[c, s], [-s, c]])
    mid = (q.min(0) + q.max(0)) / 2
    r = (q - mid) @ back.T
    lo, hi = r.min(0), r.max(0)
    centre = mid + back.T @ ((lo + hi) / 2)
    half = (hi - lo) / 2
    return square(centre - half, centre + half, turn, 2.0, 0.1)


def light(bgr):
    """0..255: how bright the brightest tenth of the picture is."""
    return float(np.percentile(bgr[::8, ::8].max(-1), 90)) if bgr.size else 0.0


class Tracker:
    def __init__(self, data, cv=None, pair=False):
        """data: the bytes of the model file (stage.livehands.model.read). pair: both hands are looked at at the same time, each by a network of its own on a thread of its own, and the search
        for a second hand goes on beside them (stage.livehands.apart, with cv2.setNumThreads(1))."""
        if cv is None:
            import cv2 as cv
        self.cv = cv
        with zipfile.ZipFile(BytesIO(data)) as z:
            self.palms, self.marks = (cv.dnn.readNetFromTFLite(np.frombuffer(z.read(n), np.uint8)) for n in ("hand_detector.tflite", "hand_landmarks_detector.tflite"))
            self.second = cv.dnn.readNetFromTFLite(np.frombuffer(z.read("hand_landmarks_detector.tflite"), np.uint8)) if pair else None
        self.pair, self._search = None, None
        if pair:
            from concurrent.futures import ThreadPoolExecutor
            self.pair = ThreadPoolExecutor(3, thread_name_prefix="hand")
        self.anchors = anchors()
        self.squares, self.looked, self.bright = [], -math.inf, 0.0
        self.waiting = None                                           # "left" or "right": the hand that was not looked at in this picture, only because of turns
        self.turns, self._took, self._clock = False, 0.0, time.perf_counter      # on a busy computer: one hand a picture, so that each reading is fresh

    def forget(self):
        self.squares, self.looked, self._search = [], -math.inf, None

    def see(self, bgr, t=0.0):
        """The hands in a picture (h, w, 3, uint8) taken at t seconds. In `turns` only one of two followed hands is in it; the other one comes with the next picture."""
        begin, both = self._clock(), len(self.squares) == HANDS
        out = self._see(bgr, t)
        if both and len(self.squares) == HANDS and self.pair is None:
            took = self._clock() - begin
            self._took += (took - self._took) * (0.15 if self._took else 1.0)
            if self._took > SLOW and not self.turns:
                self.turns, self._took = True, self._took / 2
            elif self._took < QUICK / 2 and self.turns:
                self.turns, self._took = False, self._took * 2
        return out

    def _see(self, bgr, t):
        self.bright = light(bgr)
        if self.bright < DIM:                                         # a dark venue: lift it before the networks look, no more than the noise allows
            bgr = self.cv.convertScaleAbs(bgr, alpha=min(110.0 / max(self.bright, 1.0), 4.0))
        squares = list(self.squares)
        if len(squares) < HANDS and (not squares or not 0 <= t - self.looked < LOOK_EVERY):
            if self.pair is None or not squares:
                self.looked, self._search = t, None
                squares += [(*s, None) for s in self._palms(bgr)]
            elif self._search is None:                                # one hand is followed: it does not wait for the search
                self.looked, self._search = t, self.pair.submit(self._palms, bgr)
        if self._search is not None and self._search.done():
            found, self._search = self._search.result(), None
            squares += [(*s, None) for s in found]
        out, kept, h = [], [], bgr.shape[0]
        if self.turns and len(squares) == HANDS:
            other, squares = squares[1], squares[:1]
            kept.append(other)                                        # it is first in the next picture
        ahead = {}
        if self.pair is not None:                                     # the first two that are not the same hand, at the same time
            two = squares[:1] + [s for s in squares[1:] if math.hypot(s[0] - squares[0][0], s[1] - squares[0][1]) >= 0.35 * squares[0][2]][:1]
            if len(two) == 2:
                other = self.pair.submit(self._marks, bgr, two[1], self.second)
                ahead = {two[0]: self._marks(bgr, two[0]), two[1]: other.result()}
        for sq in squares:
            if len(out) == HANDS:
                break
            if any(math.hypot(sq[0] - k[0], sq[1] - k[1]) < 0.35 * k[2] for k in kept):      # that one is followed already
                continue
            got = ahead[sq] if sq in ahead else self._marks(bgr, sq)
            if got is None:
                continue
            nxt = from_points(got[0])
            right = got[2] if sq[4] is None else sq[4] + 0.2 * (got[2] - sq[4])      # which hand it is: weighed over many pictures, for it cannot change
            if any(math.hypot(nxt[0] - k[0], nxt[1] - k[1]) < 0.35 * k[2] for k in kept) or not 0.02 * h < nxt[2] < 4 * h:
                continue
            kept.append((*nxt, right))
            out.append((len(kept) - 1, self._hand(bgr, *got)))
        return self._sides(kept, out)

    def _sides(self, kept, out):
        """kept: the squares of the hands that are followed, each with how surely it is a right one; out: [(which of them, Hand), ...]."""
        self.squares = kept
        rights = [k[4] if k[4] is not None else 0.5 for k in kept]
        for i, hand in out:
            hand.side = "right" if (rights[i] > 0.5 if len(kept) == 1 else rights[i] >= rights[1 - i] and (i == 0 or rights[0] != rights[1])) else "left"      # a person has one of each
        turn = self.turns and len(kept) == HANDS and len(out) == 1
        self.waiting = None if not turn else "left" if out[0][1].side == "right" else "right"
        return [hand for _, hand in out]

    def _palms(self, bgr):
        cv, (h, w) = self.cv, bgr.shape[:2]
        k = 192.0 / max(h, w)
        nw, nh = max(1, round(w * k)), max(1, round(h * k))
        x0, y0 = (192 - nw) // 2, (192 - nh) // 2
        box = np.zeros((192, 192, 3), np.uint8)
        box[y0:y0 + nh, x0:x0 + nw] = cv.resize(bgr, (nw, nh), interpolation=cv.INTER_AREA)
        self.palms.setInput(cv.dnn.blobFromImage(box, 1 / 255.0, swapRB=True))
        raw, score = self.palms.forward(["Identity", "Identity_1"])
        score = 1 / (1 + np.exp(-np.clip(score.reshape(-1), -60, 60)))
        good = np.flatnonzero(score > SURE)
        if not len(good):
            return []
        good = good[np.argsort(-score[good])][:60]
        raw, a, s = raw.reshape(-1, 18)[good] / 192.0, self.anchors[good], score[good]
        mid, size = raw[:, :2] + a, raw[:, 2:4]
        keys = raw[:, 4:].reshape(-1, 7, 2) + a[:, None]
        lo, hi = mid - size / 2, mid + size / 2
        left, out = list(range(len(good))), []
        while left and len(out) < HANDS:                               # those that mean the same palm are averaged, the surer the more
            i = left[0]
            ov = np.clip(np.minimum(hi[i], hi[left]) - np.maximum(lo[i], lo[left]), 0, None).prod(1)
            same = ov / np.maximum(size[i].prod() + size[left].prod(1) - ov, 1e-9) > 0.3
            g = [j for j, y in zip(left, same) if y] or [i]
            left = [j for j in left if j not in g]
            m = s[g] / s[g].sum()
            to = lambda p: (p * 192 - (x0, y0)) / k
            wrist, knuckle = to(m @ keys[g, 0]), to(m @ keys[g, 2])
            out.append(square(to(m @ lo[g]), to(m @ hi[g]), _turned(wrist, knuckle), 2.6, 0.5))
        return out

    def _marks(self, bgr, sq, net=None):
        """(points in pixels (21, 3), points in space (21, 3), right: 0..1, score) of the hand in a square, or None."""
        cx, cy, side, turn = sq[:4]
        k, c, s = side / 224.0, math.cos(turn), math.sin(turn)
        m = np.array([[k * c, -k * s, cx - 112 * k * c + 112 * k * s], [k * s, k * c, cy - 112 * k * s - 112 * k * c]])
        crop = self.cv.warpAffine(bgr, m, (224, 224), flags=self.cv.INTER_LINEAR | self.cv.WARP_INVERSE_MAP, borderMode=self.cv.BORDER_CONSTANT)
        net = net or self.marks
        net.setInput(self.cv.dnn.blobFromImage(crop, 1 / 255.0, swapRB=True))
        flat, there, right, world = (x.reshape(-1) for x in net.forward(["Identity", "Identity_1", "Identity_2", "Identity_3"]))
        if not np.isfinite(flat).all() or not np.isfinite(world).all() or not float(there[0]) > SURE:
            return None
        p, q = flat.reshape(21, 3).astype(float), world.reshape(21, 3).astype(float)
        at = np.c_[p[:, :2] @ m[:, :2].T + m[:, 2], p[:, 2] * k]
        q[:, :2] = q[:, :2] @ np.array([[c, -s], [s, c]]).T
        return at, q, float(right[0]), float(there[0])

    @staticmethod
    def _hand(bgr, at, q, right, score):
        h, w = bgr.shape[:2]
        pts = q * np.array([100.0, -100.0, -100.0])
        a, b = at[:, :2] - at[:, :2].mean(0), (q[:, :2] - q[:, :2].mean(0)) * 100.0
        size = float((a * b).sum() / max((b * b).sum(), 1e-9)) / h
        size = max(size, 1e-6)
        return Hand("right" if right > 0.5 else "left", pts, at[:, :2] / (w, h), size, score, a * (1.0, -1.0) / (h * size))


class Quick(Tracker):
    """The same two networks run by Google's own program (the package mediapipe), where it is installed: about a third of the time on half the processor. Only for a process of its own
    (stage.livehands.apart): left to Python's garbage collection it waits for itself for ever."""

    def __init__(self, path):
        import cv2
        import mediapipe as mp
        v, base = mp.tasks.vision, mp.tasks.BaseOptions
        self.cv, self.mp, self.pair, self.turns = cv2, mp, None, False
        self.hands = v.HandLandmarker.create_from_options(v.HandLandmarkerOptions(base_options=base(model_asset_path=str(path)), num_hands=HANDS, running_mode=v.RunningMode.VIDEO))
        self.squares, self.bright, self.waiting, self.ms, self._took, self._clock = [], 0.0, None, 0, 0.0, time.perf_counter

    def forget(self):
        self.squares = []

    def _see(self, bgr, t):
        self.bright = light(bgr)
        if self.bright < DIM:
            bgr = self.cv.convertScaleAbs(bgr, alpha=min(110.0 / max(self.bright, 1.0), 4.0))
        self.ms = max(self.ms + 1, int(t * 1000))                     # it wants every picture to be later than the last
        r = self.hands.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=self.cv.cvtColor(bgr, self.cv.COLOR_BGR2RGB)), self.ms)
        h, w = bgr.shape[:2]
        kept, out = [], []
        for which, flat, space in zip(r.handedness, r.hand_landmarks, r.hand_world_landmarks):
            at = np.array([(p.x * w, p.y * h, p.z * w) for p in flat])
            sq = from_points(at)
            if any(math.hypot(sq[0] - k[0], sq[1] - k[1]) < 0.35 * k[2] for k in kept):
                continue
            right = which[0].score if which[0].category_name == "Right" else 1 - which[0].score
            was = min(self.squares, key=lambda k: math.hypot(sq[0] - k[0], sq[1] - k[1]), default=None)
            if was is not None and math.hypot(sq[0] - was[0], sq[1] - was[1]) < 0.6 * was[2]:
                right = was[4] + 0.2 * (right - was[4])
            kept.append((*sq, right))
            out.append((len(kept) - 1, self._hand(bgr, at, np.array([(p.x, p.y, p.z) for p in space]), right, float(which[0].score))))
        return self._sides(kept, out)
