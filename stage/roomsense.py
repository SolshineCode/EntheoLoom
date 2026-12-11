"""Seeing the room: movement in a camera picture as a handful of numbers that controls can follow.

`RoomSense.submit(frame, owner)` is called by a camera source's worker thread with each frame it captured. About ten
times a second (`rate_hz`; every other call returns at once) it shrinks the frame to a small grayscale picture
(96 pixels wide) and compares it with the one before:

    motion      0..1  how much of the picture is moving, against the most it has seen lately (automatic gain)
    motion_x    -1..1 where the movement is, left (-1) to right (+1) of the picture
    motion_y    -1..1 where the movement is, bottom (-1) to top (+1)
    crowd       0..1  a slow average of `motion` (about 8 s): how lively the room is
    beat_sway   0..1  how regularly the movement repeats in time with the tempo (`set_tempo(bpm)`), 0 without one
    hands_up    0..1  share of raised hands (only with pose switched on, see below), else 0

What counts as movement: a pixel whose brightness changed by more than five times the picture's own noise (and at
least `min_delta`), after an overall brightness change was taken out by a straight-line fit between the two pictures and
clipped pixels (pure black or white) were left out
(a light that dims or flashes the whole room, or the camera's exposure stepping, is not movement; a light that
changes only part of the picture, such as the projection itself in view of the camera, still is). Less than `area_floor` of the picture changing reads as nothing,
so sensor noise and compression flicker stay at 0. The noise level follows the picture slowly upward and quickly down.

Privacy: no frame is stored, written or sent anywhere. The small picture lives only until the next one replaces it;
only the numbers above leave the worker thread (`features()` returns a snapshot of floats).

Threads: `submit` runs on the camera worker; `features()`, `signals()` and `packet()` may be called from any thread
and never wait (the result is one immutable tuple swapped in). When frames stop arriving (no camera, camera lost) the
values fall to 0 within about a second and `on` is False. Only one camera drives it at a time: the first that submits
owns it until it stops for `stale_after` seconds or calls `forget`.

Pose (optional, off by default): `set_pose(True)` starts a second worker that runs a pose model on a small copy of
the frame about three times a second and reports `hands_up`. The default model is MediaPipe's pose landmarker on the
CPU; it needs the `mediapipe` package and a model file the performer puts at `pose_model` (nothing is downloaded by
Stage). Without either, `packet()["pose"]` says so and `hands_up` stays 0. Tests inject `pose_factory`.
"""
from __future__ import annotations

import collections
import math
import os
import threading
import time

import numpy as np

ROOM_KEYS = ("motion", "motion_x", "motion_y", "crowd", "beat_sway", "hands_up")
# driver sources (stage.drivers) and where each comes from; x and y are mapped to 0..1 for a control (0.5 = centre)
SIGNAL_KEYS = ("room.motion", "room.crowd", "room.x", "room.y", "room.sway", "room.hands")
ZERO_SIGNALS = dict({k: 0.0 for k in SIGNAL_KEYS}, room_on=0.0)
WIDTH = 96
POSE_WIDTH = 256
POSE_HINT = ("Raised-hands sensing needs the mediapipe package and a pose model file "
             "(pose_landmarker_lite.task from the MediaPipe model page) saved as models/pose_landmarker.task in Stage's state folder")


def to_gray_small(frame, width=WIDTH):
    """A (h, w) float32 grayscale picture about `width` pixels wide from a uint8 frame (h, w), (h, w, 3) or
    (h, w, 4), by block averaging. None for anything else."""
    a = np.asarray(frame)
    if a.dtype != np.uint8 or a.ndim not in (2, 3) or a.shape[0] < 2 or a.shape[1] < 2:
        return None
    if a.ndim == 3:
        if a.shape[2] not in (3, 4):
            return None
        a = a[:, :, 1]                                  # green: most of the brightness, and no colour conversion
    h, w = a.shape
    f = max(1, w // int(width))
    f = min(f, h)
    hh, ww = (h // f) * f, (w // f) * f
    a = a[:hh, :ww]
    if f > 2:                                           # average a regular sample of each block (cheap on a big frame)
        s = max(1, f // 2)
        return a.reshape(hh // f, f, ww // f, f)[:, ::s, :, ::s].mean(axis=(1, 3), dtype=np.float32)
    if f == 1:
        return a.astype(np.float32)
    return a.reshape(hh // f, f, ww // f, f).mean(axis=(1, 3), dtype=np.float32)


def hands_up_score(people):
    """0..1 from a list of people, each a dict with `wrists` [(x, y), (x, y)], `shoulders` [(x, y), (x, y)] and
    optionally `nose` (x, y), all in picture coordinates with y growing downward. A wrist at shoulder height scores 0,
    at or above the head 1; the result is the mean over all wrists seen. No people: 0."""
    scores = []
    for p in people if isinstance(people, (list, tuple)) else ():
        try:
            sh = [float(s[1]) for s in p["shoulders"]]
            wr = [float(w[1]) for w in p["wrists"]]
            sy = sum(sh) / len(sh)
            nose = p.get("nose")
            head = float(nose[1]) if nose is not None else sy - 0.12
            span = max(sy - head, 1e-3)
            for wy in wr:
                if math.isfinite(wy) and math.isfinite(sy):
                    scores.append(min(max((sy - wy) / span, 0.0), 1.0))
        except (KeyError, TypeError, ValueError, IndexError, ZeroDivisionError):
            continue
    return float(sum(scores) / len(scores)) if scores else 0.0


def mediapipe_pose(model_path):
    """A pose function (bgr uint8 frame -> people for `hands_up_score`) from MediaPipe's pose landmarker, CPU only."""
    if not model_path or not os.path.isfile(model_path):
        raise FileNotFoundError("no pose model file")
    import mediapipe as mp
    vision, base = mp.tasks.vision, mp.tasks.BaseOptions
    opts = vision.PoseLandmarkerOptions(base_options=base(model_asset_path=str(model_path), delegate=base.Delegate.CPU), num_poses=4)
    lm = vision.PoseLandmarker.create_from_options(opts)

    def run(bgr):
        rgb = np.ascontiguousarray(bgr[:, :, 2::-1])
        res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        return [dict(nose=(p[0].x, p[0].y), shoulders=[(p[11].x, p[11].y), (p[12].x, p[12].y)],
                     wrists=[(p[15].x, p[15].y), (p[16].x, p[16].y)]) for p in (res.pose_landmarks or [])]
    return run


class MotionAnalyzer:
    """The arithmetic, with no clock and no threads: `step(gray, dt)` -> (motion, x, y, crowd). Deterministic."""

    def __init__(self, min_delta=4.0, noise_k=5.0, area_floor=0.004, gain_floor=0.03, gain_window=20.0, attack=0.08,
                 release=0.4, crowd_tau=8.0, noise_tau=3.0):
        self.min_delta, self.noise_k, self.area_floor = float(min_delta), float(noise_k), float(area_floor)
        self.gain_floor, self.gain_window = float(gain_floor), float(gain_window)
        self.attack, self.release, self.crowd_tau, self.noise_tau = float(attack), float(release), float(crowd_tau), float(noise_tau)
        self.reset()

    def reset(self):
        self.prev = None
        self.noise = None
        self.peak = self.gain_floor
        self.motion = self.x = self.y = self.crowd = 0.0
        self.inst = 0.0                                  # this step's movement before smoothing (0..1), for beat_sway
        self.raw_x = 0.0
        self._xs = self._ys = None

    def step(self, gray, dt):
        dt = min(max(float(dt), 1e-3), 1.0)
        prev = self.prev
        self.prev = gray
        if prev is None or prev.shape != gray.shape:
            self.noise, self.inst = None, 0.0
            self._xs = np.linspace(-1.0, 1.0, gray.shape[1], dtype=np.float32)
            self._ys = np.linspace(1.0, -1.0, gray.shape[0], dtype=np.float32)
            return self._smooth(0.0, None, None, dt)
        # the whole picture got brighter or darker (a light, the exposure): take out the typical change first (the
        # median, which a moving crowd cannot pull far), then fit previous = a * current + b over the pixels that
        # agree with it (what moved is left out of the fit) and compare against that line. Clipped pixels (pure
        # black or white in either picture) say nothing and never count.
        valid = (gray >= 1.0) & (gray <= 254.0) & (prev >= 1.0) & (prev <= 254.0)
        nv = int(np.count_nonzero(valid))
        s = prev - gray
        if nv > 16:
            s -= float(np.median(s[valid]))
            d = np.abs(s)
            keep = valid & (d <= max(3.0 * float(np.median(d[valid])), 2.0))
            if np.count_nonzero(keep) * 4 >= nv:
                a, b = self._fit(gray, prev, keep)
                s = gray * a + b - prev
        d = np.abs(s)
        d[~valid] = 0.0
        med = float(np.median(d))
        if self.noise is None or med < self.noise:
            self.noise = med
        else:
            self.noise += (med - self.noise) * (1.0 - math.exp(-dt / self.noise_tau))
        thr = max(self.min_delta, self.noise_k * self.noise)
        ex = d - thr
        np.maximum(ex, 0.0, out=ex)
        frac = float(np.count_nonzero(ex)) / ex.size
        raw = max(0.0, frac - self.area_floor)
        cx = cy = None
        if raw > 0.0:
            tot = float(ex.sum())
            if tot > 0.0:
                cx = float(ex.sum(axis=0) @ self._xs) / tot
                cy = float(ex.sum(axis=1) @ self._ys) / tot
        self.peak = max(raw, self.peak * math.exp(-dt / self.gain_window), self.gain_floor)
        return self._smooth(min(1.0, raw / self.peak), cx, cy, dt)

    @staticmethod
    def _fit(gray, prev, mask):
        """Least squares a, b with prev = a * gray + b over the masked pixels (a kept within 0.5..2; a flat picture: a = 1)."""
        n = int(np.count_nonzero(mask))
        if n < 16:
            return 1.0, 0.0
        g, p = gray[mask], prev[mask]
        mg, mp_ = float(g.mean()), float(p.mean())
        gc = g - mg
        var = float(np.vdot(gc, gc))
        a = float(np.vdot(gc, p - mp_)) / var if var > 1e-3 * n else 1.0
        a = min(max(a, 0.5), 2.0)
        return a, mp_ - a * mg

    def _smooth(self, inst, cx, cy, dt):
        self.inst = inst
        tau = self.attack if inst > self.motion else self.release
        self.motion += (inst - self.motion) * (1.0 - math.exp(-dt / tau))
        self.crowd += (self.motion - self.crowd) * (1.0 - math.exp(-dt / self.crowd_tau))
        if cx is not None:
            a = 1.0 - math.exp(-dt / 0.2)
            self.x += (cx - self.x) * a
            self.y += (cy - self.y) * a
            self.raw_x = cx
        else:                                            # nothing moves: drift back to the centre
            a = 1.0 - math.exp(-dt / 2.0)
            self.x -= self.x * a
            self.y -= self.y * a
            self.raw_x = 0.0
        return self.motion, self.x, self.y, self.crowd


def sway_score(values, rate_hz, bpm, xs=None):
    """0..1: how strongly a movement history repeats with the beat. `values` are movement amounts sampled at
    `rate_hz` (oldest first), `xs` optionally the left-right position at the same times (a sway to one side and back
    takes two beats). The score is the best normalised autocorrelation at one beat (movement) or two beats (movement
    or position), mapped from 0.2..0.8 to 0..1. Fewer than four beats of history, no tempo or no movement: 0."""
    if not isinstance(bpm, (int, float)) or not math.isfinite(bpm) or not 30.0 <= bpm <= 300.0:
        return 0.0
    lag = 60.0 / bpm * rate_hz
    best = 0.0
    for series, lags in ((values, (lag, 2.0 * lag)), (xs, (2.0 * lag,))):
        if series is None:
            continue
        v = np.asarray(series, dtype=np.float64)
        if v.size < 4.0 * lag + 2 or v.size < 8:
            continue
        v = v - v.mean()
        den = float(v @ v)
        if den < 1e-6 * v.size:
            continue
        for lg in lags:
            if lg < 1.5 or lg > v.size / 2.0:            # under 1.5 samples a lag says nothing about a rhythm
                continue
            i = int(math.floor(lg))
            fr = lg - i
            r0 = float(v[:-i] @ v[i:]) / den * v.size / (v.size - i)
            r1 = float(v[:-(i + 1)] @ v[i + 1:]) / den * v.size / (v.size - i - 1)
            best = max(best, r0 * (1.0 - fr) + r1 * fr)
    return float(min(max((best - 0.2) / 0.6, 0.0), 1.0))


class RoomSense:
    """See the module docstring. `now` is injectable; `pose_factory()` returns the pose function (tests)."""

    def __init__(self, rate_hz=10.0, width=WIDTH, stale_after=1.0, sway_window=8.0, pose_rate_hz=3.0, pose_factory=None,
                 pose_model=None, enabled=True, now=time.monotonic, **motion):
        self.rate_hz = float(rate_hz)
        self._interval = 1.0 / max(self.rate_hz, 0.1)
        self.width, self.stale_after = int(width), float(stale_after)
        self._now = now
        self.enabled = bool(enabled)
        self._m = MotionAnalyzer(**motion)
        self._lock = threading.Lock()                    # one analysis at a time (two cameras never interleave)
        self._owner, self._last_t = None, -math.inf
        self._due = -math.inf
        self._hist = collections.deque(maxlen=max(8, int(sway_window * self.rate_hz)))
        self._bpm = 0.0
        self._sway, self._sway_n = 0.0, 0
        self._snap = (-math.inf, 0.0, 0.0, 0.0, 0.0, 0.0)          # (t, motion, x, y, crowd, sway)
        self.analysed = 0                                # frames analysed
        self.skipped = 0                                 # frames passed over by the rate limit or a busy analysis
        self.last_ms = 0.0
        # pose
        self.pose_on = False
        self.pose_model = pose_model
        self._pose_factory = pose_factory
        self._pose_interval = 1.0 / max(float(pose_rate_hz), 0.1)
        self._pose_fn, self._pose_state, self._pose_detail = None, "off", ""
        self._pose_due = -math.inf
        self._pose_box, self._pose_wake, self._pose_thread = None, threading.Event(), None
        self._hands = (-math.inf, 0.0)
        self._stop = threading.Event()

    # ---- camera worker thread ------------------------------------------------------------------------------
    def submit(self, frame, owner=None, t=None):
        """One captured frame (uint8, gray or BGR / BGRA; it is not kept and not changed). Returns True when it
        was analysed, False when it was skipped (rate limit, switched off, another camera owns the sensing). Never
        raises."""
        if not self.enabled:
            return False
        try:
            t = float(self._now()) if t is None else float(t)
            if t < self._due:
                self.skipped += 1
                return False
            if self._owner is not None and owner != self._owner and t - self._last_t < self.stale_after:
                return False
            if not self._lock.acquire(False):
                self.skipped += 1
                return False
            try:
                t0 = time.perf_counter()
                gray = to_gray_small(frame, self.width)
                if gray is None:
                    return False
                if owner != self._owner:
                    self._owner = owner
                    self._m.reset()
                    self._hist.clear()
                dt = t - self._last_t if math.isfinite(self._last_t) else self._interval
                if dt > self.stale_after:                # a gap: the old picture is no longer a fair comparison
                    m = self._m
                    m.prev, m.motion, m.x, m.y = None, 0.0, 0.0, 0.0
                    m.crowd *= math.exp(-min(dt, 600.0) / m.crowd_tau)
                    self._hist.clear()
                    dt = self._interval
                self._last_t = t
                self._due = t + self._interval * 0.9     # a camera at 30 fps gives every third frame, not every fourth
                motion, x, y, crowd = self._m.step(gray, dt)
                self._hist.append((self._m.inst, self._m.raw_x))
                self._sway_n += 1
                if self._sway_n >= max(1, int(self.rate_hz / 2)):       # twice a second
                    self._sway_n = 0
                    h = self._hist
                    self._sway = sway_score([v[0] for v in h], self.rate_hz, self._bpm, [v[1] for v in h]) if self._bpm else 0.0
                self._snap = (t, float(motion), float(x), float(y), float(crowd), float(self._sway))
                self.analysed += 1
                self.last_ms = (time.perf_counter() - t0) * 1000.0
                if self.pose_on and t >= self._pose_due:
                    self._pose_due = t + self._pose_interval
                    self._pose_offer(frame)
                return True
            finally:
                self._lock.release()
        except Exception:   # noqa: BLE001  sensing must never disturb the camera
            return False

    def forget(self, owner):
        """A camera source is closing: another camera may take over at once, and the values fall to 0."""
        if owner == self._owner:
            self._owner = None
            self._last_t = -math.inf
            self._snap = (-math.inf, 0.0, 0.0, 0.0, 0.0, 0.0)

    # ---- pose worker ---------------------------------------------------------------------------------------
    def set_pose(self, on):
        self.pose_on = bool(on)
        if not self.pose_on:
            self._hands = (-math.inf, 0.0)
            if self._pose_state != "unavailable":
                self._pose_state, self._pose_detail = "off", ""
        elif self._pose_state == "off":
            self._pose_state, self._pose_detail = "waiting", "waiting for a camera picture"

    def _pose_offer(self, frame):
        if self._pose_state == "unavailable" or self._pose_box is not None:
            return                                       # the worker has not taken the last one yet: skip this frame
        a = np.asarray(frame)
        if a.ndim != 3 or a.shape[2] < 3:
            return
        f = max(1, a.shape[1] // POSE_WIDTH)
        self._pose_box = np.ascontiguousarray(a[::f, ::f, :3])       # a small copy; replaced by the next, never stored
        if self._pose_thread is None:
            self._pose_thread = threading.Thread(target=self._pose_run, name="stage-room-pose", daemon=True)
            self._pose_thread.start()
        self._pose_wake.set()

    def _pose_run(self):
        try:
            if self._pose_fn is None:
                self._pose_state, self._pose_detail = "loading", "loading the pose model"
                factory = self._pose_factory or (lambda: mediapipe_pose(self.pose_model))
                self._pose_fn = factory()
            self._pose_state, self._pose_detail = "ready", ""
        except Exception as ex:   # noqa: BLE001
            self._pose_state = "unavailable"
            self._pose_detail = POSE_HINT if isinstance(ex, (ImportError, FileNotFoundError)) else \
                f"The pose model could not be loaded ({type(ex).__name__}: {str(ex)[:120]})"
            self._pose_box = None
            return
        while not self._stop.is_set():
            self._pose_wake.wait(0.5)
            self._pose_wake.clear()
            img, self._pose_box = self._pose_box, None
            if img is None or not self.pose_on:
                continue
            try:
                v = hands_up_score(self._pose_fn(img))
            except Exception:   # noqa: BLE001  one bad frame
                v = 0.0
            del img
            prev = self._hands[1] if math.isfinite(self._hands[0]) else 0.0
            self._hands = (float(self._now()), prev + (v - prev) * 0.6)

    # ---- any thread ----------------------------------------------------------------------------------------
    def set_tempo(self, bpm):
        self._bpm = float(bpm) if isinstance(bpm, (int, float)) and math.isfinite(bpm) and bpm > 0 else 0.0

    def set_enabled(self, on):
        self.enabled = bool(on)
        if not self.enabled:
            self._snap = (-math.inf, 0.0, 0.0, 0.0, 0.0, 0.0)
            self._hands = (-math.inf, 0.0)

    def features(self):
        """{on, motion, motion_x, motion_y, crowd, beat_sway, hands_up}: floats (and `on`, a bool: frames are
        arriving). Everything is 0 with no camera."""
        t, motion, x, y, crowd, sway = self._snap
        now = float(self._now())
        age = now - t
        on = self.enabled and age <= self.stale_after
        if not self.enabled or not math.isfinite(age) or age > self.stale_after + 3.0:
            return dict(on=False, motion=0.0, motion_x=0.0, motion_y=0.0, crowd=0.0, beat_sway=0.0, hands_up=0.0)
        fade = 1.0 if on else math.exp(-(age - self.stale_after) / 0.3)
        ht, hv = self._hands
        hands = hv * fade if (self.pose_on and now - ht <= 2.0) else 0.0
        c = lambda v, lo=0.0: float(min(max(v * fade, lo), 1.0))     # noqa: E731
        return dict(on=on, motion=c(motion), motion_x=c(x, -1.0), motion_y=c(y, -1.0), crowd=c(crowd), beat_sway=c(sway),
                    hands_up=c(hands))

    def signals(self):
        """The same numbers as driver signals, all 0..1: `room.x` and `room.y` are 0.5 at the centre while a camera
        runs. With no camera every one is 0 and `room_on` is 0."""
        f = self.features()
        if not f["on"] and f["motion"] == 0.0 and f["crowd"] == 0.0:
            return dict(ZERO_SIGNALS)
        return {"room.motion": f["motion"], "room.crowd": f["crowd"], "room.x": 0.5 + 0.5 * f["motion_x"],
                "room.y": 0.5 + 0.5 * f["motion_y"], "room.sway": f["beat_sway"], "room.hands": f["hands_up"],
                "room_on": 1.0 if f["on"] else 0.0}

    def packet(self):
        """The live packet's `room`."""
        f = self.features()
        out = {k: round(f[k], 4) for k in ROOM_KEYS}
        out.update(on=f["on"], enabled=self.enabled,
                   pose=dict(on=self.pose_on, status=self._pose_state if self.pose_on or self._pose_state == "unavailable" else "off",
                             detail=self._pose_detail))
        return out

    def close(self):
        self._stop.set()
        self._pose_wake.set()


OFF_PACKET = dict({k: 0.0 for k in ROOM_KEYS}, on=False, enabled=False, pose=dict(on=False, status="off", detail=""))
