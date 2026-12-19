"""Natural-loop check: do a video's last and first frames already meet, so it can loop end to end untouched?

`NaturalLoop` streams frames once (any length) and keeps only 1/8-scale luma of the first frame, the last three
frames and a short window of neighbour steps at each end (seam.LOCAL), so memory does not grow with the video.
`result()` measures the seam from the last frame back to the first with the existing metric (seam.METRIC: score,
accel, stall) plus `wrap`, the plain mean absolute luma difference (0..255) of that jump, and gives a verdict:

  match      score up to EXACT_SCORE_MAX without a stall (or a completely still clip, score null): loop the whole
             clip as it is.
             A stall (the last frame repeats the first) is a match once the repeated frame is dropped: `drop_last`.
  close      score up to CLOSE_SCORE_MAX with wrap up to CLOSE_WRAP_MAX (fast motion makes any jump look small
             next to its steps, so the jump itself must be moderate too), or wrap up to CLOSE_WRAP: a short
             crossfade at the very end closes it.
  different  anything else: play once.

The score is relative to how much the picture moves near the seam (about 1 is a clean loop), which suits moving
footage. Footage that holds still at its ends (local steps 0, for example a GIF that repeats frames) gets the capped
score whatever the jump, so it is never a match on wrap alone; a small `wrap` can still make it close.
"""
from typing import Iterable, Optional

import numpy as np

from . import seam

EXACT_SCORE_MAX = 1.5        # the same threshold as ingest_loops.EXACT_SCORE_MAX: already a clean loop
CLOSE_SCORE_MAX = 6.0        # a jump up to this many times the local step is hidden by a short end crossfade
CLOSE_WRAP = 6.0             # mean luma levels: a jump this small is close whatever the score
CLOSE_WRAP_MAX = 16.0        # a relative score is only trusted for a close match when the jump itself is moderate
CROSSFADE_SECONDS = 0.5      # the longest end crossfade for a close match
MAX_CROSSFADE_FRAMES = 15


class NaturalLoop:
    """Feed frames in order with `add`, then read `result()`. At least 3 frames are needed."""

    def __init__(self):
        self.n = 0
        self._first = None
        self._tail = []          # lowres of the last 3 frames
        self._head_steps = []    # the first LOCAL neighbour steps
        self._tail_steps = []    # the last LOCAL + 1 neighbour steps
        self._d2 = []            # a sample of second differences (median reference for accel)

    def add(self, frame) -> None:
        cur = seam.lowres(frame)
        if self._first is None:
            self._first = cur
        else:
            prev = self._tail[-1]
            step = float(np.mean(np.abs(prev - cur)))
            if len(self._head_steps) < seam.LOCAL:
                self._head_steps.append(step)
            self._tail_steps = (self._tail_steps + [step])[-(seam.LOCAL + 1):]
            if len(self._tail) >= 2 and (len(self._d2) < 256 or self.n % 7 == 0):
                d2 = float(np.mean(np.abs(self._tail[-2] - 2 * prev + cur)))
                self._d2 = (self._d2 + [d2])[-256:]
        self._tail = (self._tail + [cur])[-3:]
        self.n += 1

    def feed(self, frames: Iterable) -> "NaturalLoop":
        for f in frames:
            self.add(f)
        return self

    def result(self, fps: Optional[float] = None) -> dict:
        """{verdict, score, accel, stall, wrap, crossfade_frames, drop_last, frames}. `fps` sizes the crossfade of
        a close match (at most CROSSFADE_SECONDS, MAX_CROSSFADE_FRAMES and a quarter of the clip)."""
        if self.n < 3:
            raise ValueError(f"the natural-loop check needs at least 3 frames, got {self.n}")
        first, last, prev, prev2 = self._first, self._tail[-1], self._tail[-2], self._tail[-3]
        wrap = float(np.mean(np.abs(last - first)))
        steps = self._head_steps + self._tail_steps[-seam.LOCAL:]
        local = float(np.median(steps)) if steps else 0.0
        stall = bool(local > 0.0 and wrap < seam.STALL_RATIO * local)
        drop_last = False
        if stall and self.n > 3:
            # the last frame repeats the first: measure the loop without it (prev -> first)
            drop_last = True
            wrap = float(np.mean(np.abs(prev - first)))
            last, prev = prev, prev2
            local = float(np.median(self._head_steps + self._tail_steps[-seam.LOCAL - 1:-1] or [local]))
            stall = bool(local > 0.0 and wrap < seam.STALL_RATIO * local)
        score = seam._ratio(wrap, local)
        accel = seam._ratio(float(np.mean(np.abs(first - 2 * last + prev))),
                            float(np.median(self._d2)) if self._d2 else 0.0)
        if score is None or (score <= EXACT_SCORE_MAX and not stall):
            verdict = "match"
        elif (score is not None and score <= CLOSE_SCORE_MAX and wrap <= CLOSE_WRAP_MAX) or wrap <= CLOSE_WRAP:
            verdict = "close"
        else:
            verdict = "different"
        cf = 0
        if verdict == "close":
            rate = float(fps) if fps else 30.0
            cf = max(1, min(MAX_CROSSFADE_FRAMES, int(round(CROSSFADE_SECONDS * rate)), self.n // 4))
        return {"verdict": verdict, "score": None if score is None else round(score, 4),
                "accel": None if accel is None else round(accel, 4), "stall": stall, "wrap": round(wrap, 4),
                "crossfade_frames": cf, "drop_last": drop_last, "frames": self.n}


def check(frames: Iterable, fps: Optional[float] = None) -> dict:
    """NaturalLoop over `frames` in one call (an array or any iterator of frames)."""
    return NaturalLoop().feed(frames).result(fps)


def sidecar_record(res: dict) -> dict:
    """The `playback.natural_loop` object of a sidecar (FORMAT.md "Long clips") from a result()."""
    return {k: res[k] for k in ("verdict", "score", "accel", "stall", "wrap", "crossfade_frames")}
