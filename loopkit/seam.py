"""Loop seam check, metric "mad_lowres_v1": how visible is the jump from the last frame back to the first.

Each frame is reduced to luma and box-downsampled by 8 (sizes not divisible by 8 are cropped). Then:
  score  = wrap difference / median of the local neighbour steps (the first 4 and last 4 steps),
           where wrap is the mean absolute difference between the last and first frame. About 1 is a clean loop.
  accel  = mean |f0 - 2*f[N-1] + f[N-2]| over the median of the same second difference across the clip.
           Catches a closing frame that keeps the pace but changes direction.
  stall  = wrap < 0.25 * local median step, i.e. a duplicated closing frame (the loop would hold for a frame).
A zero denominator never gives inf: a still clip with zero wrap gives None, otherwise the value is capped at 1e6.
This is a cheap pixel metric, not a perceptual one. Frames may be uint8 or float, shaped (H, W, C) or (H, W).
"""
import math
from typing import Dict, Iterable, Optional, Sequence, Tuple, Union

import numpy as np

METRIC = "mad_lowres_v1"
CAP = 1e6
BLOCK = 8
LOCAL = 4
STALL_RATIO = 0.25
Frames = Union[np.ndarray, Iterable[np.ndarray]]
_LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def lowres(frame: np.ndarray) -> np.ndarray:
    """Float32 luma of a frame, box-downsampled by 8 (cropped to a multiple of 8, or left whole if smaller)."""
    a = np.asarray(frame, dtype=np.float32)
    if a.ndim == 3:
        a = a[..., :3] @ _LUMA[:a.shape[2]] if a.shape[2] >= 3 else a[..., 0]
    elif a.ndim != 2:
        raise ValueError(f"frame must be (H, W) or (H, W, C), got shape {a.shape}")
    h, w = a.shape
    blk = BLOCK if min(h, w) >= BLOCK else 1
    h, w = h - h % blk, w - w % blk
    return a[:h, :w].reshape(h // blk, blk, w // blk, blk).mean(axis=(1, 3))


def _mad(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a - b)))


def _ratio(num: float, den: float) -> Optional[float]:
    if den <= 0.0:
        return None if num <= 0.0 else CAP
    return min(num / den, CAP)


def _local(steps: Sequence[float]) -> float:
    idx = sorted(set(range(min(LOCAL, len(steps)))) | set(range(max(0, len(steps) - LOCAL), len(steps))))
    return float(np.median([steps[i] for i in idx]))


def seam_metrics(frames: Frames) -> Dict[str, object]:
    """The sidecar `seam` object for a clip. Needs at least 3 frames (ValueError otherwise). Streams over an iterator."""
    first = prev = prev2 = None
    steps, d2, n = [], [], 0
    for f in frames:
        cur = lowres(f)
        if first is None:
            first = cur
        else:
            steps.append(_mad(prev, cur))
            if prev2 is not None:
                d2.append(float(np.mean(np.abs(prev2 - 2 * prev + cur))))
        prev2, prev = prev, cur
        n += 1
    if n < 3:
        raise ValueError(f"seam metrics need at least 3 frames, got {n}")
    wrap = _mad(prev, first)
    local = _local(steps)
    wrap2 = float(np.mean(np.abs(first - 2 * prev + prev2)))
    return {"metric": METRIC, "score": _ratio(wrap, local), "accel": _ratio(wrap2, float(np.median(d2))),
            "stall": bool(local > 0.0 and wrap < STALL_RATIO * local)}


def seam_score(frames: Frames) -> Optional[float]:
    """Just the score of seam_metrics."""
    return seam_metrics(frames)["score"]


def _cost(score: Optional[float]) -> float:
    """How far a score is from a clean closure (1): symmetric in log, so a stall (about 0) is as bad as a jump."""
    return 0.0 if score is None else abs(math.log(max(score, 1e-6)))


def best_loop_windows(frames: np.ndarray, lengths: Sequence[int]) -> Dict[int, Tuple[int, Optional[float]]]:
    """For each length, the start whose window (start .. start+length-1) closes best, and its score.

    "Best" means a score closest to 1 on a log scale, so duplicate-frame closures (score near 0) do not win.
    Ties go to the earliest start. Each length must be between 3 and the number of frames.
    """
    low = [lowres(f) for f in frames]
    n = len(low)
    steps = [_mad(low[i], low[i + 1]) for i in range(n - 1)]
    out: Dict[int, Tuple[int, Optional[float]]] = {}
    for length in lengths:
        if not (3 <= length <= n):
            raise ValueError(f"window length {length} must be between 3 and {n}")
        best = None
        for s in range(0, n - length + 1):
            score = _ratio(_mad(low[s + length - 1], low[s]), _local(steps[s:s + length - 1]))
            key = round(_cost(score), 6)
            if best is None or key < best[0]:
                best = (key, s, score)
        out[length] = (best[1], best[2])
    return out
